# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust store controller."""

# Standard
from collections.abc import Callable
import time

# First Party
from lmcache.v1.distributed.api import ObjectKey, is_l1_only
from lmcache.v1.distributed.config import ControllerImplementation, EvictionConfig
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.storage_controllers.adapter_lifecycle import (
    AddAdapterOp,
    RemoveAdapterOp,
)
from lmcache.v1.distributed.storage_controllers.controller_state import (
    create_controller_loop,
    create_store_budget,
)
from lmcache.v1.distributed.storage_controllers.store_controller import (
    STORE_LOOP_POLL_TIMEOUT_MS,
    InFlightStoreTask,
)
from lmcache.v1.distributed.storage_controllers.store_controller import (
    StoreController as _BaseStoreController,
)
from lmcache.v1.distributed.storage_controllers.store_controller import (
    StoreListener as _BaseStoreListener,
)
from lmcache.v1.distributed.storage_controllers.store_controller import (
    _group_keys_by_shape,
    logger,
)
from lmcache.v1.distributed.storage_controllers.store_policy import (
    StorePolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor
from lmcache.v1.memory_management import MemoryObj


class StoreListener(_BaseStoreListener):
    def __init__(self, has_adapters: Callable[[], bool] | None = None) -> None:
        self._has_adapters = has_adapters
        super().__init__()

    def wants_key_batch(self, method: str) -> bool:
        if method in ("on_l1_keys_write_finished", "on_l1_keys_deleted_by_manager"):
            return self._has_adapters is None or self._has_adapters()
        return False


class StoreController(_BaseStoreController):
    def __init__(
        self,
        l1_manager: L1ManagerInterface,
        l2_adapters: list[L2AdapterInterface],
        adapter_descriptors: list[L2AdapterDescriptor],
        policy: StorePolicy,
        eviction_config: EvictionConfig | None = None,
        *,
        implementation: ControllerImplementation = "python",
    ) -> None:
        self._implementation = implementation
        self._budget = create_store_budget(implementation)
        self._loop = create_controller_loop(implementation, prefetch=False)
        super().__init__(
            l1_manager, l2_adapters, adapter_descriptors, policy, eviction_config
        )

    def _make_store_listener(self) -> StoreListener:
        return StoreListener(lambda: bool(self._l2_adapters))

    def report_status(self) -> dict:
        return {
            **super().report_status(),
            "implementation": self._implementation,
            "loop_implementation": self._loop.implementation,
        }

    def _store_loop(self) -> None:
        """Execute store operations in the order chosen by the scheduler."""
        self._loop.register(self._listener.get_event_fd(), "submission")
        self._loop.register(self._adapter_ctrl_efd.fileno(), "control")
        for fd, adapter_id in self._efd_to_adapter_index.items():
            self._loop.register(fd, "completion", adapter_id)
        self._efd_to_adapter_index.clear()

        while not self._stop_flag.is_set():
            actions, completed, _ = self._loop.poll(STORE_LOOP_POLL_TIMEOUT_MS)
            if self._stop_flag.is_set():
                break
            for action in actions:
                try:
                    if action == "control":
                        self._apply_scheduled_adapter_ops()
                    elif action == "writes":
                        self._process_l1_changes()
                    elif action == "complete":
                        self._complete_stores(completed)
                    elif action == "submit":
                        self._submit_queued()
                    elif action == "detach":
                        self._finish_scheduled_drains()
                    elif action == "retry":
                        self._retry_deferred_l1_deletions()
                except Exception:
                    logger.exception("Store controller failed handling %s", action)

    def _complete_stores(self, adapters: set[int]) -> None:
        try:
            self._drain_l2_store_completions(adapters)
        except Exception:
            logger.exception("Unexpected error draining L2 store completions")
        for task_key, task in list(self._in_flight_tasks.items()):
            try:
                self._advance_request(task_key, task)
            except Exception:
                logger.exception("Error advancing L2 store task %s", task_key)

    def _apply_scheduled_adapter_ops(self) -> None:
        """Apply queued add/remove ops on the store loop thread."""
        with self._adapter_ops_lock:
            ops = self._pending_adapter_ops
            self._pending_adapter_ops = []
        for op in ops:
            if isinstance(op, AddAdapterOp):
                self._l2_adapters[op.adapter_id] = op.adapter
                self._adapter_descriptors[op.adapter_id] = op.descriptor
                efd = op.adapter.get_store_event_fd()
                self._loop.register(efd, "completion", op.adapter_id)
                logger.info("StoreController attached adapter %d", op.adapter_id)
                op.done.set()
            elif isinstance(op, RemoveAdapterOp):
                if op.adapter_id not in self._l2_adapters:
                    # Already gone (double remove); signal so the caller
                    # doesn't block.
                    op.done.set()
                    continue
                # Mark draining; routing skips it immediately. The adapter
                # stays registered so in-flight completions still process.
                self._draining[op.adapter_id] = op.done
                logger.info(
                    "StoreController draining adapter %d (no new stores routed)",
                    op.adapter_id,
                )

    def _finish_scheduled_drains(self) -> None:
        """Detach draining adapters that no longer have in-flight tasks."""
        for adapter_id in list(self._draining):
            if self._adapter_in_use(adapter_id):
                continue
            adapter = self._l2_adapters.pop(adapter_id)
            self._adapter_descriptors.pop(adapter_id, None)
            efd = adapter.get_store_event_fd()
            try:
                self._loop.unregister(efd)
            except (KeyError, OSError):
                pass
            done = self._draining.pop(adapter_id)
            logger.info("StoreController detached adapter %d", adapter_id)
            done.set()

    def _process_new_keys(self, keys: list[ObjectKey]) -> None:
        """
        Queue a batch of newly written keys, one group per shape, then
        submit what the budget allows (see ``_submit_queued``). Keys marked
        L1-only (see :func:`is_l1_only`) are never queued, so no policy
        stores them to L2.

        Args:
            keys (list[ObjectKey]): Keys that finished writing to L1.
        """

        # A rewritten key is deleted again once its own store finishes.
        self._deferred_l1_deletions.difference_update(keys)
        # Lookups read unfull-chunk tails from L1 only, so an L2 copy would
        # never be read (#6747).
        keys = [key for key in keys if not is_l1_only(key)]
        for group in _group_keys_by_shape(keys).values():
            self._queued.append(group)
            self._queued_keys.update(group)

    def _release_lapsed_budget(self) -> None:
        """Stop counting stores whose read locks have lapsed."""
        if self._budget is not None:
            self._budget.expire(time.monotonic_ns())
            return
        super()._release_lapsed_budget()

    def _over_budget(self) -> bool:
        """Whether in-flight stores already read-lock the whole budget."""
        cfg = self._eviction_config
        in_flight_bytes = (
            self._in_flight_bytes if self._budget is None else self._budget.bytes()
        )
        if cfg is None or cfg.eviction_policy == "noop" or in_flight_bytes == 0:
            # Nothing in flight: let one group go even if it alone is larger.
            return False
        _, total_bytes = self._l1_manager.get_memory_usage()
        budget = total_bytes * cfg.trigger_watermark * (1 - cfg.eviction_ratio)
        return in_flight_bytes >= budget

    def _track_store(
        self,
        task_key: tuple[int, L2TaskId],
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> None:
        if self._budget is None:
            super()._track_store(task_key, keys, objects)
            return
        self._budget.record(
            task_key,
            time.monotonic_ns() + self._read_ttl_seconds * 1_000_000_000,
            keys,
            objects,
        )
        self._status_in_flight_count += 1

    def _finish_store_budget(
        self, task_key: tuple[int, L2TaskId], task: InFlightStoreTask
    ) -> None:
        if self._budget is None:
            super()._finish_store_budget(task_key, task)
        else:
            self._budget.finish(task_key)

    def _cleanup_in_flight_tasks(self) -> None:
        super()._cleanup_in_flight_tasks()
        if self._budget is not None:
            self._budget.clear()
