# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust store controller."""

# Standard
from collections import Counter, OrderedDict, deque
from collections.abc import Callable
import threading
import time

# First Party
from lmcache.v1.distributed.api import ObjectKey, is_l1_only
from lmcache.v1.distributed.config import EvictionConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.rust_backend.config import ControllerImplementation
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
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.platform import (
    create_event_notifier,
)


class StoreListener(_BaseStoreListener):
    def __init__(self, has_adapters: Callable[[], bool] | None = None) -> None:
        self._has_adapters = has_adapters
        self._pending_keys: list[ObjectKey] = []
        # Keys deleted from L1 since the last pop. A pending key deleted
        # before the pop leaves ``_pending_keys``.
        self._deleted_keys: list[ObjectKey] = []
        self._lock = threading.Lock()
        self._event_fd = create_event_notifier()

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
        self._l1_manager = l1_manager
        self._eviction_config = eviction_config
        self._l2_adapters: dict[int, L2AdapterInterface] = {
            desc.index: adapter
            for desc, adapter in zip(adapter_descriptors, l2_adapters, strict=True)
        }
        self._adapter_descriptors: dict[int, L2AdapterDescriptor] = {
            desc.index: desc for desc in adapter_descriptors
        }
        self._policy = policy

        # Adapters that are being drained and will be removed after all
        # the in-flight operations are done.
        self._draining: dict[int, threading.Event] = {}

        # Control-plane queue for runtime add/remove, used by the internal
        # loop thread
        self._adapter_ops_lock = threading.Lock()
        self._pending_adapter_ops: list[AddAdapterOp | RemoveAdapterOp] = []
        self._adapter_ctrl_efd = create_event_notifier()

        self._listener = StoreListener(lambda: bool(self._l2_adapters))
        self._l1_manager.register_listener(self._listener)
        self._event_bus = get_event_bus()

        # (adapter_index, task_id) -> InFlightStoreTask
        # Composite key is needed because task IDs are only unique
        # within a single adapter, not across adapters.
        self._in_flight_tasks: dict[tuple[int, L2TaskId], InFlightStoreTask] = {}
        # Stored keys whose L1 deletion was refused because a reader held them.
        # Only the store loop thread changes these.
        self._deferred_l1_deletions: set[ObjectKey] = set()
        self._last_l1_deletion_retry = 0.0

        # Shadow counter for status reporting (updated in background loop)
        self._status_in_flight_count: int = 0

        # Same-shape key groups waiting for the budget.
        self._queued: deque[list[ObjectKey]] = deque()
        # The keys in ``_queued``, so deletions needn't scan the queue.
        self._queued_keys: set[ObjectKey] = set()
        # Read-locked keys still counted against the budget -> (stores holding
        # it, physical L1 size). A key stored to several adapters counts once.
        self._locked_objects: dict[ObjectKey, tuple[int, int]] = {}
        self._in_flight_bytes: int = 0
        self._read_ttl_seconds = l1_manager.config.read_ttl_seconds
        # In-flight tasks still counted against the budget -> when their read
        # locks lapse. Deadlines ascend in insertion order.
        self._budget_deadlines: OrderedDict[tuple[int, L2TaskId], float] = OrderedDict()

        StoreController._gauge_target = self
        StoreController._gauge_targets[l1_manager.config.tag] = self
        if not StoreController._gauge_registered:
            StoreController._gauge_registered = True
            register_gauge(
                "lmcache.l2_store",
                "lmcache_mp.num_inflight_l2_stores",
                "L2 store tasks currently executing, per adapter",
                lambda: [
                    observation
                    for c in list(StoreController._gauge_targets.values())
                    for observation in c.get_inflight_stores_observations()
                ],
            )
            register_gauge(
                "lmcache.l2_store",
                "lmcache_mp.l2_store_adapters",
                (
                    "Count of L2 adapters attached to the store controller, "
                    "tagged by ``state`` (active or draining)."
                ),
                lambda: [
                    (count, {**attrs, "l1_tag": tag})
                    for tag, c in list(StoreController._gauge_targets.items())
                    for count, attrs in c.get_adapter_state_observations()
                ],
            )

        self._stop_flag = threading.Event()
        self._thread = threading.Thread(
            target=self._store_loop,
            daemon=True,
        )

    def report_status(self) -> dict:
        """Return a status dict for the store controller."""
        is_healthy = self._thread.is_alive()
        num_draining = len(self._draining)
        return {
            "is_healthy": is_healthy,
            "thread_alive": is_healthy,
            "implementation": self._implementation,
            "loop_implementation": self._loop.implementation,
            "pending_keys_count": self._listener.pending_count(),
            "in_flight_task_count": self._status_in_flight_count,
            "queued_keys_count": len(self._queued_keys),
            "num_l2_adapters": len(self._l2_adapters),
            "num_active_adapters": len(self._l2_adapters) - num_draining,
            "num_draining_adapters": num_draining,
            "deferred_l1_deletion_count": len(self._deferred_l1_deletions),
        }

    def _store_loop(self) -> None:
        """Execute store operations in the order chosen by the scheduler."""
        self._loop.register(self._listener.get_event_fd(), "submission")
        self._loop.register(self._adapter_ctrl_efd.fileno(), "control")
        for adapter_id, adapter in self._l2_adapters.items():
            self._loop.register(adapter.get_store_event_fd(), "completion", adapter_id)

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
        now = time.monotonic()
        while self._budget_deadlines:
            task_key, deadline = next(iter(self._budget_deadlines.items()))
            if deadline > now:
                break
            del self._budget_deadlines[task_key]
            self._release_budget(self._in_flight_tasks[task_key])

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

    def _submit_store_for_single_shape(self, keys: list[ObjectKey]) -> None:
        """Submit ``keys`` (all same shape) to their target adapters."""
        # Only route to adapters that are live (not draining). Descriptors
        # for draining adapters are kept for in-flight completion handling
        # but excluded here so no new task targets them.
        routing_descriptors = [
            desc
            for adapter_id, desc in self._adapter_descriptors.items()
            if adapter_id not in self._draining
        ]
        plan = self._policy.select_store_targets(keys, routing_descriptors)

        l1_mgr = self._l1_manager

        for adapter_index, target_keys in plan.items():
            if not target_keys:
                continue

            if adapter_index not in self._l2_adapters:
                logger.error(
                    "StorePolicy returned invalid adapter id %d "
                    "(not among attached adapters). Skipping.",
                    adapter_index,
                )
                continue

            # Reserve read to get MemoryObj references and hold read locks
            read_results = l1_mgr.reserve_read(target_keys)

            successful_keys = []
            successful_objs = []
            not_found_keys: list[ObjectKey] = []
            write_locked_keys: list[ObjectKey] = []
            for key in target_keys:
                result = read_results.get(key)
                if result is None:
                    continue
                err, obj = result
                if err != L1Error.SUCCESS or obj is None:
                    if err == L1Error.KEY_NOT_EXIST:
                        not_found_keys.append(key)
                    elif err == L1Error.KEY_NOT_READABLE:
                        write_locked_keys.append(key)
                    logger.debug(
                        "Skipping key %s for L2 store (adapter %d): %s",
                        key,
                        adapter_index,
                        err,
                    )
                    continue
                successful_keys.append(key)
                successful_objs.append(obj)

            # L1 read-failure anomaly reporting: target_keys come from an
            # L1_WRITE_FINISHED notification, so failing to reserve_read them
            # immediately after means an unexpected eviction or lock race.
            if not_found_keys:
                self._event_bus.publish(
                    Event(
                        event_type=EventType.L1_READ_FAILED,
                        metadata={
                            "during": "l2_store",
                            "reason": "not_found",
                            "keys": not_found_keys,
                        },
                    )
                )
            if write_locked_keys:
                self._event_bus.publish(
                    Event(
                        event_type=EventType.L1_READ_FAILED,
                        metadata={
                            "during": "l2_store",
                            "reason": "write_locked",
                            "keys": write_locked_keys,
                        },
                    )
                )

            if not successful_keys:
                continue

            adapter = self._l2_adapters[adapter_index]
            try:
                task_id = adapter.submit_store_task(successful_keys, successful_objs)
            except Exception:
                logger.exception(
                    "Failed to submit store task to adapter %d for %d keys.",
                    adapter_index,
                    len(successful_keys),
                )
                l1_mgr.finish_read(successful_keys)
                continue

            self._in_flight_tasks[(adapter_index, task_id)] = InFlightStoreTask(
                adapter_index=adapter_index,
                keys=successful_keys,
                read_locked_keys=list(successful_keys),
            )
            if self._budget is not None:
                self._budget.record(
                    (adapter_index, task_id),
                    time.monotonic_ns() + self._read_ttl_seconds * 1_000_000_000,
                    successful_keys,
                    successful_objs,
                )
            else:
                self._budget_deadlines[(adapter_index, task_id)] = (
                    time.monotonic() + self._read_ttl_seconds
                )
                for key, obj in zip(successful_keys, successful_objs, strict=True):
                    holders, size = self._locked_objects.get(key, (0, 0))
                    if holders == 0:
                        size = obj.get_physical_size()
                        self._in_flight_bytes += size
                    self._locked_objects[key] = (holders + 1, size)
            self._status_in_flight_count += 1

            # All objects for a single store task share one layout (L1
            # allocates uniform MemoryObjs per chunk), so total bytes is
            # size * count — avoids summing N identical values.
            total_bytes = successful_objs[0].get_size() * len(successful_objs)
            self._event_bus.publish(
                Event(
                    event_type=EventType.L2_STORE_SUBMITTED,
                    metadata={
                        "adapter_index": adapter_index,
                        "task_id": task_id,
                        "l2_name": self._adapter_descriptors[adapter_index].type_name,
                        "key_count": len(successful_keys),
                        "total_bytes": total_bytes,
                        "key_count_per_salt": Counter(
                            k.cache_salt for k in successful_keys
                        ),
                    },
                )
            )

            logger.debug(
                "Submitted store task %d to adapter %d with %d keys.",
                task_id,
                adapter_index,
                len(successful_keys),
            )

    def _finalize_store(
        self,
        task_key: tuple[int, L2TaskId],
        task: InFlightStoreTask,
    ) -> None:
        """Release read locks, publish completion, apply policy L1 deletions
        on success, and remove the tracking entry."""
        adapter_index, task_id = task_key
        l1_mgr = self._l1_manager
        success = task.l2_store_result

        l1_mgr.finish_read(task.read_locked_keys)
        if self._budget is not None:
            self._budget.finish(task_key)
        elif self._budget_deadlines.pop(task_key, None) is not None:
            self._release_budget(task)
        del self._in_flight_tasks[task_key]
        self._status_in_flight_count -= 1

        l2_name = self._adapter_descriptors[adapter_index].type_name
        completion_meta: dict[str, object] = {
            "adapter_index": adapter_index,
            "task_id": task_id,
            "l2_name": l2_name,
            "bytes_transferred": task.l2_bytes_transferred,
        }
        if success:
            self._event_bus.publish(
                Event(
                    event_type=EventType.L2_STORE_COMPLETED,
                    metadata={
                        **completion_meta,
                        "succeeded_count": len(task.keys),
                        "failed_count": 0,
                        "key_count_per_salt": Counter(k.cache_salt for k in task.keys),
                    },
                )
            )
            logger.debug(
                "L2 store task %d completed: adapter %d, %d keys.",
                task_id,
                adapter_index,
                len(task.keys),
            )
            delete_keys = self._policy.select_l1_deletions(
                task.keys, self._adapter_descriptors[adapter_index]
            )
            if delete_keys:
                self._delete_from_l1(delete_keys)
        else:
            self._event_bus.publish(
                Event(
                    event_type=EventType.L2_STORE_COMPLETED,
                    metadata={
                        **completion_meta,
                        "succeeded_count": 0,
                        "failed_count": len(task.keys),
                    },
                )
            )
            logger.warning(
                "Store task %d to adapter %d failed for keys: %s",
                task_id,
                adapter_index,
                task.keys,
            )

    def _cleanup_in_flight_tasks(self) -> None:
        """
        Release all held read locks for any in-flight tasks that
        haven't completed, and drop the queued keys. Called during stop().
        """
        l1_mgr = self._l1_manager
        for (adapter_index, task_id), task in self._in_flight_tasks.items():
            logger.warning(
                "Cleaning up in-flight store task %d (adapter %d, %d keys).",
                task_id,
                adapter_index,
                len(task.read_locked_keys),
            )
            l1_mgr.finish_read(task.read_locked_keys)
        self._in_flight_tasks.clear()
        self._status_in_flight_count = 0
        if self._budget is not None:
            self._budget.clear()
        self._locked_objects.clear()
        self._in_flight_bytes = 0
        self._budget_deadlines.clear()
        self._queued.clear()
        self._queued_keys.clear()
