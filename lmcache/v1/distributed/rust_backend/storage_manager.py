# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust storage manager."""

# Standard
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Iterator
import threading
import time

# First Party
from lmcache.lmcache_native import PeriodicEventNotifier
from lmcache.v1.common.errors import LMCacheTimeoutError
from lmcache.v1.common.logging import lmcache_deprecate
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchHandle,
)
from lmcache.v1.distributed.config import requires_single_l1_memory_region
from lmcache.v1.distributed.error import L1Error, strerror
from lmcache.v1.distributed.internal_api import (
    L1ManagerInterface,
    L1OperationResult,
    L2AdapterListener,
)
from lmcache.v1.distributed.l1_manager import DevDaxL1Manager
from lmcache.v1.distributed.l1_manager.rust_dram import RustDramL1Manager
from lmcache.v1.distributed.l2_adapters import create_l2_adapter
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import L2AdapterConfigBase
from lmcache.v1.distributed.l2_adapters.serde_wrapper import SerdeL2AdapterWrapper
from lmcache.v1.distributed.quota_manager import QuotaManager
from lmcache.v1.distributed.rust_backend.config import StorageManagerConfig
from lmcache.v1.distributed.rust_backend.eviction_controller import L1EvictionController
from lmcache.v1.distributed.rust_backend.factory import create_l1_managers
from lmcache.v1.distributed.rust_backend.internal_api import L1OrderedReadViews
from lmcache.v1.distributed.rust_backend.prefetch_controller import PrefetchController
from lmcache.v1.distributed.rust_backend.store_controller import StoreController
from lmcache.v1.distributed.rust_backend.utils import resolve_l1_affinity
from lmcache.v1.distributed.serde import create_serde_processor
from lmcache.v1.distributed.storage_controllers import (
    L2AdapterEvictionState,
    L2EvictionController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    create_prefetch_policy,
)
from lmcache.v1.distributed.storage_controllers.store_policy import (
    create_store_policy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)
from lmcache.v1.distributed.storage_controllers.write_policy import (
    DefaultWritePolicy,
    create_write_policy,
)
from lmcache.v1.distributed.storage_manager import (
    _L1_WRITE_TAG,
    L1WriteCompletion,
)
from lmcache.v1.distributed.storage_manager import StorageManager as _BaseStorageManager
from lmcache.v1.distributed.storage_manager import (
    logger,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.mp_observability.trace.decorator import (
    enable_tracing,
    is_tracing_enabled,
    publish_call_event,
)
from lmcache.v1.platform import HAS_EVENTFD

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed._rust_core import ObjectKeyBatch, StoragePlanner
    from lmcache.v1.distributed.l1_manager.rust_dram import RustTransferBatch


def _validate_write_targets(
    keys: list[ObjectKey],
    targets: dict[int, list[ObjectKey]],
    registered: Mapping[int, L1ManagerInterface],
) -> None:
    """Check a write policy answer before any L1 is touched.

    Raises:
        ValueError: A target is not a registered L1 manager id, or the
            targets do not contain every key exactly once.
    """
    unknown = [owner for owner in targets if owner not in registered]
    if unknown:
        raise ValueError(
            f"The write policy selected unregistered L1 managers: {unknown}"
        )
    placed = Counter(key for group in targets.values() for key in group)
    if placed != Counter(keys):
        raise ValueError("The write policy must place every key exactly once")
    if len(placed) != sum(len(set(group)) for group in targets.values()):
        raise ValueError("The write policy must use one L1 manager per distinct key")


def _create_native_planner(
    config: StorageManagerConfig, owners: list[int]
) -> "StoragePlanner | None":
    if config.storage_implementation == "python":
        return None
    try:
        # First Party
        from lmcache.v1.distributed._rust_core import StoragePlanner
    except ImportError as exc:
        raise RuntimeError(
            "Rust StorageManager requires the LMCache Rust core extension"
        ) from exc
    return StoragePlanner(owners)


class StorageManager(_BaseStorageManager):
    def __init__(self, config: StorageManagerConfig) -> None:
        """Create the configured L1 managers and their affinity-bound L2 controllers.

        Args:
            config: L1 managers, L2 adapters, eviction, policy and notifier
                settings.

        Raises:
            ValueError: An L1 configuration is invalid or maps a Device-DAX
                range another L1 owns, no L1 has the memory tags an L2 adapter
                wants, or a policy name is unknown.
        """
        with ExitStack() as cleanup:
            self._event_bus = get_event_bus()

            # L1 Managers:
            self._l1_managers: list[L1ManagerInterface] = create_l1_managers(
                config.l1_manager_configs
            )
            for manager in self._l1_managers:
                cleanup.callback(manager.close)

            self._l1_managers_by_id = {m.l1_manager_id: m for m in self._l1_managers}
            self._native_request_keys = config.native_request_keys
            self._default_prefetch_policy = config.prefetch_policy == "default"
            self._planner = _create_native_planner(
                config, list(self._l1_managers_by_id)
            )

            self._write_policy = create_write_policy(config.write_policy)

            # L1 Eviction:
            self._eviction_controllers = [
                L1EvictionController(m, m.config.eviction or config.eviction_config)
                for m in self._l1_managers
            ]
            for eviction_controller in self._eviction_controllers:
                eviction_controller.start()
                cleanup.callback(eviction_controller.stop)

            # Locks:
            # Serializes L1/L2 additions and L2 adapter registration/deletion.
            # Held from ownership check through add, before allocator/device locks.
            self._lifecycle_lock = threading.Lock()
            # Keeps capacity snapshots ordered by the point at which they are
            # built. Registration can publish concurrently with runtime changes.
            self._capacity_publish_lock = threading.Lock()
            # Guards _l2_adapters, _adapter_descriptors and _closing_adapters.
            self._adapters_lock = threading.Lock()

            # L2 adapters:
            self._next_adapter_id = 0
            self._registered_l2_listeners: list[L2AdapterListener] = []
            self._l2_adapters: dict[int, L2AdapterInterface] = {}
            self._adapter_descriptors: dict[int, L2AdapterDescriptor] = {}
            # Adapters detached from the controllers whose close() failed:
            # still registered so delete_l2_adapter can retry, but no longer
            # active for reads, touches, status or capacity.
            self._closing_adapters: set[int] = set()

            # Before the adapters, so an unwind closes them first.
            PeriodicEventNotifier.create(
                interval_ms=config.periodic_notifier_interval_ms,
                use_eventfd=HAS_EVENTFD,
            )
            cleanup.callback(PeriodicEventNotifier.shutdown)

            for ac in config.l2_adapter_config.adapters:
                self._check_l2_device_ranges_unowned(ac)
                adapter_id, adapter, descriptor = self._build_l2_adapter(ac)
                cleanup.callback(adapter.close)
                self._l2_adapters[adapter_id] = adapter
                self._adapter_descriptors[adapter_id] = descriptor

            # Per-cache_salt quota registry. Shared across the L2 eviction
            # controller (reads quotas each cycle) and the HTTP quota
            # endpoints (CRUD). Present even when no adapter uses
            # IsolatedLRU so the HTTP layer has a stable ``quota_manager``
            # reference. No explicit cleanup on close — the registry is
            # just a dict protected by a lock and has no OS resources.
            self._quota_manager = QuotaManager()

            # Unified L2 eviction controller for all adapters with eviction
            # config. Aggregate-usage policies (``LRU``, ``noop``) need
            # ``max_capacity_bytes > 0`` to compute a usage fraction;
            # adapters without capacity are skipped for those. Isolated
            # policies (``IsolatedLRU``) operate on per cache_salt byte
            # counts which the base class tracks regardless of capacity,
            # so they are wired up unconditionally.
            l2_eviction_states: list[L2AdapterEvictionState] = []
            for adapter_id, ac in zip(
                self._l2_adapters, config.l2_adapter_config.adapters, strict=True
            ):
                adapter = self._l2_adapters[adapter_id]
                if self._should_enable_l2_eviction(adapter, ac.eviction_config):
                    assert ac.eviction_config is not None  # make linter happy
                    l2_eviction_states.append(
                        L2AdapterEvictionState(
                            adapter_id=adapter_id,
                            adapter=adapter,
                            eviction_config=ac.eviction_config,
                        )
                    )
            self._l2_eviction_controller = L2EvictionController(
                l2_eviction_states, quota_manager=self._quota_manager
            )
            self._l2_eviction_controller.start()
            cleanup.callback(self._l2_eviction_controller.stop)

            # Storage controllers:
            # Controllers receive the initial set as ordered lists; they key
            # their own copies by ``descriptor.index`` (== adapter_id) and learn
            # of later changes via add_adapter/request_remove_adapter.
            self._store_controllers = {}
            for manager in self._l1_managers:
                descriptors = [
                    d
                    for d in self._adapter_descriptors.values()
                    if self._l2_owner_id(d.config) == manager.l1_manager_id
                ]
                controller = StoreController(
                    manager,
                    [self._l2_adapters[d.index] for d in descriptors],
                    descriptors,
                    create_store_policy(config.store_policy, self._l1_managers),
                    eviction_config=manager.config.eviction or config.eviction_config,
                    implementation=config.controller_implementation,
                )
                self._store_controllers[manager.l1_manager_id] = controller
                controller.start()
                cleanup.callback(controller.stop)

            self._prefetch_controller = PrefetchController(
                l1_managers=list(self._l1_managers),
                l1_manager_descriptors=[
                    L1ManagerDescriptor(index=m.l1_manager_id, config=m.config)
                    for m in self._l1_managers
                ],
                l2_adapters=list(self._l2_adapters.values()),
                adapter_descriptors=list(self._adapter_descriptors.values()),
                policy=create_prefetch_policy(config.prefetch_policy),
                inflight_watermark=config.prefetch_inflight_watermark,
                implementation=config.controller_implementation,
                resolve_affinity=self._l2_owner_id,
            )
            self._prefetch_controller.start()
            cleanup.callback(self._prefetch_controller.stop)

            # L2 usage gauge — one observation per adapter, tagged by
            # ``l2_name``.  Parallel to the L1 ``l1_memory_usage_bytes`` gauge.
            register_gauge(
                "lmcache.l2",
                "lmcache_mp.l2_usage_bytes",
                (
                    "Bytes currently held in each L2 adapter, tagged by "
                    "``l2_name`` (one observation per adapter)."
                ),
                self.get_l2_usages,
            )
            cleanup.pop_all()

    def native_request_l1(self) -> RustDramL1Manager | None:
        """Return the sole native owner for requests with positional leases."""
        if self._native_request_keys and len(self._l1_managers) == 1:
            manager = self._l1_managers[0]
            if isinstance(manager, RustDramL1Manager):
                return manager
        return None

    def native_request_read_l1(self) -> RustDramL1Manager | None:
        manager = self.native_request_l1()
        with self._adapters_lock:
            has_adapters = bool(self._l2_adapters)
        if (
            manager is None
            or is_tracing_enabled()
            or not self._default_prefetch_policy
            or has_adapters
            or self._event_bus.has_subscribers(EventType.SM_READ_PREFETCHED_FINISHED)
            or not manager.can_read_native_requests()
        ):
            return None
        return manager

    def native_request_write_l1(self) -> RustDramL1Manager | None:
        """Use positions when policy and observers can consume a native write."""
        manager = self.native_request_l1()
        if (
            manager is None
            or type(self._write_policy) is not DefaultWritePolicy
            or is_tracing_enabled()
            or self._event_bus.has_subscribers(EventType.SM_WRITE_RESERVED)
            or self._event_bus.has_subscribers(EventType.SM_WRITE_FINISHED)
            or self._event_bus.has_subscribers(EventType.L1_ALLOCATION_FAILED)
            or not manager.can_write_native_requests()
        ):
            return None
        return manager

    def reserve_native_write(
        self,
        manager: RustDramL1Manager,
        batch: "ObjectKeyBatch",
        layout: MemoryLayoutDesc,
    ) -> "RustTransferBatch":
        return manager._reserve_transfer_batch(batch, layout, _L1_WRITE_TAG)

    def finish_native_write(
        self,
        manager: RustDramL1Manager,
        batch: "ObjectKeyBatch",
        objects: "RustTransferBatch",
        commit: bool,
        extra_attributes: dict[str, object] | None,
    ) -> None:
        manager._finish_transfer_batch(
            batch, objects, _L1_WRITE_TAG, commit, extra_attributes
        )

    @enable_tracing(
        "lmcache.v1.distributed.storage_manager.StorageManager.reserve_write"
    )
    def reserve_write(
        self,
        keys: list[ObjectKey],
        layout_desc: MemoryLayoutDesc,
        is_temporary: bool = False,
    ) -> dict[ObjectKey, MemoryObj]:
        """
        Reserve the object for writing into the storage manager.

        Args:
            keys (list[ObjectKey]): List of object keys to reserve for writing.
            layout_desc (MemoryLayoutDesc): Description of the memory layout
                for the objects to be reserved.
            is_temporary: Store the objects as temporary: L1 deletes each one
                when its last read lock is released, and never offloads it
                to L2.
        Returns:
            dict[ObjectKey, MemoryObj]: A dictionary mapping object keys to their
                reserved memory objects. Note that not all requested keys could be
                reserved (e.g., out of memory or write conflict)

        Raises:
            ValueError: The write policy selected an unregistered L1 manager
                or did not place every key exactly once.
        """
        targets = self._write_policy.select_write_targets(keys, self._l1_managers)
        plan = self._plan_write_targets(keys, targets)
        reserve_result: dict[ObjectKey, L1OperationResult] = {}
        completed: list[tuple[int, dict[ObjectKey, L1OperationResult]]] = []
        try:
            for owner, group in plan:
                outcomes = self._l1_managers_by_id[owner].reserve_write(
                    keys=group,
                    is_temporary=[is_temporary] * len(group),
                    layout_desc=layout_desc,
                    tag=_L1_WRITE_TAG,
                )
                completed.append((owner, outcomes))
                reserve_result.update(outcomes)
        except Exception:
            for owner, outcomes in reversed(completed):
                reserved = [
                    key for key, (_, obj) in outcomes.items() if obj is not None
                ]
                if reserved:
                    try:
                        self._l1_managers_by_id[owner].finish_write_and_delete(
                            reserved, tag=_L1_WRITE_TAG
                        )
                    except Exception:
                        logger.exception(
                            "Could not roll back reservations on L1 %d", owner
                        )
            raise

        # Report in request order, whatever grouping the policy chose.
        result = {k: m for k in keys if (m := reserve_result[k][1]) is not None}
        successful_keys = list(result.keys())
        failed_keys = [k for k in keys if reserve_result[k][1] is None]
        self._event_bus.publish(
            Event(
                event_type=EventType.SM_WRITE_RESERVED,
                metadata={
                    "succeeded_keys": successful_keys,
                    "failed_keys": failed_keys,
                },
            )
        )

        oom_keys = [k for k in keys if reserve_result[k][0] == L1Error.OUT_OF_MEMORY]
        if oom_keys:
            self._event_bus.publish(
                Event(
                    event_type=EventType.L1_ALLOCATION_FAILED,
                    metadata={"during": "l1_store", "keys": oom_keys},
                )
            )

        return result

    @contextmanager
    def read_prefetched_results(
        self,
        keys: list[ObjectKey],
        l1_owners: dict[ObjectKey, int] | None = None,
    ) -> Iterator[list[MemoryObj] | None]:
        """
        Read the memory objects from L1 storage that has been prefetched beforehand.
        Yielding an optional list of memory objects corresponding to the requested
        keys. If any the object is not found in L1, None is yielded.

        Args:
            keys (list[ObjectKey]): List of object keys to reserve for reading.

        Returns:
            Iterator[list[MemoryObj] | None]: An iterator yielding an optional list of
                memory objects corresponding to the requested keys.

        Note:
            If any object is not found in L1 storage, None is yielded. In this case,
            this function will release release the read lock of all successfully read
            memory objects when exiting the context.

            If the caller raised exception during the processing of the yielded memory
            objects, this function will ensure that the read locks will be decreased.
        """
        # Manual TRACE_CALL emission for the context manager.  The
        # ``@enable_tracing`` decorator cannot wrap a ``@contextmanager``
        # generator function (it would publish the call to the wrapper
        # rather than to ``__enter__``).  Emit enter/exit events
        # directly, gated on the tracing flag for zero overhead when
        # disabled.
        if is_tracing_enabled():
            publish_call_event(
                "lmcache.v1.distributed.storage_manager."
                "StorageManager.read_prefetched_results.__enter__",
                {"keys": keys},
            )
        good_keys: list[ObjectKey] = []
        good_objs: list[MemoryObj] = []
        bad_keys: list[ObjectKey] = []
        not_found_keys: list[ObjectKey] = []
        write_locked_keys: list[ObjectKey] = []
        all_good = True
        ordered = self._read_ordered_views(keys, l1_owners)
        if ordered is not None:
            good_keys, good_objs = ordered
        else:
            for k, (e, o) in self._read_objects(keys, l1_owners).items():
                if o is None:
                    logger.error(
                        "Failed to read prefetched object %s from L1 storage: %s",
                        k,
                        strerror(e),
                    )
                    bad_keys.append(k)
                    all_good = False
                    if e == L1Error.KEY_NOT_EXIST:
                        not_found_keys.append(k)
                    elif e == L1Error.KEY_NOT_READABLE:
                        write_locked_keys.append(k)
                    continue

                good_keys.append(k)
                good_objs.append(o)

        # L1 read-failure anomaly reporting: unsafe_read is required to be
        # called post-reserve_read, so any failure here is a lock/eviction
        # race, not a normal cache miss.
        if not_found_keys:
            self._event_bus.publish(
                Event(
                    event_type=EventType.L1_READ_FAILED,
                    metadata={
                        "during": "l1_retrieve",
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
                        "during": "l1_retrieve",
                        "reason": "write_locked",
                        "keys": write_locked_keys,
                    },
                )
            )

        successfully_yielded = False

        try:
            yield good_objs if all_good else None
            successfully_yielded = True
        except Exception:
            logger.exception(
                "Exception occurred while processing read prefetched results",
            )
            raise
        finally:
            # Decrease the read lock for all successfully read memory objects
            # if None is yielded or exception occurs during caller's processing
            if not all_good or not successfully_yielded:
                self._finish_read_objects(good_keys, 1, l1_owners)
                self._event_bus.publish(
                    Event(
                        event_type=EventType.SM_READ_PREFETCHED_FINISHED,
                        metadata={
                            "succeeded_keys": good_keys,
                            "failed_keys": bad_keys,
                        },
                    )
                )
            if is_tracing_enabled():
                publish_call_event(
                    "lmcache.v1.distributed.storage_manager."
                    "StorageManager.read_prefetched_results.__exit__",
                    {"keys": keys},
                )

    def abandon_prefetch_task(self, handle: PrefetchHandle) -> dict[ObjectKey, int]:
        """
        Give up a prefetch task whose status nobody will query.

        Args:
            handle (PrefetchHandle): The handle of the prefetch task.

        Returns:
            The read locks the caller must release (e.g. with
            finish_read_prefetched), as key to the id of the L1 manager
            holding it. Empty while the task is in progress, which then
            releases them itself, and after its result was queried.

        Note:
            Keys of a task older than their L1 manager's read-lock TTL are
            left out: the lock has expired or been extended by other
            readers, and releasing it could take a later reader's lock.
        """
        l1_owners = self._prefetch_controller.abandon_prefetch_request(
            handle.prefetch_request_id
        )
        task_age = time.monotonic() - handle.submit_time
        if self._planner is not None:
            pairs = list(l1_owners.items())
            ttl = [
                self._l1_managers_by_id[owner].config.read_ttl_seconds
                for _, owner in pairs
            ]
            return dict(
                pairs[pos] for pos in self._planner.live_read_positions(task_age, ttl)
            )
        return {
            key: owner
            for key, owner in l1_owners.items()
            if task_age < self._l1_managers_by_id[owner].config.read_ttl_seconds
        }

    def add_l2_adapter(self, config: L2AdapterConfigBase) -> int:
        """Blocking function to add a new L2 adapter at runtime. Thread-safe.

        Args:
            config: The adapter configuration.

        Returns:
            The stable id assigned to the new adapter.

        Raises:
            ValueError: If no L1 has the memory tags the adapter wants, the
                adapter registers a single L1 memory region while its L1 spans
                more than one Device-DAX arena, or a DAX device is already
                mapped by L1 or another L2 adapter.
        """
        with self._lifecycle_lock:
            # Mirror of the check in add_l1_devdax_device: a single-region
            # adapter may only be added while L1 is exactly one memory region.
            adapter_name = requires_single_l1_memory_region(config)
            manager = self._l1_managers_by_id[self._l2_owner_id(config)]
            region_count = (
                manager.memory_region_count()
                if isinstance(manager, DevDaxL1Manager)
                else 1
            )
            if adapter_name is not None and region_count > 1:
                raise ValueError(
                    f"{adapter_name} registers a single L1 memory region, but "
                    f"L1 currently spans {region_count} regions (more than one "
                    "Device-DAX arena); remove the additional Device-DAX "
                    "regions before adding it"
                )
            self._check_l2_device_ranges_unowned(config)
            adapter_id, adapter, descriptor = self._build_l2_adapter(config)
            for listener in self._registered_l2_listeners:
                adapter.register_listener(listener)
            with self._adapters_lock:
                self._l2_adapters[adapter_id] = adapter
                self._adapter_descriptors[adapter_id] = descriptor
            owner = manager.l1_manager_id
            self._store_controllers[owner].add_adapter(adapter_id, adapter, descriptor)
            self._prefetch_controller.add_adapter(adapter_id, adapter, descriptor)
            if self._should_enable_l2_eviction(adapter, config.eviction_config):
                assert config.eviction_config is not None  # make linter happy
                self._l2_eviction_controller.add_adapter_state(
                    L2AdapterEvictionState(
                        adapter_id=adapter_id,
                        adapter=adapter,
                        eviction_config=config.eviction_config,
                    )
                )
            logger.info("Added L2 adapter %d (%s)", adapter_id, descriptor.type_name)
            self._publish_capacity_changed()
            return adapter_id

    def delete_l2_adapter(self, adapter_id: int, timeout: float = 30.0) -> None:
        """Blocking function to drain the L2 adapter gracefully at runtime.
        Thread-safe.

        Stops routing new stores/prefetches to the adapter, waits for its
        in-flight work to finish, removes it from the controllers, and
        closes it.

        Args:
            adapter_id: Stable id of the adapter to remove.
            timeout: Maximum seconds to wait for in-flight work to drain.

        Raises:
            ValueError: If no adapter with ``adapter_id`` is active.
            TimeoutError: If draining did not complete within ``timeout``;
                the adapter is left active (draining) so the caller can
                retry.
            Exception: Whatever the adapter's ``close`` raises. By then the
                controllers and the L2 eviction state have already dropped
                the adapter and it is no longer active (``l2_adapters``,
                status, touches and capacity exclude it); it stays only in
                the registry, so a retry skips the drain and closes it again.
        """
        with self._lifecycle_lock:
            if adapter_id not in self._l2_adapters:
                raise ValueError(f"No L2 adapter with id {adapter_id}")

            adapter = self._l2_adapters[adapter_id]
            if adapter_id not in self._closing_adapters:
                deadline = time.monotonic() + timeout
                owner = self._l2_owner_id(self._adapter_descriptors[adapter_id].config)
                store_done = self._store_controllers[owner].request_remove_adapter(
                    adapter_id
                )
                prefetch_done = self._prefetch_controller.request_remove_adapter(
                    adapter_id
                )
                if not store_done.wait(timeout=max(0.0, deadline - time.monotonic())):
                    raise LMCacheTimeoutError(
                        f"Timed out draining adapter {adapter_id} from store controller"
                    )
                if not prefetch_done.wait(
                    timeout=max(0.0, deadline - time.monotonic())
                ):
                    raise LMCacheTimeoutError(
                        f"Timed out draining adapter {adapter_id} from prefetch "
                        "controller"
                    )
                self._l2_eviction_controller.remove_adapter_state(adapter_id)
                # From here the adapter is detached: not active, but kept in
                # the registry until its close succeeds.
                with self._adapters_lock:
                    self._closing_adapters.add(adapter_id)
                self._publish_capacity_changed()

            adapter.close()
            with self._adapters_lock:
                del self._l2_adapters[adapter_id]
                self._adapter_descriptors.pop(adapter_id, None)
                self._closing_adapters.discard(adapter_id)
            logger.info("Deleted L2 adapter %d", adapter_id)

    def report_status(self) -> dict:
        """Return per-L1 status and aggregate health; retain single-L1 field names."""
        managers = self._l1_managers
        tags = [m.config.tag for m in managers]
        l1s = {m.config.tag: m.report_status() for m in managers}
        capacities: dict[str, int] = defaultdict(int)
        for m in managers:
            capacities[m.backend_type.value] += m.get_capacity_bytes()
        stores = {
            m.config.tag: self._store_controllers[m.l1_manager_id].report_status()
            for m in managers
        }
        evictions = {
            tag: c.report_status()
            for tag, c in zip(tags, self._eviction_controllers, strict=True)
        }
        prefetch = self._prefetch_controller.report_status()
        l2_eviction = self._l2_eviction_controller.report_status()
        adapters = [a.report_status() for _id, _desc, a in self._snapshot_adapters()]
        result = {
            "implementation": "python" if self._planner is None else "rust",
            "is_healthy": all(
                c["is_healthy"]
                for c in [
                    *l1s.values(),
                    *stores.values(),
                    *evictions.values(),
                    prefetch,
                    l2_eviction,
                    *adapters,
                ]
            ),
            "l1_managers": l1s,
            "store_controllers": stores,
            "l1_eviction_controllers": evictions,
            "prefetch_controller": prefetch,
            "l2_eviction_controller": l2_eviction,
            "l2_adapters": adapters,
            "num_l2_adapters": len(adapters),
            "l1_usage": self.get_l1_usage(),
            "l1_capacity_bytes_by_backend": dict(capacities),
        }
        if not self.is_multi_l1:
            result.update(
                l1_manager=l1s[tags[0]],
                store_controller=stores[tags[0]],
                l1_eviction_controller=evictions[tags[0]],
            )
        return result

    @lmcache_deprecate("this method will be dropped in a future refactor")
    def finish_read_by_owner(self, completion: L1WriteCompletion) -> None:
        """Release one read lock per key on its captured owner after device use.

        Args:
            completion: Groups produced by prepare_read_completion.

        Raises:
            ValueError: An owner is not registered.
        """
        if self._planner is not None:
            self._validate_native_owners([owner for owner, _ in completion])
        elif any(owner not in self._l1_managers_by_id for owner, _ in completion):
            raise ValueError("Read completion requires a registered L1 owner")
        if not self.is_multi_l1:
            # Keep single-L1 traces portable across process-local owner IDs.
            self.finish_read_prefetched([key for _, keys in completion for key in keys])
            return
        for owner, keys in completion:
            self.finish_read_prefetched(keys, l1_owners=dict.fromkeys(keys, owner))

    def _plan_write_targets(
        self, keys: list[ObjectKey], targets: dict[int, list[ObjectKey]]
    ) -> list[tuple[int, list[ObjectKey]]]:
        if self._planner is None:
            _validate_write_targets(keys, targets, self._l1_managers_by_id)
            return [
                (owner, list(dict.fromkeys(group))) for owner, group in targets.items()
            ]
        slots = {key: pos for pos, key in enumerate(keys)}
        try:
            positions = self._planner.plan_writes(
                [slots[key] for key in keys],
                [
                    (owner, [slots.get(key) for key in group])
                    for owner, group in targets.items()
                ],
            )
        except OverflowError as exc:
            raise ValueError(
                "The write policy selected an unregistered L1 manager"
            ) from exc
        return [
            (owner, [targets[owner][pos] for pos in group])
            for owner, group in positions
        ]

    def _validate_native_owners(self, owners: list[int | None]) -> None:
        planner = self._planner
        if planner is not None:
            try:
                planner.validate_owners(owners)
            except OverflowError as exc:
                raise ValueError("Operation requires a registered L1 owner") from exc

    def _group_by_owner(
        self, keys: list[ObjectKey], owners: Mapping[ObjectKey, int]
    ) -> dict[int, list[ObjectKey]]:
        """Group ``keys`` by the L1 manager id ``owners`` assigns them.

        Raises:
            ValueError: A key has no owner, or its owner is not registered.
        """
        if self._planner is not None:
            try:
                groups_by_position = self._planner.group_owners(
                    [owners.get(key) for key in keys]
                )
            except OverflowError as exc:
                raise ValueError("Operation requires a registered L1 owner") from exc
            return {
                owner: [keys[pos] for pos in positions]
                for owner, positions in groups_by_position
            }
        groups: dict[int, list[ObjectKey]] = defaultdict(list)
        for key in keys:
            owner = owners.get(key)
            if owner is None or owner not in self._l1_managers_by_id:
                raise ValueError(
                    f"Key {key} has no registered L1 owner (owner={owner!r})"
                )
            groups[owner].append(key)
        return groups

    def _read_groups(
        self, keys: list[ObjectKey], owners: dict[ObjectKey, int] | None
    ) -> dict[int, list[ObjectKey]]:
        """Resolve which L1 manager holds each key.

        With ``owners`` the groups are exactly the owners' choice. Without
        them a single L1 gets every key; with several L1s each key goes to
        the first L1, in placement order, that holds it read-locked. Keys
        no L1 holds are absent from the result.
        """
        if owners is not None:
            return self._group_by_owner(keys, owners)
        if len(self._l1_managers) == 1:
            return {self._l1_managers[0].l1_manager_id: list(keys)}
        return {owner: held for owner, held, _, _ in self._probe_unowned(keys) if held}

    def _probe_unowned(
        self, keys: list[ObjectKey]
    ) -> Iterator[
        tuple[int, list[ObjectKey], list[ObjectKey], dict[ObjectKey, L1OperationResult]]
    ]:
        """Probe in placement order, carrying only unresolved positions forward."""
        self._warn_fanout()
        pending = list(keys)
        for manager in self._l1_managers:
            if not pending:
                break
            probe = manager.unsafe_read(pending)
            if self._planner is None:
                held: list[ObjectKey] = []
                remaining: list[ObjectKey] = []
                for key in pending:
                    (held if probe[key][0] == L1Error.SUCCESS else remaining).append(
                        key
                    )
            else:
                successes, misses = self._planner.partition_probe(
                    [probe[key][0] == L1Error.SUCCESS for key in pending]
                )
                held = [pending[i] for i in successes]
                remaining = [pending[i] for i in misses]
            yield manager.l1_manager_id, held, remaining, probe
            pending = remaining

    def _finish_read_objects(
        self, keys: list[ObjectKey], count: int, owners: dict[ObjectKey, int] | None
    ) -> dict[ObjectKey, L1Error]:
        if len(self._l1_managers) == 1:
            manager = self._l1_managers[0]
            if isinstance(manager, RustDramL1Manager):
                ordered = manager.single_owner_keys(keys, owners)
                if ordered is not None:
                    return manager.finish_read(ordered, read_locks=count)
        return super()._finish_read_objects(keys, count, owners)

    def _read_ordered_views(
        self, keys: list[ObjectKey], owners: dict[ObjectKey, int] | None
    ) -> tuple[list[ObjectKey], list[MemoryObj]] | None:
        """Read all hits from a single L1 without building a per-key result map."""
        if len(self._l1_managers) != 1:
            return None
        manager = self._l1_managers[0]
        if not isinstance(manager, L1OrderedReadViews):
            return None
        if (
            isinstance(manager, RustDramL1Manager)
            and (ordered := manager.single_owner_keys(keys, owners)) is not None
        ):
            views = manager.read_locked_views(ordered)
            return None if views is None else (ordered, views)
        unique_keys = list(dict.fromkeys(keys))
        if owners is not None:
            if self._planner is not None:
                self._validate_native_owners([owners.get(key) for key in unique_keys])
            elif any(owners.get(key) != manager.l1_manager_id for key in unique_keys):
                return None  # The general path reports invalid or missing owners.
        views = manager.read_locked_views(unique_keys)
        return None if views is None else (unique_keys, views)

    def _read_objects(
        self, keys: list[ObjectKey], owners: dict[ObjectKey, int] | None
    ) -> dict[ObjectKey, L1OperationResult]:
        """Read already read-locked objects, by owner or by probing the L1s.

        Without owners on several L1s, a key is served by the first L1 in
        placement order that holds it read-locked. A key no L1 serves is
        ``KEY_NOT_READABLE`` if some L1 holds it unlocked, else
        ``KEY_NOT_EXIST``.
        """
        results: dict[ObjectKey, L1OperationResult] = {
            key: (L1Error.KEY_NOT_EXIST, None) for key in keys
        }
        if owners is not None or len(self._l1_managers) == 1:
            for owner, group in self._read_groups(keys, owners).items():
                results.update(self._l1_managers_by_id[owner].unsafe_read(group))
            return results
        for _, held, pending, probe in self._probe_unowned(keys):
            for key in held:
                results[key] = probe[key]
            for key in pending:
                if probe[key][0] == L1Error.KEY_NOT_READABLE:
                    results[key] = (L1Error.KEY_NOT_READABLE, None)
        return results

    def _l2_owner_id(self, config: L2AdapterConfigBase) -> int:
        return resolve_l1_affinity(
            config,
            self._l1_managers_by_id,
            select_index=self._planner.affinity if self._planner is not None else None,
        )

    def _build_l2_adapter(
        self,
        config: L2AdapterConfigBase,
    ) -> tuple[int, L2AdapterInterface, L2AdapterDescriptor]:
        """Create a L2 adapter instance based on the config.

        Args:
            config: The adapter configuration.

        Returns:
            A ``(adapter_id, adapter, descriptor)`` tuple. ``adapter_id`` is
            the freshly allocated stable id, ``adapter`` is the new adapter
            instance, and ``descriptor`` is its descriptor carrying that id.

        Raises:
            ValueError: If no L1 has the memory tags the adapter wants.
        """
        manager = self._l1_managers_by_id[self._l2_owner_id(config)]
        adapter_id = self._next_adapter_id
        self._next_adapter_id += 1
        adapter: L2AdapterInterface = create_l2_adapter(
            config, manager.get_l1_memory_desc()
        )
        if config.serde_config is not None:
            adapter = SerdeL2AdapterWrapper(
                inner=adapter,
                serde=create_serde_processor(config.serde_config),
                l1_manager=manager,
            )
        descriptor = L2AdapterDescriptor(index=adapter_id, config=config)
        # Stamp the registered type name so the adapter's cache events on
        # the observability bus carry their backend identity.
        adapter.set_backend_identity(descriptor.type_name, shared=config.shared)
        logger.info(
            "L2 adapter %d (%s) uses L1 %s",
            adapter_id,
            descriptor.type_name,
            manager.config.tag,
        )
        return adapter_id, adapter, descriptor
