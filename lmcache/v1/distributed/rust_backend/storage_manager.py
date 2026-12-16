# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust storage manager."""

# Standard
from contextlib import ExitStack
import threading

# First Party
from lmcache.lmcache_native import PeriodicEventNotifier
from lmcache.v1.distributed.internal_api import (
    L1ManagerInterface,
    L2AdapterListener,
)
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.quota_manager import QuotaManager
from lmcache.v1.distributed.rust_backend.config import StorageManagerConfig
from lmcache.v1.distributed.rust_backend.eviction_controller import L1EvictionController
from lmcache.v1.distributed.rust_backend.factory import create_l1_managers
from lmcache.v1.distributed.rust_backend.prefetch_controller import PrefetchController
from lmcache.v1.distributed.rust_backend.store_controller import StoreController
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
    resolve_l1_affinity,
)
from lmcache.v1.distributed.storage_controllers.write_policy import (
    create_write_policy,
)
from lmcache.v1.distributed.storage_manager import StorageManager as _BaseStorageManager
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.platform import HAS_EVENTFD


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
            self._l1_by_tag = {m.config.tag: m for m in self._l1_managers}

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
                    if resolve_l1_affinity(d.config, self._l1_by_tag)
                    == manager.config.tag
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
