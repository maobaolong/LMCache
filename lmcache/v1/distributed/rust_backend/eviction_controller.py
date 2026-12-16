# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust eviction controller."""

# Future
from __future__ import annotations

# Standard
import time

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.config import EvictionConfig
from lmcache.v1.distributed.eviction import L1EvictionPolicy
from lmcache.v1.distributed.eviction_policy import CreateEvictionPolicy
from lmcache.v1.distributed.internal_api import (
    EvictionAction,
    EvictionDestination,
    L1ManagerInterface,
)
from lmcache.v1.distributed.rust_backend.internal_api import L1PolicyBoundary
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    EvictionController,
)
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L1EvictionController as _BaseL1EvictionController,
)
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    logger,
)
from lmcache.v1.mp_observability.event_bus import get_event_bus


class L1EvictionController(_BaseL1EvictionController):
    def __init__(
        self,
        l1_manager: L1ManagerInterface,
        eviction_config: EvictionConfig,
    ):
        EvictionController.__init__(self)
        self._eviction_config = eviction_config
        self._eviction_policy = CreateEvictionPolicy(eviction_config)
        self._l1_manager = l1_manager
        self._policy_boundary = (
            l1_manager
            if isinstance(l1_manager, L1PolicyBoundary)
            and l1_manager.eviction_implementation != "python"
            else None
        )
        self._policy_versions: dict[ObjectKey, int] = {}
        if self._policy_boundary is None:
            self._l1_manager.register_listener(L1EvictionPolicy(self._eviction_policy))
        self._event_bus = get_event_bus()
        self._last_extra_log = time.monotonic()

    def report_status(self) -> dict:
        return {
            "is_healthy": self._thread.is_alive(),
            "thread_alive": self._thread.is_alive(),
            "eviction_policy": self._eviction_config.eviction_policy,
            "eviction_implementation": (
                self._policy_boundary.eviction_implementation
                if self._policy_boundary is not None
                else "python"
            ),
            "trigger_watermark": self._eviction_config.trigger_watermark,
            "eviction_ratio": self._eviction_config.eviction_ratio,
        }

    def eviction_loop(self):
        watermark = self._eviction_config.trigger_watermark
        eviction_ratio = self._eviction_config.eviction_ratio

        while not self._stop_flag.wait(1):
            used_bytes, total_bytes = self._l1_manager.get_memory_usage()
            if self._eviction_config.extra_logging_enabled:
                self._maybe_log_memory_usage(used_bytes, total_bytes)
            if (
                self._policy_boundary is not None
                and self._policy_boundary.eviction_implementation == "queued"
            ):
                self._drain_policy_events(self._policy_boundary)
            usage = 0 if total_bytes == 0 else used_bytes / total_bytes
            if usage < watermark:
                logger.debug(
                    "L1 memory usage %.2f below watermark %.2f; skipping eviction.",
                    usage,
                    watermark,
                )
                self._publish_skipped(usage, watermark)
                continue

            logger.info(
                "L1 memory usage %.2f above watermark %.2f; triggering eviction.",
                usage,
                watermark,
            )
            if (
                self._policy_boundary is not None
                and self._policy_boundary.eviction_implementation == "rust"
            ):
                self._policy_boundary.evict_lru(eviction_ratio)
            else:
                actions = self._eviction_policy.get_eviction_actions(
                    eviction_ratio,
                    key_eligible_filter=self._l1_manager.is_key_evictable,
                )
                for action in actions:
                    self.execute_eviction_action(action)
            self._publish_triggered(usage, watermark)

    def execute_eviction_action(self, action: EvictionAction) -> None:
        if action.destination != EvictionDestination.DISCARD:
            logger.error("Unsupported eviction destination: %s", action.destination)
            logger.error("Treating it as DISCARD.")
        if self._policy_boundary is None:
            self._l1_manager.delete(action.keys)
        else:
            self._policy_boundary.apply_eviction(
                [
                    (key, self._policy_versions[key])
                    for key in action.keys
                    if key in self._policy_versions
                ]
            )

    def _drain_policy_events(self, boundary: L1PolicyBoundary) -> None:
        for kind, entries in boundary.poll_policy_events():
            keys = [key for key, _ in entries]
            if kind == "snapshot":
                self._eviction_policy = CreateEvictionPolicy(self._eviction_config)
                self._policy_versions.clear()
            elif kind == "reserved":
                self._eviction_policy.on_keys_reserved(keys)
            elif kind == "created":
                self._eviction_policy.on_keys_created(keys)
            elif kind == "touched":
                self._eviction_policy.on_keys_touched(keys)
            elif kind == "removed":
                self._eviction_policy.on_keys_removed(keys)
                for key in keys:
                    self._policy_versions.pop(key, None)
                continue
            self._policy_versions.update(entries)
