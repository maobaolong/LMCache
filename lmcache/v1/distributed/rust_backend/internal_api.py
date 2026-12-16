# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust internal api."""

# Standard
from abc import abstractmethod
from typing import TYPE_CHECKING, Protocol, runtime_checkable

# First Party
from lmcache.v1.distributed.api import (
    ObjectKey,
)
from lmcache.v1.memory_management import MemoryObj

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.rust_backend.config import L1EvictionImplementation


L1PolicyEvent = tuple[str, list[tuple[ObjectKey, int]]]


@runtime_checkable
class L1PolicyBoundary(Protocol):
    """Optional pull-based policy interface for L1 eviction."""

    @property
    def eviction_implementation(self) -> "L1EvictionImplementation":
        """Identify the configured eviction implementation."""
        ...

    def poll_policy_events(self) -> list[L1PolicyEvent]:
        """Drain ordered reserved, created, touched and removed batches.

        Each key carries a version to use in a discard command. A snapshot
        marker after overflow resets policy state before the replay batches.
        A single consumer owns the event stream for each L1.
        """
        ...

    def apply_eviction(self, commands: list[tuple[ObjectKey, int]]) -> None:
        """Discard current, unlocked versions from a Python policy's batch."""
        ...

    def evict_lru(self, ratio: float) -> None:
        """Run the built-in native LRU policy for the given key fraction."""
        ...


@runtime_checkable
class L1OrderedReadViews(Protocol):
    """Optional ordered retrieval for callers that only need all-hit results."""

    def read_locked_views(self, keys: list[ObjectKey]) -> list[MemoryObj] | None:
        """Return a view per key, or None if any key has no live read lock."""
        ...


@runtime_checkable
class L1PrefetchProbe(Protocol):
    """Optional batch operation for callers that only need prefetch hits."""

    @abstractmethod
    def reserve_prefetch_hits(
        self, keys: list[ObjectKey], read_locks: int
    ) -> list[int]:
        """Acquire and track read locks, returning hit positions in input order."""
        ...
