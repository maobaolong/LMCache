# SPDX-License-Identifier: Apache-2.0
"""Bridge the DRAM state machine to the Rust resident table."""

# Standard
from typing import TYPE_CHECKING, cast

# First Party
from lmcache.v1.distributed.api import ObjectKey

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.l1_manager.base import L1ObjectState


class NativeResidentIndex:
    """Keep resident objects in Rust while exposing Python state references.

    Callers hold the owning manager's lock. Snapshot methods preserve insertion
    order for bulk deletion and its notifications.
    """

    def __init__(self) -> None:
        """Open an empty table, requiring a wheel with the Rust core index."""
        try:
            # First Party
            from lmcache.v1.distributed._rust_core import ResidentIndex
        except ImportError as exc:
            raise RuntimeError(
                "The Rust DRAM resident index requires an LMCache build with "
                "LMCACHE_BUILD_RUST_CORE=1"
            ) from exc
        self._native = ResidentIndex()

    def __len__(self) -> int:
        return len(self._native)

    def __contains__(self, key: ObjectKey) -> bool:
        return self.get(key) is not None

    def __setitem__(self, key: ObjectKey, state: "L1ObjectState") -> None:
        self._native.put(key, state)

    def __delitem__(self, key: ObjectKey) -> None:
        self._native.pop(key)

    def get(self, key: ObjectKey, default: None = None) -> "L1ObjectState | None":
        """Look up a committed key, returning None for a miss."""
        return cast("L1ObjectState | None", self._native.get(key))

    def get_many(self, keys: list[ObjectKey]) -> "list[L1ObjectState | None]":
        """Return the resident state or None at every input position."""
        return cast("list[L1ObjectState | None]", self._native.get_many(keys))

    def pop(self, key: ObjectKey) -> "L1ObjectState":
        """Remove a committed key and return its state, raising on a miss."""
        return cast("L1ObjectState", self._native.pop(key))

    def items(self) -> "list[tuple[ObjectKey, L1ObjectState]]":
        """Snapshot committed keys and states in insertion order."""
        return cast("list[tuple[ObjectKey, L1ObjectState]]", self._native.items())

    def values(self) -> "list[L1ObjectState]":
        """Snapshot states for manager reporting and teardown."""
        return cast("list[L1ObjectState]", self._native.values())

    def clear(self) -> None:
        """Remove all table entries after the manager frees their buffers."""
        self._native.clear()
