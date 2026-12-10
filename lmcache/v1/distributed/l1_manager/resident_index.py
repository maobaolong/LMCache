# SPDX-License-Identifier: Apache-2.0
"""Rust-backed resident mapping with a Python fallback for custom keys."""

# Standard
from typing import Generic, TypeVar, cast

# First Party
from lmcache.v1.distributed.api import ObjectKey

try:
    # First Party
    import lmcache.v1.common._rust_core as _rust_core
except ModuleNotFoundError as exc:
    if exc.name != "lmcache.v1.common._rust_core":
        raise
    _rust_core = None


Value = TypeVar("Value")


def _native_key(key: ObjectKey) -> object | None:
    # ObjectKey subclasses may customize hashing or equality.
    return key.identity.native_handle() if type(key) is ObjectKey else None


class ResidentIndex(Generic[Value]):
    """Keep resident key lookup in Rust when using ordinary cache keys.

    A custom key can compare equal to an existing native key under Python
    semantics. Switch the entire mapping to a dict on first encountering one
    so mixed lookups and mutations retain Python's ordering and equality.
    """

    def __init__(self) -> None:
        self._index = None if _rust_core is None else _rust_core.ResidentIndex()
        self._fallback: dict[ObjectKey, Value] = {}

    @staticmethod
    def supported() -> bool:
        """Whether the standalone Rust extension is installed."""
        return _rust_core is not None

    def _use_python(self) -> dict[ObjectKey, Value]:
        if self._index is not None:
            self._fallback = dict(self._index.items())
            self._index = None
        return self._fallback

    def lookup_many(self, keys: list[ObjectKey]) -> list[Value | None]:
        """Return a value or miss for each key in input order."""
        if self._index is not None:
            entries = self._index.lookup_many([_native_key(key) for key in keys])
            if entries is not None:
                return cast(list[Value | None], entries)
        fallback = self._use_python()
        return [fallback.get(key) for key in keys]

    def get(self, key: ObjectKey, default: None = None) -> Value | None:
        """Return the resident value, or None for a miss."""
        if self._index is not None and (identity := _native_key(key)) is not None:
            return cast(Value | None, self._index.get(identity))
        return self._use_python().get(key, default)

    def __contains__(self, key: ObjectKey) -> bool:
        return self.get(key) is not None

    def __setitem__(self, key: ObjectKey, value: Value) -> None:
        if self._index is not None and (identity := _native_key(key)) is not None:
            self._index.insert(identity, key, value)
        else:
            self._use_python()[key] = value

    def pop(self, key: ObjectKey) -> Value:
        """Remove and return the value, raising KeyError for a miss."""
        if self._index is not None and (identity := _native_key(key)) is not None:
            try:
                return cast(Value, self._index.remove(identity))
            except KeyError:
                raise KeyError(key) from None
        return self._use_python().pop(key)

    def __delitem__(self, key: ObjectKey) -> None:
        self.pop(key)

    def items(self) -> list[tuple[ObjectKey, Value]]:
        """Return a snapshot in insertion order."""
        if self._index is not None:
            return cast(list[tuple[ObjectKey, Value]], self._index.items())
        return list(self._fallback.items())

    def keys(self) -> list[ObjectKey]:
        """Return the resident keys in insertion order."""
        return [key for key, _ in self.items()]

    def values(self) -> list[Value]:
        """Return the resident values in insertion order."""
        return [value for _, value in self.items()]

    def __len__(self) -> int:
        return len(self._fallback) if self._index is None else len(self._index)

    def clear(self) -> None:
        """Remove all resident entries."""
        if self._index is None:
            self._fallback.clear()
        else:
            self._index.clear()
