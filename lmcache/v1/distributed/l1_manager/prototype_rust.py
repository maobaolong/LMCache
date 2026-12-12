# SPDX-License-Identifier: Apache-2.0
"""Benchmark L1 binding to ApostaC's original, separately installed Rust index."""

# Standard
from array import array
from collections.abc import Callable
from importlib import import_module
from threading import RLock
from typing import Protocol, cast
import json

# First Party
from lmcache.v1.distributed.api import (
    L1BackendType,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import (
    L1ManagerInterface,
    L1ManagerListener,
    L1MemoryDesc,
    L1ObjectMeta,
    L1OperationResult,
)
from lmcache.v1.distributed.l1_manager.base import (
    next_l1_manager_id,
    validate_read_locks,
)
from lmcache.v1.distributed.memory_manager import L1MemoryManager
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus


class _Index(Protocol):
    """Typed boundary for the prototype's extension API."""

    def intern_prefix(self, prefix: bytes) -> int: ...
    def reserve_write(self, p: int, r: int, h: bytes, handles: bytes) -> bytes: ...
    def finish_write(self, p: int, r: int, h: bytes) -> bytes: ...
    def reserve_read(
        self, p: int, r: int, h: bytes, count: int
    ) -> tuple[bytes, bytes]: ...
    def unsafe_read(self, p: int, r: int, h: bytes) -> tuple[bytes, bytes]: ...
    def finish_read(self, p: int, r: int, h: bytes, count: int) -> bytes: ...
    def touch(self, p: int, r: int, h: bytes) -> None: ...
    def evict(self, count: int) -> bytes: ...
    def resident_count(self) -> int: ...
    def staged_count(self) -> int: ...


# Ordered by the prototype's wire status values.
_STATUS = (
    L1Error.SUCCESS,
    L1Error.KEY_NOT_EXIST,
    L1Error.KEY_NOT_READABLE,
    L1Error.KEY_NOT_WRITABLE,
    L1Error.KEY_IN_WRONG_STATE,
)
_ReadBatch = Callable[[int, int, bytes], tuple[bytes, bytes]]


class PrototypeRustL1Manager(L1ManagerInterface):
    """Bind a real DRAM pool to the original index for the L1 benchmark.

    The Rust index owns eligibility, reader counts, and LRU order. Python owns
    the buffer handle registry and the bookkeeping needed for write completion
    notifications. A manager lock protects the index and registry together.
    The prototype supports permanent objects, the default writer, explicit
    read release, and count-based eviction. Use this manager in-process.
    """

    def __init__(
        self, memory_config: L1MemoryManagerConfig, *, hash_len: int = 32
    ) -> None:
        """Open the configured DRAM pool and an empty fixed-width Rust index.

        Args:
            memory_config: LMCache's pinned host buffer configuration.
            hash_len: Width in bytes of each chunk hash in this manager.

        Raises:
            ImportError: The standalone prototype wheel is unavailable.
            ValueError: The hash width or memory configuration is invalid.
        """
        make_index = cast(
            Callable[[int], _Index],
            import_module("lmcache_l1_index_rs").L1Index,
        )
        self._index: _Index | None = make_index(hash_len)
        self._make_index = make_index
        self._hash_len = hash_len
        # The prototype grants remain live until their explicit completion.
        self._config = L1ManagerConfig(
            memory_config, read_ttl_seconds=0, write_ttl_seconds=0
        )
        self._l1_manager_id = next_l1_manager_id()
        self._pool = L1MemoryManager(memory_config)
        self._lock = RLock()
        self._listeners: list[L1ManagerListener] = []
        self._event_bus = get_event_bus()
        self._buffers: dict[int, tuple[ObjectKey, MemoryObj]] = {}
        self._staged: dict[ObjectKey, int] = {}
        self._quarantined: list[MemoryObj] = []

    @property
    def config(self) -> L1ManagerConfig:
        """Return the DRAM configuration with explicit lock completion."""
        return self._config

    @property
    def l1_manager_id(self) -> int:
        """Return the owner stamped on allocated objects."""
        return self._l1_manager_id

    @property
    def backend_type(self) -> L1BackendType:
        """Return the pinned DRAM backend type."""
        return L1BackendType.DRAM

    def get_memory_tags(self) -> MemoryTags:
        """Return local DRAM tags."""
        return MemoryTags(segment=MemorySegment.DRAM, residency=MemoryResidency.LOCAL)

    def register_listener(self, listener: L1ManagerListener) -> None:
        """Subscribe to supported L1 lifecycle notifications."""
        with self._lock:
            self._listeners.append(listener)

    def _native(self) -> _Index:
        if self._index is None:
            raise RuntimeError("Prototype Rust L1 manager is closed")
        return self._index

    def _batches(
        self, keys: list[ObjectKey]
    ) -> list[tuple[int, int, bytes, list[ObjectKey]]]:
        """Encode homogeneous native batches while preserving order within each."""
        groups: dict[
            tuple[str, int, str, tuple[tuple[str, str], ...], int], list[ObjectKey]
        ] = {}
        for key in dict.fromkeys(keys):
            identity = key.identity
            if len(identity.chunk_hash) != self._hash_len:
                raise ValueError(f"Expected {self._hash_len}-byte chunk hashes")
            if not -(1 << 63) <= identity.kv_rank < (1 << 63):
                raise ValueError("Prototype requires a signed 64-bit KV rank")
            context = (
                identity.model_name,
                identity.object_group_id,
                identity.cache_salt,
                tuple(sorted(identity.tags.items())),
                identity.kv_rank,
            )
            groups.setdefault(context, []).append(key)
        index = self._native()
        return [
            (
                index.intern_prefix(
                    json.dumps(context[:-1], separators=(",", ":")).encode()
                ),
                context[-1],
                b"".join(key.identity.chunk_hash for key in group),
                group,
            )
            for context, group in groups.items()
        ]

    def _notify(
        self, method: str, event: EventType, keys: list[ObjectKey], **meta: object
    ) -> None:
        if not keys:
            return
        for listener in self._listeners:
            getattr(listener, method)(keys)
        self._event_bus.publish(
            Event(
                event_type=event,
                metadata={"l1_tag": self.config.tag, "keys": keys, **meta},
            )
        )

    def _read(
        self, keys: list[ObjectKey], op: _ReadBatch
    ) -> dict[ObjectKey, L1OperationResult]:
        result: dict[ObjectKey, L1OperationResult] = {}
        for prefix, rank, hashes, group in self._batches(keys):
            codes, handles = op(prefix, rank, hashes)
            for key, status, handle in zip(
                group, codes, memoryview(handles).cast("Q"), strict=True
            ):
                result[key] = (
                    _STATUS[status],
                    self._buffers[handle][1] if handle else None,
                )
        return result

    def reserve_read(
        self, keys: list[ObjectKey], read_locks: int = 1
    ) -> dict[ObjectKey, L1OperationResult]:
        """Acquire native read locks and return the corresponding LMCache buffers."""
        with self._lock:
            index = self._native()
            count = validate_read_locks(read_locks)
            result = self._read(
                keys, lambda p, r, h: index.reserve_read(p, r, h, count)
            )
            self._notify(
                "on_l1_keys_reserved_read",
                EventType.L1_READ_RESERVED,
                [key for key, (_, obj) in result.items() if obj is not None],
            )
            return result

    def unsafe_read(self, keys: list[ObjectKey]) -> dict[ObjectKey, L1OperationResult]:
        """Resolve the handles of read-locked keys to their live buffers."""
        with self._lock:
            return self._read(keys, self._native().unsafe_read)

    def finish_read(
        self, keys: list[ObjectKey], read_locks: int = 1
    ) -> dict[ObjectKey, L1Error]:
        """Release the requested native read counts."""
        with self._lock:
            index = self._native()
            count = validate_read_locks(read_locks)
            result = {
                key: _STATUS[status]
                for p, rank, hashes, group in self._batches(keys)
                for key, status in zip(
                    group, index.finish_read(p, rank, hashes, count), strict=True
                )
            }
            self._notify(
                "on_l1_keys_read_finished",
                EventType.L1_READ_FINISHED,
                [key for key, error in result.items() if error is L1Error.SUCCESS],
            )
            return result

    def reserve_write(
        self,
        keys: list[ObjectKey],
        is_temporary: list[bool],
        layout_desc: MemoryLayoutDesc,
        tag: str = "",
        *,
        allow_resident: bool = False,
    ) -> dict[ObjectKey, L1OperationResult]:
        """Allocate real DRAM buffers and stage them through the native index.

        Rejected reservations return their buffers immediately. The prototype
        supports the default writer and permanent entries.
        """
        if len(keys) != len(is_temporary):
            raise ValueError("One temporary flag is required per key")
        if tag or allow_resident or any(is_temporary):
            raise NotImplementedError(
                "Prototype supports one default writer and permanent keys"
            )
        with self._lock:
            index = self._native()
            batches = self._batches(keys)
            if not batches:
                return {}
            self._reap_quarantine()
            error, buffers = self._pool.allocate(
                layout_desc, sum(len(g) for _, _, _, g in batches)
            )
            if error is not L1Error.SUCCESS:
                return dict.fromkeys(keys, (error, None))
            result: dict[ObjectKey, L1OperationResult] = {}
            rejected: list[MemoryObj] = []
            offset = 0
            for prefix, rank, hashes, group in batches:
                objects = buffers[offset : offset + len(group)]
                handles = array("Q", (id(obj) for obj in objects))
                status = index.reserve_write(prefix, rank, hashes, handles.tobytes())
                for key, code, handle, obj in zip(
                    group, status, handles, objects, strict=True
                ):
                    if code == 0:
                        obj.set_l1_manager(self.l1_manager_id)
                        self._buffers[handle] = (key, obj)
                        self._staged[key] = handle
                        result[key] = (L1Error.SUCCESS, obj)
                    else:
                        rejected.append(obj)
                        result[key] = (_STATUS[code], None)
                offset += len(group)
            if rejected:
                self._pool.free(rejected)
            self._notify(
                "on_l1_keys_reserved_write",
                EventType.L1_WRITE_RESERVED,
                [key for key, (_, obj) in result.items() if obj is not None],
                tag=tag,
            )
            return result

    def finish_write(
        self, keys: list[ObjectKey], tag: str = ""
    ) -> dict[ObjectKey, L1Error]:
        """Commit the default writer's reservations through the native index."""
        if tag:
            raise NotImplementedError("Prototype supports only the default writer")
        with self._lock:
            index = self._native()
            result = {
                key: _STATUS[status]
                for p, rank, hashes, group in self._batches(keys)
                for key, status in zip(
                    group, index.finish_write(p, rank, hashes), strict=True
                )
            }
            admitted = [
                key for key, error in result.items() if error is L1Error.SUCCESS
            ]
            sizes = [
                L1ObjectMeta(
                    self._buffers[self._staged.pop(key)][1].get_size(),
                    self.backend_type,
                )
                for key in admitted
            ]
            self._notify(
                "on_l1_keys_write_finished",
                EventType.L1_WRITE_FINISHED,
                admitted,
                meta=sizes,
            )
            return result

    def finish_write_and_reserve_read(
        self, keys: list[ObjectKey], read_locks: int = 1, tag: str = ""
    ) -> dict[ObjectKey, L1OperationResult]:
        """Reject the production-only fused publish-and-lock operation."""
        raise NotImplementedError(
            "Prototype benchmark uses separate write and read operations"
        )

    def finish_write_and_delete(
        self, keys: list[ObjectKey], tag: str = ""
    ) -> dict[ObjectKey, L1Error]:
        """Reject individual write abortion, which the prototype cannot express."""
        raise NotImplementedError("Prototype has no write-abort operation")

    def delete(
        self, keys: list[ObjectKey], force: bool = False
    ) -> dict[ObjectKey, L1Error]:
        """Reject targeted deletion, which the prototype cannot express."""
        if not keys:
            return {}
        raise NotImplementedError("Prototype supports only count-based LRU eviction")

    def touch_keys(self, keys: list[ObjectKey]) -> None:
        """Refresh LRU order in the native index."""
        with self._lock:
            index = self._native()
            for prefix, rank, hashes, _ in self._batches(keys):
                index.touch(prefix, rank, hashes)
            self._notify("on_l1_keys_accessed", EventType.L1_KEYS_ACCESSED, keys)

    def _reap_quarantine(self) -> None:
        """Free evicted buffers whose external pins have since drained."""
        releasable = [obj for obj in self._quarantined if not obj.is_pinned]
        if releasable:
            self._pool.free(releasable)
            self._quarantined = [obj for obj in self._quarantined if obj.is_pinned]

    def evict(self, max_count: int) -> list[ObjectKey]:
        """Discard up to max_count native LRU victims and return their keys."""
        with self._lock:
            handles = self._native().evict(max_count)
            keys: list[ObjectKey] = []
            free: list[MemoryObj] = []
            sizes: list[L1ObjectMeta] = []
            for handle in memoryview(handles).cast("Q"):
                key, obj = self._buffers.pop(handle)
                keys.append(key)
                sizes.append(L1ObjectMeta(obj.get_size(), self.backend_type))
                if obj.is_pinned:
                    self._quarantined.append(obj)
                else:
                    free.append(obj)
            if free:
                self._pool.free(free)
            self._notify(
                "on_l1_keys_deleted_by_manager",
                EventType.L1_KEYS_EVICTED,
                keys,
                meta=sizes,
            )
            return keys

    def clear(self, force: bool = False) -> None:
        """Evict unlocked objects or reset the entire index after callers drain."""
        with self._lock:
            index = self._native()
            if not force:
                self.evict(index.resident_count())
                return
            objects = [obj for _, obj in self._buffers.values()] + self._quarantined
            if any(obj.is_pinned for obj in objects):
                raise RuntimeError(
                    "Drain all buffer pins before resetting the prototype manager"
                )
            self._index = self._make_index(self._hash_len)
            self._pool.free(objects)
            self._buffers.clear()
            self._staged.clear()
            self._quarantined.clear()

    def is_key_evictable(self, key: ObjectKey) -> bool:
        """Return whether a resident key currently has no native read lock."""
        with self._lock:
            result = self._read([key], self._native().unsafe_read)
            return result[key][0] is L1Error.KEY_NOT_READABLE

    def get_memory_usage(self) -> tuple[int, int]:
        """Return used bytes and available pool capacity."""
        with self._lock:
            return self._pool.get_memory_usage()

    def get_staging_memory_usage(self) -> int:
        """Return the logical bytes of outstanding native write reservations."""
        with self._lock:
            return sum(
                self._buffers[handle][1].get_size() for handle in self._staged.values()
            )

    def get_capacity_bytes(self) -> int:
        """Return the size configured for this DRAM pool."""
        return self.config.memory_config.size_in_bytes

    def get_l1_memory_desc(self) -> L1MemoryDesc | None:
        """Return the production DRAM arena descriptor while open."""
        with self._lock:
            return self._pool.get_l1_memory_desc() if self._index is not None else None

    def report_status(self) -> dict[str, object]:
        """Report native occupancy and the LMCache allocator's memory usage."""
        with self._lock:
            index = self._native()
            staged = index.staged_count()
            used, total = self.get_memory_usage()
            return {
                "backend": self.backend_type.value,
                "total_object_count": index.resident_count() + staged,
                "staging_object_count": staged,
                "write_locked_count": staged,
                "staging_bytes": self.get_staging_memory_usage(),
                "memory_used_bytes": used,
                "memory_total_bytes": total,
                "memory_configured_bytes": self.get_capacity_bytes(),
                "is_healthy": self.memcheck(),
            }

    def memcheck(self) -> bool:
        """Check allocator integrity and agreement with native object counts."""
        with self._lock:
            index = self._native()
            return (
                index.staged_count() == len(self._staged)
                and index.resident_count() + len(self._staged) == len(self._buffers)
                and bool(self._pool.memcheck())
            )

    def close(self) -> None:
        """Release the index and arena after readers and writers have drained."""
        with self._lock:
            if self._index is not None:
                self.clear(force=True)
                self._index = None
                self._pool.close()
