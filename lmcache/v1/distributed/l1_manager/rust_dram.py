# SPDX-License-Identifier: Apache-2.0
"""Bridge the distributed storage manager to an opt-in Rust DRAM index."""

# Standard
from collections.abc import Iterable
from functools import cached_property, lru_cache
from threading import Lock, RLock
from typing import TYPE_CHECKING, overload
import ctypes
import time

# Third Party
import torch

# First Party
from lmcache.v1.common.frozen_dict import FrozenDict
from lmcache.v1.common.identity import ObjectKeyIdentity
from lmcache.v1.common.memory_management import HostMemoryBatch
from lmcache.v1.distributed.api import (
    L1BackendType,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.config import DRAML1ManagerConfig, L1EvictionImplementation
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import (
    L1ManagerInterface,
    L1ManagerListener,
    L1MemoryDesc,
    L1ObjectMeta,
    L1OperationResult,
    L1OrderedReadViews,
    L1PolicyBoundary,
    L1PolicyEvent,
    L1PrefetchProbe,
)
from lmcache.v1.distributed.l1_manager.base import (
    BaseL1Manager,
    l1_mgr_synchronized,
    next_l1_manager_id,
    validate_read_locks,
)
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    TensorMemoryObj,
    _get_cached_ubyte_array_type,
    pinned_pool_segment_bytes,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.server_common.memory.allocators.mixed_memory_allocator import (
    MixedMemoryAllocator,
)

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed._rust_core import (
        MemoryHandle,
        NativeReadDeadline,
        ObjectKeyBatch,
        ReadLeaseBatch,
        WriteLeaseBatch,
    )

_READ_ERRORS = {error.value: error for error in L1Error}
_READ_SUCCESS = L1Error.SUCCESS.value


@lru_cache(maxsize=128)
def _leased_exporter_type(size: int) -> type[ctypes.Array]:
    """Build a byte exporter with slots for the pool and native allocation."""
    return type(
        "_LeasedBytes",
        (ctypes.Array,),
        {
            "_type_": ctypes.c_ubyte,
            "_length_": size,
            "__slots__": ("pool", "lease"),
        },
    )


def _policy_key(
    identity: ObjectKeyIdentity, extra_attributes: dict[str, object] | None = None
) -> ObjectKey:
    return ObjectKey(
        chunk_hash=identity.chunk_hash,
        model_name=identity.model_name,
        kv_rank=identity.kv_rank,
        object_group_id=identity.object_group_id,
        cache_salt=identity.cache_salt,
        tags=identity.tags,
        extra_attributes=extra_attributes,
    )


class _PinnedPool:
    """Keep the pinned allocation registered while any buffer view exists."""

    def __init__(self, allocator: MixedMemoryAllocator) -> None:
        self.allocator = allocator
        self.ptr = self.allocator.buffer.data_ptr()
        self.view_lock = RLock()

    def __del__(self) -> None:
        self.allocator.close()


class _RustMemoryObj(TensorMemoryObj):
    """A tensor whose storage retains both the pool and the native block."""

    def __init__(self, pool: _PinnedPool, handle: "MemoryHandle", owner: int) -> None:
        layout = handle.layout
        self.handle = handle
        self.is_temporary = False
        self._exporter = _get_cached_ubyte_array_type(handle.extent).from_address(
            pool.ptr + handle.offset
        )
        # torch.frombuffer retains the exporter for the life of its storage.
        # An independent tensor view or byte_array therefore holds the lease too.
        self._exporter.lease = (pool, handle)  # type: ignore[attr-defined]
        super().__init__(
            torch.frombuffer(self._exporter, dtype=torch.uint8),
            MemoryObjMetadata(
                shape=layout.shapes[0],
                dtype=layout.dtypes[0],
                address=handle.offset,
                phy_size=handle.extent,
                ref_count=1,
                fmt=MemoryFormat.KV_2LTD,
                shapes=list(layout.shapes),
                dtypes=list(layout.dtypes),
            ),
            parent_allocator=None,
        )
        if handle.used_size != self.get_size():
            super().set_used_size(handle.used_size)
        self.set_l1_manager(owner)

    def set_used_size(self, n: int) -> None:
        self.handle.set_used_size(n)
        super().set_used_size(n)

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self._exporter)[: self.get_size()]


class _RustLeasedMemoryObj(_RustMemoryObj):
    """Hold a read lease and create compatibility metadata or views on access."""

    __slots__ = ("_pool", "handle", "_l1_manager_id")
    valid = True
    parent_allocator = None
    is_temporary = False

    def __init__(self, pool: _PinnedPool, handle: "MemoryHandle", owner: int) -> None:
        self._pool = pool
        self.handle = handle
        self._l1_manager_id = owner

    def __getattr__(self, name: str) -> object:
        if name not in ("meta", "lock", "group_prefix_sum", "_used_size_override"):
            raise AttributeError(name)
        with self._pool.view_lock:
            if "meta" not in self.__dict__:
                layout = self.handle.layout
                prefix = [0]
                for shape, dtype in zip(layout.shapes, layout.dtypes, strict=True):
                    prefix.append(prefix[-1] + shape.numel() * dtype.itemsize)
                used = self.handle.used_size
                self.group_prefix_sum = prefix
                self._used_size_override = used if used != prefix[-1] else None
                self.lock = Lock()
                self.meta = MemoryObjMetadata(
                    shape=layout.shapes[0],
                    dtype=layout.dtypes[0],
                    address=self.handle.offset,
                    phy_size=self.handle.extent,
                    ref_count=1,
                    fmt=MemoryFormat.KV_2LTD,
                    shapes=list(layout.shapes),
                    dtypes=list(layout.dtypes),
                )
            return self.__dict__[name]

    @cached_property
    def _read_exporter(self) -> ctypes.Array:
        exporter = _leased_exporter_type(self.handle.extent).from_address(self.data_ptr)
        exporter.pool = self._pool  # type: ignore[attr-defined]
        exporter.lease = self.handle  # type: ignore[attr-defined]
        return exporter

    @cached_property
    def raw_data(self) -> torch.Tensor:
        return torch.frombuffer(self._read_exporter, dtype=torch.uint8)

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self._read_exporter)[: self.get_size()]

    @property
    def data_ptr(self) -> int:
        return self._pool.ptr + self.handle.offset

    def get_size(self) -> int:
        return self.handle.used_size

    def get_physical_size(self) -> int:
        return self.handle.extent


class RustTransferBatch(HostMemoryBatch):
    """Hold the pool and generation handles across a packed request's transfer."""

    def __init__(
        self,
        pool: _PinnedPool,
        handles: list["MemoryHandle | None"] | None,
        owner: int,
        *,
        read_leases: "ReadLeaseBatch | None" = None,
        write_leases: "WriteLeaseBatch | None" = None,
    ) -> None:
        self._pool = pool
        self._handles = handles
        self._read_leases = read_leases
        self.write_leases = write_leases
        self._owner = owner
        self._objects: dict[MemoryHandle, _RustLeasedMemoryObj] = {}

    @property
    def handles(self) -> list["MemoryHandle | None"]:
        """Return the original handles for stream-ordered completion."""
        handles = self._handles
        if handles is None:
            with self._pool.view_lock:
                if self._handles is None:
                    leases = (
                        self._read_leases
                        if self._read_leases is not None
                        else self.write_leases
                    )
                    assert leases is not None
                    self._handles = list(leases.handles())
                handles = self._handles
        return handles

    def __len__(self) -> int:
        if self._read_leases is not None:
            return len(self._read_leases)
        if self.write_leases is not None:
            return len(self.write_leases)
        return len(self.handles)

    def write_used_sizes(self) -> list[int | None]:
        if self.write_leases is not None:
            return list(self.write_leases.used_sizes())
        return [
            handle.used_size if handle is not None else None for handle in self.handles
        ]

    @overload
    def __getitem__(self, index: int) -> _RustLeasedMemoryObj | None: ...

    @overload
    def __getitem__(self, index: slice) -> list[_RustLeasedMemoryObj | None]: ...

    def __getitem__(
        self, index: int | slice
    ) -> _RustLeasedMemoryObj | None | list[_RustLeasedMemoryObj | None]:
        if isinstance(index, slice):
            return [self[pos] for pos in range(*index.indices(len(self)))]
        handle = self.handles[index]
        if handle is None:
            return None
        obj = self._objects.get(handle)
        if obj is None:
            obj = _RustLeasedMemoryObj(self._pool, handle, self._owner)
            self._objects[handle] = obj
        return obj

    def host_regions(self) -> list[tuple[int, int, int] | None]:
        """Return transfer regions without constructing tensors or metadata."""
        base = self._pool.ptr
        if self._read_leases is not None:
            return list(self._read_leases.host_regions(base))
        regions: list[tuple[int, int, int] | None] = []
        for handle in self.handles:
            if handle is None:
                regions.append(None)
            else:
                offset = handle.offset
                regions.append((base + offset, offset, handle.used_size))
        return regions

    def packed_host_regions(self) -> tuple[bytes, bytes, bytes] | None:
        if self._read_leases is None:
            return None
        return self._read_leases.host_region_columns(self._pool.ptr)

    def total_read_bytes(self) -> int:
        if self._read_leases is not None:
            return self._read_leases.total_used_size()
        return sum(handle.used_size for handle in self.handles if handle is not None)

    def with_positions(
        self, count: int, positions: Iterable[int]
    ) -> "RustTransferBatch":
        """Map reserved handles to their positions in an object group's chunks."""
        positions = tuple(positions)
        if count == len(self) and positions == tuple(range(count)):
            return self
        handles: list[MemoryHandle | None] = [None] * count
        for position, handle in zip(positions, self.handles, strict=True):
            handles[position] = handle
        # Both views must yield the same compatibility object for a given handle.
        batch = RustTransferBatch(self._pool, handles, self._owner)
        batch._objects = self._objects
        return batch

    def materialized_objects(self) -> Iterable[_RustLeasedMemoryObj]:
        """Return compatibility objects used by a fallback transfer."""
        return self._objects.values()


class RustDramL1Manager(
    L1ManagerInterface, L1PrefetchProbe, L1OrderedReadViews, L1PolicyBoundary
):
    """Use the Rust state machine with the existing Python L1 interface.

    Only staging buffers need a Python table for write completion and pin
    tracking. Resident keys, locks, and allocation leases live in Rust.
    """

    def __init__(self, config: DRAML1ManagerConfig) -> None:
        config.validate_implementation()
        # The extension is optional on the default Python path.
        try:
            # First Party
            from lmcache.v1.distributed._rust_core import ObjectKeyBatch, RustDramL1
        except ImportError as exc:
            raise RuntimeError(
                "Rust DRAM requires an LMCache build with LMCACHE_BUILD_RUST_CORE=1"
            ) from exc

        memory = config.memory_config
        size, alignment = memory.size_in_bytes, memory.align_bytes
        self._config = config
        self._l1_manager_id = next_l1_manager_id()
        self._batch_type = ObjectKeyBatch
        self._core = RustDramL1(
            size,
            alignment,
            config.write_ttl_seconds * 1000,
            config.read_ttl_seconds * 1000,
            external=True,
            segment=pinned_pool_segment_bytes(size),
            eviction=config.eviction_implementation,
        )
        self._pool: _PinnedPool | None = _PinnedPool(
            MixedMemoryAllocator(size, align_bytes=alignment)
        )
        self._lock = RLock()
        self._listeners: list[L1ManagerListener] = []
        self._event_bus = get_event_bus()
        self._staging: dict[ObjectKey, dict[str, _RustMemoryObj]] = {}
        self._quarantine: list[_RustMemoryObj] = []
        BaseL1Manager.register_gauges(self)

    @property
    def l1_manager_id(self) -> int:
        return self._l1_manager_id

    @property
    def config(self) -> DRAML1ManagerConfig:
        return self._config

    @property
    def backend_type(self) -> L1BackendType:
        return L1BackendType.DRAM

    def get_memory_tags(self) -> MemoryTags:
        return MemoryTags(segment=MemorySegment.DRAM, residency=MemoryResidency.LOCAL)

    @l1_mgr_synchronized
    def register_listener(self, listener: L1ManagerListener) -> None:
        self._listeners.append(listener)

    @l1_mgr_synchronized
    def unregister_listener(self, listener: L1ManagerListener) -> None:
        self._listeners.remove(listener)

    def batch_from_keys(self, keys: list[ObjectKey]) -> "ObjectKeyBatch":
        """Map compatibility keys to positions in a native request capture."""
        return self._batch(keys)

    def _batch(self, keys: Iterable[ObjectKey]) -> "ObjectKeyBatch":
        identities = [key.identity for key in keys]
        if identities and self._can_pack(identities):
            first = identities[0]
            return self._batch_type(
                [identity.chunk_hash for identity in identities],
                [first.kv_rank],
                first.model_name,
                first.object_group_id,
                first.cache_salt,
                first.tags,
            )
        return self._batch_type.from_identities(identities)

    @staticmethod
    def _can_pack(identities: list[ObjectKeyIdentity]) -> bool:
        """Recognize rows whose keys share one validated identity context."""
        first = identities[0]
        tags = first.tags
        if type(first) is not ObjectKeyIdentity or type(tags) is not FrozenDict:
            return False
        if any(type(k) is not str or type(v) is not str for k, v in tags.items()):
            return False
        model, rank, group, salt = (
            first.model_name,
            first.kv_rank,
            first.object_group_id,
            first.cache_salt,
        )
        for identity in identities:
            if (
                type(identity) is not ObjectKeyIdentity
                or identity.model_name is not model
                or identity.kv_rank is not rank
                or identity.object_group_id is not group
                or identity.cache_salt is not salt
            ):
                return False
            other_tags = identity.tags
            if other_tags is tags:
                continue
            if type(other_tags) is not FrozenDict:
                return False
            # Compare only plain strings so user-defined equality cannot
            # collapse distinct serialized tag values into one context.
            if tags or other_tags:
                if (
                    any(
                        type(k) is not str or type(v) is not str
                        for k, v in other_tags.items()
                    )
                    or tags != other_tags
                ):
                    return False
        return True

    def _memory_obj(self, handle: "MemoryHandle") -> _RustMemoryObj:
        if self._pool is None:
            raise RuntimeError("Rust DRAM pool is closed")
        return _RustMemoryObj(self._pool, handle, self.l1_manager_id)

    def _read_results(
        self,
        keys: list[ObjectKey],
        codes: Iterable[int],
        handles: Iterable["MemoryHandle | None"],
    ) -> dict[ObjectKey, L1OperationResult]:
        pool = self._pool
        if pool is None:
            return dict.fromkeys(keys, (L1Error.KEY_NOT_EXIST, None))
        owner = self._l1_manager_id
        return {
            key: (
                _READ_ERRORS[code],
                _RustLeasedMemoryObj(pool, handle, owner)
                if handle is not None
                else None,
            )
            for key, code, handle in zip(keys, codes, handles, strict=True)
        }

    def _notify(
        self,
        method: str,
        event: EventType | None,
        keys: list[ObjectKey],
        **metadata: object,
    ) -> None:
        if not keys:
            return
        for listener in self._listeners:
            getattr(listener, method)(keys)
        if event is not None:
            self._event_bus.publish(
                Event(
                    event_type=event,
                    metadata={"l1_tag": self.config.tag, "keys": keys, **metadata},
                )
            )

    def _notify_sizes(
        self, method: str, event: EventType, sizes: dict[ObjectKey, int]
    ) -> None:
        self._notify(
            method,
            event,
            list(sizes),
            meta=[L1ObjectMeta(size, self.backend_type) for size in sizes.values()],
        )

    def _report_read_reserved(self, keys: list[ObjectKey]) -> None:
        self._notify("on_l1_keys_reserved_read", EventType.L1_READ_RESERVED, keys)

    @l1_mgr_synchronized
    def reserve_prefetch_hits(
        self, keys: list[ObjectKey], read_locks: int
    ) -> list[int]:
        """Acquire and track read locks, returning hit positions in input order."""
        count = validate_read_locks(read_locks)
        batch = self._batch(keys)
        hits = self._core.reserve_prefetch_hits(batch, count)
        if not hits:
            return hits
        all_hit = len(hits) == len(keys)
        reserved = keys.copy() if all_hit else [keys[position] for position in hits]
        try:
            self._report_read_reserved(reserved)
        except Exception:
            # The controller can release only rows that have returned hits.
            self._core.rollback_prefetch_hits(batch, hits, count)
            raise
        self._core.track_prefetch_locked(batch, None if all_hit else hits)
        return hits

    @l1_mgr_synchronized
    def can_read_native_requests(self) -> bool:
        return not any(
            self._event_bus.has_subscribers(event)
            for event in (
                EventType.L1_READ_RESERVED,
                EventType.L1_READ_FINISHED,
                EventType.L1_KEYS_ACCESSED,
            )
        ) and all(
            not listener.wants_key_batch(method)
            for listener in self._listeners
            for method in (
                "on_l1_keys_reserved_read",
                "on_l1_keys_read_finished",
                "on_l1_keys_accessed",
            )
        )

    def new_native_read_deadline(self) -> "NativeReadDeadline":
        """Capture the deadline before a packed lookup acquires any read locks."""
        return self._core.new_read_deadline()

    def lookup_native_prefix(self, batch: "ObjectKeyBatch", covered: int) -> int:
        """Retain the contiguous prefix past the engine-covered chunks."""
        return self._core.lookup_prefix(batch, covered)

    def _touch_native_batch(self, batch: "ObjectKeyBatch") -> None:
        if len(batch) and self.eviction_implementation != "python":
            self._core.touch_policy_keys(batch)

    @l1_mgr_synchronized
    def touch_native_batch(self, batch: "ObjectKeyBatch") -> None:
        self._touch_native_batch(batch)

    def read_native_batch(
        self,
        batch: "ObjectKeyBatch",
        deadline: float,
        native_deadline: "NativeReadDeadline | None" = None,
    ) -> RustTransferBatch | None:
        if time.monotonic() >= deadline:
            return None
        pool = self._pool
        if pool is None:
            return None
        leases = self._core.read_lease_batch(batch, native_deadline)
        if leases is None:
            return None
        return RustTransferBatch(pool, None, self.l1_manager_id, read_leases=leases)

    def finish_native_read(
        self,
        batch: "ObjectKeyBatch",
        deadline: float,
        native_deadline: "NativeReadDeadline | None" = None,
    ) -> None:
        if not len(batch) or time.monotonic() >= deadline:
            return
        codes, removed = self._core.finish_read_arrays(batch, 1, native_deadline)
        with self._lock:
            method, event = "on_l1_keys_read_finished", EventType.L1_READ_FINISHED
            if self._event_bus.has_subscribers(event) or any(
                listener.wants_key_batch(method) for listener in self._listeners
            ):
                self._notify(
                    method,
                    event,
                    [
                        _policy_key(batch[pos])
                        for pos, code in enumerate(codes)
                        if code == _READ_SUCCESS
                    ],
                )
            else:
                for listener in self._listeners:
                    listener.on_native_key_count(method, codes.count(_READ_SUCCESS))
            if removed:
                self._report_deleted(
                    {_policy_key(batch[pos]): size for pos, size in removed}
                )

    @l1_mgr_synchronized
    def reserve_read(
        self, keys: list[ObjectKey], read_locks: int = 1
    ) -> dict[ObjectKey, L1OperationResult]:
        codes, handles = self._core.read_arrays(
            self._batch(keys), validate_read_locks(read_locks)
        )
        results = self._read_results(keys, codes, handles)
        self._report_read_reserved(
            [key for key, (_, obj) in results.items() if obj is not None]
        )
        return results

    @l1_mgr_synchronized
    def unsafe_read(self, keys: list[ObjectKey]) -> dict[ObjectKey, L1OperationResult]:
        codes, handles = self._core.read_arrays(self._batch(keys))
        return self._read_results(keys, codes, handles)

    @l1_mgr_synchronized
    def read_locked_views(self, keys: list[ObjectKey]) -> list[MemoryObj] | None:
        """Return ordered views when every key holds a live read lock."""
        pool = self._pool
        if pool is None:
            return None
        leases = self._core.read_locked_leases(self._batch(keys))
        if leases is None:
            return None
        owner = self._l1_manager_id
        return [_RustLeasedMemoryObj(pool, handle, owner) for handle in leases]

    @l1_mgr_synchronized
    def finish_read(
        self, keys: list[ObjectKey], read_locks: int = 1
    ) -> dict[ObjectKey, L1Error]:
        codes, removed = self._core.finish_read_arrays(
            self._batch(keys), validate_read_locks(read_locks)
        )
        results = dict(zip(keys, map(_READ_ERRORS.__getitem__, codes), strict=True))
        successful = (
            list(results)
            if codes.count(_READ_SUCCESS) == len(codes)
            else [key for key, result in results.items() if result == L1Error.SUCCESS]
        )
        self._notify(
            "on_l1_keys_read_finished",
            EventType.L1_READ_FINISHED,
            successful,
        )
        if removed:
            self._report_deleted({keys[position]: size for position, size in removed})
        return results

    def _discard(self, obj: _RustMemoryObj) -> None:
        if obj.is_pinned:
            self._quarantine.append(obj)

    def _prune_staging(self, key: ObjectKey, tag: str | None = None) -> None:
        writers = self._staging.get(key)
        if writers is None:
            return
        tags = tuple(writers) if tag is None else (tag,)
        for name in tags:
            obj = writers.get(name)
            if obj is not None and not obj.handle.writer_is_active():
                self._discard(writers.pop(name))
        if not writers:
            del self._staging[key]

    @l1_mgr_synchronized
    def reserve_write(
        self,
        keys: list[ObjectKey],
        is_temporary: list[bool],
        layout_desc: MemoryLayoutDesc,
        tag: str = "",
        *,
        allow_resident: bool = False,
    ) -> dict[ObjectKey, L1OperationResult]:
        if self._pool is None:
            raise RuntimeError("Rust DRAM pool is closed")
        if len(keys) != len(is_temporary):
            raise ValueError("One temporary flag is required per key")
        temporary = dict(zip(keys, is_temporary, strict=True))
        keys = list(temporary)
        size = sum(
            shape.numel() * dtype.itemsize
            for shape, dtype in zip(layout_desc.shapes, layout_desc.dtypes, strict=True)
        )
        if not keys:
            return {}
        layout = MemoryLayoutDesc(list(layout_desc.shapes), list(layout_desc.dtypes))
        batch = self._batch(keys)
        if any(tag in self._staging.get(key, {}) for key in keys):
            # Release the adapter's own reference before retrying allocation.
            # Exposed views and quarantined writers still retain their leases.
            self._core.reap_expired_writers(batch, tag)
            for key in keys:
                self._prune_staging(key, tag)
        outcomes = self._core.reserve_write(
            batch,
            size,
            list(temporary.values()),
            tag,
            allow_resident=allow_resident,
            layout=layout,
        )
        results: dict[ObjectKey, L1OperationResult] = {}
        successful = []
        try:
            for key, (code, handle) in zip(keys, outcomes, strict=True):
                self._prune_staging(key, tag)
                if handle is None:
                    results[key] = (L1Error(code), None)
                    continue
                obj = self._memory_obj(handle)
                obj.is_temporary = temporary[key]
                self._staging.setdefault(key, {})[tag] = obj
                results[key] = (L1Error.SUCCESS, obj)
                successful.append(key)
        except Exception:
            self._core.finish_write_and_delete(
                batch, [handle for _, handle in outcomes], tag
            )
            for key in successful:
                self._prune_staging(key, tag)
            raise
        self._notify(
            "on_l1_keys_reserved_write",
            EventType.L1_WRITE_RESERVED,
            successful,
            tag=tag,
        )
        return results

    @l1_mgr_synchronized
    def can_write_native_requests(self) -> bool:
        return not self._event_bus.has_subscribers(EventType.L1_WRITE_RESERVED) and all(
            not listener.wants_key_batch("on_l1_keys_reserved_write")
            for listener in self._listeners
        )

    def reserve_write_batch(
        self, batch: "ObjectKeyBatch", layout_desc: MemoryLayoutDesc, tag: str
    ) -> RustTransferBatch:
        """Retain positional writers for transfer and completion."""
        pool = self._pool
        if pool is None:
            raise RuntimeError("Rust DRAM pool is closed")
        size = sum(
            shape.numel() * dtype.itemsize
            for shape, dtype in zip(layout_desc.shapes, layout_desc.dtypes, strict=True)
        )
        leases = self._core.reserve_write_leases(batch, size, tag, layout_desc)
        with self._lock:
            closed = self._pool is not pool
        if closed:
            self._core.finish_write_leases(batch, leases, tag, False)
            raise RuntimeError("Rust DRAM pool is closed")
        try:
            return RustTransferBatch(
                pool, None, self.l1_manager_id, write_leases=leases
            )
        except MemoryError:
            self._core.finish_write_leases(batch, leases, tag, False)
            raise

    def _complete_transfer_write(
        self,
        batch: "ObjectKeyBatch",
        objects: RustTransferBatch,
        tag: str,
        commit: bool,
        success_only: bool,
    ) -> list[int] | bytes:
        if objects.write_leases is not None:
            return self._core.finish_write_leases(
                batch, objects.write_leases, tag, commit, success_only=success_only
            )
        if commit:
            return self._core.finish_write(batch, objects.handles, tag)
        return self._core.finish_write_and_delete(batch, objects.handles, tag)

    def finish_write_batch(
        self,
        batch: "ObjectKeyBatch",
        objects: RustTransferBatch,
        tag: str,
        commit: bool,
        extra_attributes: dict[str, object] | None,
        *,
        success_only: bool = False,
    ) -> list[int] | bytes:
        """Complete the writers, optionally skipping lookups for missing leases."""
        if commit:
            method = "on_l1_keys_write_finished"
            event = EventType.L1_WRITE_FINISHED
            with self._lock:
                listeners = tuple(self._listeners)
                observe = self._event_bus.has_subscribers(event) or any(
                    listener.wants_key_batch(method) for listener in listeners
                )
                if observe:
                    handles = objects.handles
                    resident = self._core.residents(batch)
                    codes = self._complete_transfer_write(
                        batch, objects, tag, True, success_only
                    )
                    stored = {
                        _policy_key(batch[pos], extra_attributes): handle.used_size
                        for pos, handle in enumerate(handles)
                        if handle is not None
                        and codes[pos] == L1Error.SUCCESS.value
                        and resident[pos] is None
                    }
                    self._notify_sizes(method, event, stored)
                    return codes
            codes = self._complete_transfer_write(
                batch, objects, tag, True, success_only
            )
            if listeners:
                with self._lock:
                    count = codes.count(L1Error.SUCCESS.value)
                    for listener in listeners:
                        listener.on_native_key_count(method, count)
            return codes
        codes = self._complete_transfer_write(batch, objects, tag, False, success_only)
        with self._lock:
            count = codes.count(L1Error.SUCCESS.value)
            for listener in self._listeners:
                listener.on_native_key_count("on_l1_keys_deleted_by_manager", count)
            for obj in objects.materialized_objects():
                self._discard(obj)
        return codes

    @l1_mgr_synchronized
    def quarantine_transfer_batch(self, objects: RustTransferBatch) -> None:
        """Keep every possibly in-flight allocation alive until shutdown."""
        for index in range(len(objects)):
            obj = objects[index]
            if obj is not None:
                self._quarantine.append(obj)

    def _writers(self, keys: list[ObjectKey], tag: str) -> list["MemoryHandle | None"]:
        return [
            obj.handle
            if (obj := self._staging.get(key, {}).get(tag)) is not None
            else None
            for key in keys
        ]

    def _consume_staging(
        self, key: ObjectKey, tag: str, admitted: bool
    ) -> _RustMemoryObj:
        writers = self._staging[key]
        obj = writers.pop(tag)
        if not writers:
            del self._staging[key]
        if not admitted:
            self._discard(obj)
        return obj

    @l1_mgr_synchronized
    def finish_write(
        self, keys: list[ObjectKey], tag: str = ""
    ) -> dict[ObjectKey, L1Error]:
        keys = list(dict.fromkeys(keys))
        batch = self._batch(keys)
        resident = self._core.residents(batch)
        codes = self._core.finish_write(batch, self._writers(keys, tag), tag)
        results = dict(zip(keys, map(L1Error, codes), strict=True))
        stored = {}
        for key, old_size in zip(keys, resident, strict=True):
            if results[key] != L1Error.SUCCESS:
                continue
            obj = self._consume_staging(key, tag, old_size is None)
            if old_size is None and not obj.is_temporary:
                stored[key] = obj.get_size()
        self._notify_sizes(
            "on_l1_keys_write_finished", EventType.L1_WRITE_FINISHED, stored
        )
        return results

    @l1_mgr_synchronized
    def finish_write_and_reserve_read(
        self, keys: list[ObjectKey], read_locks: int = 1, tag: str = ""
    ) -> dict[ObjectKey, L1OperationResult]:
        keys = list(dict.fromkeys(keys))
        batch = self._batch(keys)
        resident = self._core.residents(batch)
        outcomes = self._core.finish_write_and_reserve_read(
            batch, self._writers(keys, tag), validate_read_locks(read_locks), tag
        )
        codes, handles = zip(*outcomes, strict=True) if outcomes else ((), ())
        results = self._read_results(keys, codes, handles)
        stored, resident_hits = {}, []
        for key, old_size in zip(keys, resident, strict=True):
            if results[key][0] != L1Error.SUCCESS:
                continue
            obj = self._consume_staging(key, tag, old_size is None)
            if old_size is None:
                stored[key] = obj.get_size()
            else:
                resident_hits.append(key)
        self._report_read_reserved(resident_hits)
        self._notify_sizes(
            "on_l1_keys_finish_write_and_reserve_read",
            EventType.L1_WRITE_FINISHED_AND_READ_RESERVED,
            stored,
        )
        return results

    @l1_mgr_synchronized
    def finish_write_and_delete(
        self, keys: list[ObjectKey], tag: str = ""
    ) -> dict[ObjectKey, L1Error]:
        keys = list(dict.fromkeys(keys))
        batch = self._batch(keys)
        resident = self._core.residents(batch)
        codes = self._core.finish_write_and_delete(batch, self._writers(keys, tag), tag)
        results = dict(zip(keys, map(L1Error, codes), strict=True))
        gone = []
        for key, old_size in zip(keys, resident, strict=True):
            if results[key] == L1Error.SUCCESS:
                self._consume_staging(key, tag, admitted=False)
                if old_size is None and key not in self._staging:
                    gone.append(key)
        self._notify("on_l1_keys_deleted_by_manager", None, gone)
        return results

    def _report_deleted(self, sizes: dict[ObjectKey, int]) -> None:
        self._notify_sizes(
            "on_l1_keys_deleted_by_manager", EventType.L1_KEYS_EVICTED, sizes
        )

    def _delete(
        self, keys: list[ObjectKey], *, force: bool, clear: bool
    ) -> dict[ObjectKey, L1Error]:
        batch = self._batch(keys)
        before = self._core.residents(batch)
        codes = self._core.delete(batch, force, clear=clear)
        after = self._core.residents(batch) if clear else [None] * len(keys)
        results = dict(zip(keys, map(L1Error, codes), strict=True))
        removed, gone = {}, []
        for key, old_size, new_size in zip(keys, before, after, strict=True):
            self._prune_staging(key)
            if results[key] != L1Error.SUCCESS:
                continue
            if old_size is not None and new_size is None:
                removed[key] = old_size
            if old_size is None and key not in self._staging:
                gone.append(key)
        self._report_deleted(removed)
        self._notify("on_l1_keys_deleted_by_manager", None, gone)
        return results

    @l1_mgr_synchronized
    def delete(
        self, keys: list[ObjectKey], force: bool = False
    ) -> dict[ObjectKey, L1Error]:
        return self._delete(list(dict.fromkeys(keys)), force=force, clear=False)

    @property
    def eviction_implementation(self) -> L1EvictionImplementation:
        """Identify the configured eviction implementation."""
        return self._config.eviction_implementation

    @l1_mgr_synchronized
    def poll_policy_events(self) -> list[L1PolicyEvent]:
        """Drain native policy events with keys and their command versions."""
        return [
            (kind, [(_policy_key(identity), version) for identity, version in keys])
            for kind, keys in self._core.poll_policy_events()
        ]

    @l1_mgr_synchronized
    def apply_eviction(self, commands: list[tuple[ObjectKey, int]]) -> None:
        """Discard current, unlocked versions from a Python policy's batch."""
        if commands:
            keys, versions = zip(*commands, strict=True)
            self._report_policy_evictions(
                self._core.apply_eviction(self._batch(keys), list(versions))
            )

    @l1_mgr_synchronized
    def evict_lru(self, ratio: float) -> None:
        """Run native LRU and notify existing L1 observers of its deletions."""
        self._report_policy_evictions(self._core.evict_lru(ratio))

    def _report_policy_evictions(
        self, evicted: list[tuple[ObjectKeyIdentity, bool, int | None]]
    ) -> None:
        if (
            not self._staging
            and not self._listeners
            and not self._event_bus.has_subscribers(EventType.L1_KEYS_EVICTED)
        ):
            return
        removed, expired = {}, []
        for identity, absent, size in evicted:
            key = _policy_key(identity)
            self._prune_staging(key)
            if size is not None:
                removed[key] = size
            elif absent:
                expired.append(key)
        self._report_deleted(removed)
        self._notify("on_l1_keys_deleted_by_manager", None, expired)

    @l1_mgr_synchronized
    def touch_keys(self, keys: list[ObjectKey]) -> None:
        if self.eviction_implementation != "python":
            self._core.touch_policy_keys(self._batch(keys))
        self._notify("on_l1_keys_accessed", EventType.L1_KEYS_ACCESSED, keys)

    @l1_mgr_synchronized
    def clear(self, force: bool = False) -> None:
        keys = dict.fromkeys(map(_policy_key, self._core.keys()))
        self._delete(list(keys), force=force, clear=True)

    def is_key_evictable(self, key: ObjectKey) -> bool:
        return self._core.is_evictable(self._batch([key]))

    def get_memory_usage(self) -> tuple[int, int]:
        return self._core.memory_usage()

    def get_staging_memory_usage(self) -> int:
        return self._core.staging_bytes()

    @l1_mgr_synchronized
    def get_quarantined_memory_usage(self) -> int:
        return sum(obj.get_size() for obj in self._quarantine)

    @l1_mgr_synchronized
    def track_prefetch_locked(self, keys: list[ObjectKey]) -> None:
        self._core.track_prefetch_locked(self._batch(keys))

    def get_prefetch_locked_bytes(self) -> int:
        return self._core.prefetch_locked_bytes()

    def get_capacity_bytes(self) -> int:
        return self.config.memory_config.size_in_bytes

    @l1_mgr_synchronized
    def get_l1_memory_desc(self) -> L1MemoryDesc | None:
        if self._pool is None:
            return None
        return L1MemoryDesc(
            ptr=self._pool.ptr,
            size=self.get_capacity_bytes(),
            align_bytes=self.config.memory_config.align_bytes,
            stable_registration_size=self.get_capacity_bytes(),
        )

    @l1_mgr_synchronized
    def report_status(self) -> dict[str, object]:
        used, total = self.get_memory_usage()
        return {
            **self._core.status(),
            "is_healthy": self.memcheck(),
            "implementation": "rust",
            "backend": self.backend_type.value,
            "quarantined_object_count": len(self._quarantine),
            "quarantined_bytes": self.get_quarantined_memory_usage(),
            "memory_used_bytes": used,
            "memory_total_bytes": total,
            "memory_configured_bytes": self.get_capacity_bytes(),
            "memory_usage_ratio": used / total,
            "write_ttl_seconds": self.config.write_ttl_seconds,
            "read_ttl_seconds": self.config.read_ttl_seconds,
        }

    def memcheck(self) -> bool:
        return self._core.memcheck()

    @l1_mgr_synchronized
    def close(self) -> None:
        if self._pool is not None:
            self._core.reset()
            self._staging.clear()
            self._quarantine.clear()
            self._pool = None
            BaseL1Manager.unregister_gauges(self._l1_manager_id)
