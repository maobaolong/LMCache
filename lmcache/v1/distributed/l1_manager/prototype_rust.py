# SPDX-License-Identifier: Apache-2.0
"""Bridge the distributed storage manager to an opt-in Rust DRAM index."""

# Standard
from collections import OrderedDict
from collections.abc import Iterable
from functools import cached_property, lru_cache
from operator import is_
from threading import Lock, RLock
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, cast, overload
import ctypes
import sys
import sysconfig
import time
import weakref

# Third Party
import torch

# First Party
from lmcache import device_ops
from lmcache.v1.common.frozen_dict import FrozenDict
from lmcache.v1.common.memory_management import HostMemoryBatch
from lmcache.v1.distributed.api import (
    L1BackendType,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    ObjectKeyIdentity,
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
    BaseL1Manager,
    _l1_staging_bytes_or_zero,
    _l1_usage_ratio_or_zero,
    l1_mgr_synchronized,
    next_l1_manager_id,
    validate_read_locks,
)
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.server_common.memory.allocators.mixed_memory_allocator import (
    MixedMemoryAllocator,
)

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed._rust_core import (
        MemoryHandle,
        NativeReadDeadline,
        ObjectKeyBatch,
    )

_ERRORS = {error.value: error for error in L1Error}
_SUCCESS = L1Error.SUCCESS.value
# Free-threaded builds do not use reference counts for exclusivity.
_RECYCLE = sys.implementation.name == "cpython" and not sysconfig.get_config_var(
    "Py_GIL_DISABLED"
)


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


_NO_TAGS: FrozenDict[str, str] = FrozenDict()


def _policy_key(
    identity: ObjectKeyIdentity, extra_attributes: dict[str, object] | None = None
) -> ObjectKey:
    # Only native policy records reach here. Their fields have already
    # passed ObjectKeyContext validation. Avoid validating model, salt
    # and tags a second time or importing FrozenDict once per empty map.
    # The count API returns keys, without retaining request-scoped attributes.
    source = getattr(identity, "source", None)
    if type(source) is ObjectKeyIdentity:
        return ObjectKey(identity=source, extra_attributes=extra_attributes)
    value = object.__new__(ObjectKeyIdentity)
    value.__dict__.update(
        chunk_hash=identity.chunk_hash,
        model_name=identity.model_name,
        kv_rank=identity.kv_rank,
        object_group_id=identity.object_group_id,
        cache_salt=identity.cache_salt,
        tags=identity.tags if getattr(identity, "has_tags", True) else _NO_TAGS,
    )
    return ObjectKey(identity=value, extra_attributes=extra_attributes)


class _PinnedPool:
    """Keep the pinned allocation registered while any buffer view exists."""

    def __init__(self, allocator: MixedMemoryAllocator) -> None:
        self.allocator = allocator
        self.ptr = self.allocator.buffer.data_ptr()
        self.view_lock = RLock()

    def __del__(self) -> None:
        self.allocator.close()


class _RustLeasedMemoryObj(TensorMemoryObj):
    """Retain a read or write lease and materialize views only on demand."""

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

    def set_used_size(self, n: int) -> None:
        """Validate the write grant before changing the visible byte count."""
        self.handle.set_used_size(n)
        super().set_used_size(n)

    @property
    def shm_offset(self) -> int:
        """Return the pool offset without constructing tensor metadata."""
        return self.handle.offset

    @cached_property
    def _exporter(self) -> ctypes.Array:
        exporter = _leased_exporter_type(self.handle.extent).from_address(self.data_ptr)
        exporter.pool = self._pool  # type: ignore[attr-defined]
        exporter.lease = self.handle  # type: ignore[attr-defined]
        return exporter

    @cached_property
    def raw_data(self) -> torch.Tensor:
        return torch.frombuffer(self._exporter, dtype=torch.uint8)

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self._exporter)[: self.get_size()]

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
        self, pool: _PinnedPool, handles: list["MemoryHandle | None"], owner: int
    ) -> None:
        self._pool = pool
        self._handles = handles
        self._owner = owner
        self._objects: dict[MemoryHandle, _RustLeasedMemoryObj] = {}

    @property
    def handles(self) -> list["MemoryHandle | None"]:
        """Return the original handles for stream-ordered completion."""
        return self._handles

    def __len__(self) -> int:
        return len(self._handles)

    @overload
    def __getitem__(self, index: int) -> _RustLeasedMemoryObj | None: ...

    @overload
    def __getitem__(self, index: slice) -> list[_RustLeasedMemoryObj | None]: ...

    def __getitem__(
        self, index: int | slice
    ) -> _RustLeasedMemoryObj | None | list[_RustLeasedMemoryObj | None]:
        if isinstance(index, slice):
            return [self[pos] for pos in range(*index.indices(len(self)))]
        handle = self._handles[index]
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
        regions: list[tuple[int, int, int] | None] = []
        for handle in self._handles:
            if handle is None:
                regions.append(None)
            else:
                offset = handle.offset
                regions.append((base + offset, offset, handle.used_size))
        return regions

    def with_positions(
        self, count: int, positions: Iterable[int]
    ) -> "RustTransferBatch":
        """Map reserved handles to their positions in an object group's chunks."""
        handles: list[MemoryHandle | None] = [None] * count
        for position, handle in zip(positions, self._handles, strict=True):
            handles[position] = handle
        # Both views must yield the same compatibility object for a given handle.
        batch = RustTransferBatch(self._pool, handles, self._owner)
        batch._objects = self._objects
        return batch

    def materialized_objects(self) -> Iterable[_RustLeasedMemoryObj]:
        """Return compatibility objects used by a fallback transfer."""
        return self._objects.values()


class _ReadPlan:
    """Bounded output storage for hot, identical request batches."""

    def __init__(
        self,
        keys: list[ObjectKey],
        batch: "ObjectKeyBatch",
        results: dict[ObjectKey, L1OperationResult],
        hot: bool,
    ) -> None:
        self.keys = keys.copy()
        self.batch = batch
        # CPython can reuse the dictionary hashes even on the first release.
        # Keep no caller-owned rows, leases or mutable result dictionaries.
        self.success = dict.fromkeys(results, L1Error.SUCCESS)
        self.hot = hot
        self.rows: object | None = None


class _PendingWrite(NamedTuple):
    keys: list[ObjectKey]
    batch: "ObjectKeyBatch"
    rows: dict[ObjectKey, L1OperationResult]
    grants: object
    completed: dict[ObjectKey, L1Error]


class _Index(Protocol):
    """Typed boundary for the prototype's extension API."""

    def _read_ttl(self, ms: int) -> None: ...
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


L1PolicyEvent = tuple[str, list[tuple[ObjectKey, int]]]
L1EvictionImplementation = Literal["rust", "python", "queued"]


class _NativeManager(L1ManagerInterface):
    """Use the Rust state machine with the existing Python L1 interface.

    Only staging buffers need a Python table for write completion and pin
    tracking. Resident keys, locks, and allocation leases live in Rust.
    """

    _has_quarantine_gauge = False
    # Only the prototype count API returns full keys. The production LRU
    # can use native identities without retaining Python references.
    _return_victims = False

    def __init__(self, config: L1ManagerConfig) -> None:
        memory = config.memory_config
        if (
            memory.use_lazy
            or memory.shm_name
            or memory.use_hugepages
            or memory.mlock
            or memory.devdax_path
        ):
            raise ValueError("Rust L1 requires a fixed private DRAM pool")
        self._eviction: L1EvictionImplementation = getattr(
            config, "eviction_implementation", "rust"
        )
        # The extension is optional on the default Python path.
        try:
            # First Party
            from lmcache.v1.distributed._rust_core import (
                ObjectKeyBatch,
                ReadView,
                RustDramL1,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Rust DRAM requires an LMCache build with LMCACHE_BUILD_RUST_CORE=1"
            ) from exc

        memory = config.memory_config
        size, alignment = memory.size_in_bytes, memory.align_bytes
        # A native read view implements the MemoryObj protocol, forwarding
        # mutable metadata and exports to a private TensorMemoryObj on demand.
        TensorMemoryObj.register(ReadView)
        self._config = config
        self._l1_manager_id = next_l1_manager_id()
        self._batch_type = ObjectKeyBatch
        self._batch_lock = Lock()
        self._recent: OrderedDict[ObjectKeyBatch, None] = OrderedDict()
        self._reads: OrderedDict[int, _ReadPlan] = OrderedDict()
        self._batches: OrderedDict[
            int,
            tuple[
                weakref.ReferenceType[ObjectKey],
                list[ObjectKeyIdentity],
                ObjectKeyBatch,
            ],
        ] = OrderedDict()
        # The original allocator registers one region. Newer backends can
        # report a shorter span, across which no transfer may extend.
        span = getattr(device_ops, "pinned_registration_span", lambda n: n)(size)
        self._core = RustDramL1(
            size,
            alignment,
            config.write_ttl_seconds * 1000,
            config.read_ttl_seconds * 1000,
            external=True,
            segment=span if span < size else None,
            eviction=self._eviction,
        )
        self._pool: _PinnedPool | None = _PinnedPool(
            MixedMemoryAllocator(size, align_bytes=alignment)
        )
        self._lock = RLock()
        self._listeners: list[L1ManagerListener] = []
        self._event_bus = get_event_bus()
        self._pending: _PendingWrite | None = None
        self._staging: dict[ObjectKey, dict[str, _RustLeasedMemoryObj]] = {}
        self._quarantine: list[_RustLeasedMemoryObj] = []
        with BaseL1Manager._gauge_lock:
            if not _NativeManager._has_quarantine_gauge:
                register_gauge(
                    "lmcache.l1_manager",
                    "lmcache_mp.l1_quarantined_bytes",
                    "Pinned staging bytes withheld until close",
                    lambda: BaseL1Manager._observations(
                        lambda obj: getattr(
                            obj, "get_quarantined_memory_usage", lambda: 0
                        )()
                    ),
                )
                _NativeManager._has_quarantine_gauge = True
            BaseL1Manager._gauge_targets[self._l1_manager_id] = cast(
                BaseL1Manager, self
            )
            if not BaseL1Manager._gauge_registered:
                BaseL1Manager._gauge_registered = True
                register_gauge(
                    "lmcache.l1_manager",
                    "lmcache_mp.l1_memory_usage_bytes",
                    "Bytes currently held in L1 cache",
                    lambda: BaseL1Manager._observations(
                        lambda m: m.get_memory_usage()[0]
                    ),
                )
                register_gauge(
                    "lmcache.l1_manager",
                    "lmcache_mp.l1_usage_ratio",
                    "L1 used/total ratio (0.0–1.0)",
                    lambda: BaseL1Manager._observations(_l1_usage_ratio_or_zero),
                )
                register_gauge(
                    "lmcache.l1_manager",
                    "lmcache_mp.l1_staging_bytes",
                    "Bytes held by L1 staging objects (write-reserved, not admitted)",
                    lambda: BaseL1Manager._observations(_l1_staging_bytes_or_zero),
                )

    @property
    def l1_manager_id(self) -> int:
        return self._l1_manager_id

    @property
    def config(self) -> L1ManagerConfig:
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
        # Cache immutable encoding only. Never retain request attributes,
        # live grants or lookup results. A caller can reorder its list.
        token = id(identities[0]) if identities else 0
        # batch_from_keys and is_key_evictable can run outside self._lock.
        with self._batch_lock:
            cached = self._batches.get(token)
            if cached is not None:
                anchor, previous, batch = cached
                # Keep the anchor alive during comparison so the weakref
                # callback cannot clear a matching prefix mid-iteration.
                live = anchor()
                if (
                    live is not None
                    and len(previous) == len(identities)
                    and all(map(is_, previous, identities))
                ):
                    self._batches.move_to_end(token)
                    return batch
        width = getattr(self, "_hash_len", None)
        chunks = self._shared_hashes(identities, width) if identities else None
        if chunks is not None:
            first = identities[0]
            batch = self._batch_type(
                chunks,
                [first.kv_rank],
                first.model_name,
                first.object_group_id,
                first.cache_salt,
                first.tags,
            )
            if (
                type(keys) is list
                and keys
                and type(keys[0]) is ObjectKey
                and len(identities) <= 2048
            ):
                # Anchor reuse to the first request key, never to an identity
                # held by this cache. Drop the entire identity list when that
                # key dies. The callback touches no lock or other cache entry.
                anchor = weakref.ref(keys[0], lambda _: identities.clear())
                with self._batch_lock:
                    if self._pool is None:
                        return batch
                    self._batches[token] = (anchor, identities, batch)
                    self._batches.move_to_end(token)
                    if len(self._batches) > 32:
                        self._batches.popitem(last=False)
            return batch
        if width and any(len(item.chunk_hash) != width for item in identities):
            raise ValueError(f"Expected {width}-byte chunk hashes")
        return self._batch_type.from_identities(identities)

    @staticmethod
    def _shared_hashes(
        identities: list[ObjectKeyIdentity], width: int | None
    ) -> list[bytes] | None:
        """Recognize rows whose keys share one validated identity context."""
        first = identities[0]
        tags = first.tags
        if type(first) is not ObjectKeyIdentity or type(tags) is not FrozenDict:
            return None
        if any(type(k) is not str or type(v) is not str for k, v in tags.items()):
            return None
        model, rank, group, salt = (
            first.model_name,
            first.kv_rank,
            first.object_group_id,
            first.cache_salt,
        )
        chunks = []
        for identity in identities:
            if (
                type(identity) is not ObjectKeyIdentity
                or identity.model_name is not model
                or identity.kv_rank is not rank
                or identity.object_group_id is not group
                or identity.cache_salt is not salt
            ):
                return None
            chunk = identity.chunk_hash
            if type(chunk) is not bytes:
                return None
            if width and len(chunk) != width:
                raise ValueError(f"Expected {width}-byte chunk hashes")
            chunks.append(chunk)
            other_tags = identity.tags
            if other_tags is tags:
                continue
            if type(other_tags) is not FrozenDict:
                return None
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
                    return None
        return chunks

    def _memory_obj(self, handle: "MemoryHandle") -> _RustLeasedMemoryObj:
        if self._pool is None:
            raise RuntimeError("Rust DRAM pool is closed")
        return _RustLeasedMemoryObj(self._pool, handle, self.l1_manager_id)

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
                _ERRORS[code],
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
        if event is not None and self._event_bus.enabled:
            self._event_bus.publish(
                Event(
                    event_type=event,
                    metadata={"l1_tag": self.config.tag, "keys": keys, **metadata},
                )
            )

    def _notify_sizes(
        self, method: str, event: EventType, sizes: dict[ObjectKey, int]
    ) -> None:
        if not self._event_bus.enabled:
            if self._listeners:
                self._notify(method, None, list(sizes))
            return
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
            not getattr(listener, "wants_key_batch", lambda _: True)(method)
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
        leases = self._core.read_locked_leases(batch, native_deadline)
        if leases is None:
            return None
        return RustTransferBatch(pool, list(leases), self.l1_manager_id)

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
            if removed:
                self._reads.clear()
            method, event = "on_l1_keys_read_finished", EventType.L1_READ_FINISHED
            if self._event_bus.has_subscribers(event) or any(
                getattr(listener, "wants_key_batch", lambda _: True)(method)
                for listener in self._listeners
            ):
                self._notify(
                    method,
                    event,
                    [
                        _policy_key(batch[pos])
                        for pos, code in enumerate(codes)
                        if code == _SUCCESS
                    ],
                )
            else:
                for listener in self._listeners:
                    getattr(listener, "on_native_key_count", lambda *_: None)(
                        method, codes.count(_SUCCESS)
                    )
            if removed:
                self._report_deleted(
                    {_policy_key(batch[pos]): size for pos, size in removed}
                )

    def _read_plan(self, keys: list[ObjectKey]) -> _ReadPlan | None:
        if self._reads and keys:
            token = id(keys[0])
            plan = self._reads.get(token)
            if (
                plan is not None
                and len(plan.keys) == len(keys)
                and all(map(is_, keys, plan.keys))
            ):
                self._reads.move_to_end(token)
                return plan
        return None

    def _read(
        self, keys: list[ObjectKey], count: int | None
    ) -> dict[ObjectKey, L1OperationResult]:
        plan = self._read_plan(keys)
        batch = plan.batch if plan is not None else self._batch(keys)
        if self._pool is None:
            return dict.fromkeys(keys, (L1Error.KEY_NOT_EXIST, None))
        cache = (
            plan is None
            and _RECYCLE
            and count is not None
            and 0 < len(keys) <= 2048
            and all(type(k) is ObjectKey and not k.extra_attributes for k in keys)
        )
        hot = plan.hot if plan is not None else cache and batch in self._recent
        rows, frame = self._core._read_dict(
            keys,
            batch,
            _ERRORS,
            _RustLeasedMemoryObj,
            self._pool,
            self._l1_manager_id,
            # A caller that only takes locks may discard the reservation
            # result immediately. Let its first lookup reuse those rows too.
            # The normal identity, lock and escape checks still apply.
            hot or cache,
            count,
            plan.rows if plan is not None else None,
        )
        if cache:
            if not hot:
                self._recent[batch] = None
                if len(self._recent) > 32:
                    self._recent.popitem(last=False)
            plan = _ReadPlan(keys, batch, rows, hot)
            self._reads[id(keys[0])] = plan
            if len(self._reads) > 32:
                self._reads.popitem(last=False)
        if plan is not None:
            plan.rows = frame
        return rows

    @l1_mgr_synchronized
    def reserve_read(
        self, keys: list[ObjectKey], read_locks: int = 1
    ) -> dict[ObjectKey, L1OperationResult]:
        results = self._read(keys, validate_read_locks(read_locks))
        if self._listeners or self._event_bus.enabled:
            self._report_read_reserved(
                [key for key, (_, obj) in results.items() if obj is not None]
            )
        return results

    @l1_mgr_synchronized
    def unsafe_read(self, keys: list[ObjectKey]) -> dict[ObjectKey, L1OperationResult]:
        return self._read(keys, None)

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
        plan = self._read_plan(keys)
        codes, removed = self._core._release_public(
            plan.batch if plan is not None else self._batch(keys),
            validate_read_locks(read_locks),
        )
        if removed:
            self._reads.clear()
        elif plan is not None and not plan.hot:
            self._reads.pop(id(keys[0]), None)
        # The status can be uniform even if a temporary was deleted. Always
        # use the current input keys and process the removal notifications.
        complete = codes.count(_SUCCESS) == len(codes)
        if complete:
            results = (
                plan.success.copy()
                if plan is not None
                else dict.fromkeys(keys, L1Error.SUCCESS)
            )
        else:
            results = dict(zip(keys, map(_ERRORS.__getitem__, codes), strict=True))
        if self._listeners or self._event_bus.enabled:
            successful = (
                list(results)
                if complete
                else [
                    key for key, result in results.items() if result == L1Error.SUCCESS
                ]
            )
            self._notify(
                "on_l1_keys_read_finished",
                EventType.L1_READ_FINISHED,
                successful,
            )
        if removed:
            self._report_deleted({keys[position]: size for position, size in removed})
        return results

    def _discard(self, obj: _RustLeasedMemoryObj) -> None:
        if obj.is_pinned:
            self._quarantine.append(obj)

    def _expand_pending(self) -> None:
        """Switch to per-tag lookup before any overlapping staging mutation."""
        pending = self._pending
        if pending is not None:
            self._staging.update(
                (key, {"": cast(_RustLeasedMemoryObj, obj)})
                for key, (_, obj) in pending.rows.items()
                if obj is not None
            )
            self._pending = None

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
        size = sum(
            shape.numel() * dtype.itemsize
            for shape, dtype in zip(layout_desc.shapes, layout_desc.dtypes, strict=True)
        )
        pending = self._pending
        if (
            pending is not None
            and not tag
            and not allow_resident
            and not self._listeners
            and not self._event_bus.enabled
            and len(keys) == len(pending.keys)
            and all(map(is_, pending.keys, keys))
            and self._core._all_default_busy(pending.batch, size)
        ):
            return dict.fromkeys(keys, (L1Error.KEY_NOT_WRITABLE, None))
        # An expired retry may need the last block held by this plan.
        del pending
        self._expand_pending()
        ordinary = (
            not tag
            and not allow_resident
            and not self._staging
            and not any(is_temporary)
            and not self._core.staging_bytes()
            and not self._listeners
            and not self._event_bus.enabled
        )
        if ordinary:
            completed = dict.fromkeys(keys, L1Error.SUCCESS)
            keys = list(completed)
        else:
            temporary = dict(zip(keys, is_temporary, strict=True))
            keys = list(temporary)
            flags = list(temporary.values())
        if not keys:
            return {}
        layout = MemoryLayoutDesc(list(layout_desc.shapes), list(layout_desc.dtypes))
        batch = self._batch(keys)
        if ordinary:
            rows, grants = self._core._reserve_default(
                keys,
                batch,
                size,
                layout,
                _ERRORS,
                _RustLeasedMemoryObj,
                self._pool,
                self._l1_manager_id,
            )
            if rows is None:
                return dict.fromkeys(completed, (L1Error.KEY_NOT_WRITABLE, None))
            if grants is not None:
                try:
                    self._pending = _PendingWrite(
                        keys, batch, rows.copy(), grants, completed
                    )
                except MemoryError:
                    self._core.finish_write_and_delete(
                        batch,
                        [
                            obj.handle if obj is not None else None
                            for _, obj in rows.values()
                        ],
                        "",
                    )
                    raise
            return rows
        retry = bool(self._staging) and any(
            tag in self._staging.get(key, {}) for key in keys
        )
        if retry:
            # Release the adapter's own reference before retrying allocation.
            # Exposed views and quarantined writers still retain their leases.
            self._core.reap_expired_writers(batch, tag)
            for key in keys:
                self._prune_staging(key, tag)
        outcomes = self._core.reserve_write(
            batch,
            size,
            flags,
            tag,
            allow_resident=allow_resident,
            layout=layout,
        )
        results: dict[ObjectKey, L1OperationResult] = {}
        successful = []
        try:
            for key, (code, handle) in zip(keys, outcomes, strict=True):
                if retry:
                    self._prune_staging(key, tag)
                if handle is None:
                    results[key] = (_ERRORS[code], None)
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
            not getattr(listener, "wants_key_batch", lambda _: True)(
                "on_l1_keys_reserved_write"
            )
            for listener in self._listeners
        )

    @l1_mgr_synchronized
    def reserve_write_batch(
        self, batch: "ObjectKeyBatch", layout_desc: MemoryLayoutDesc, tag: str
    ) -> RustTransferBatch:
        """Retain positional writers for transfer and completion."""
        self._expand_pending()
        pool = self._pool
        if pool is None:
            raise RuntimeError("Rust DRAM pool is closed")
        size = sum(
            shape.numel() * dtype.itemsize
            for shape, dtype in zip(layout_desc.shapes, layout_desc.dtypes, strict=True)
        )
        outcomes = self._core.reserve_write(
            batch,
            size,
            [False] * len(batch),
            tag,
            layout=layout_desc,
        )
        try:
            return RustTransferBatch(
                pool, [handle for _, handle in outcomes], self.l1_manager_id
            )
        except MemoryError:
            self._core.finish_write_and_delete(
                batch, [handle for _, handle in outcomes], tag
            )
            raise

    @l1_mgr_synchronized
    def finish_write_batch(
        self,
        batch: "ObjectKeyBatch",
        objects: RustTransferBatch,
        tag: str,
        commit: bool,
        extra_attributes: dict[str, object] | None,
    ) -> list[int]:
        """Commit or abort the exact writers held by the stream completion."""
        handles = objects.handles
        if commit:
            method = "on_l1_keys_write_finished"
            event = EventType.L1_WRITE_FINISHED
            observe = self._event_bus.has_subscribers(event) or any(
                getattr(listener, "wants_key_batch", lambda _: True)(method)
                for listener in self._listeners
            )
            resident = self._core.residents(batch) if observe else []
            codes = self._core.finish_write(batch, handles, tag)
            if observe:
                stored = {
                    _policy_key(batch[pos], extra_attributes): handle.used_size
                    for pos, handle in enumerate(handles)
                    if handle is not None
                    and codes[pos] == L1Error.SUCCESS.value
                    and resident[pos] is None
                }
                self._notify_sizes(method, event, stored)
            else:
                for listener in self._listeners:
                    getattr(listener, "on_native_key_count", lambda *_: None)(
                        method, codes.count(L1Error.SUCCESS.value)
                    )
            return codes
        codes = self._core.finish_write_and_delete(batch, handles, tag)
        for listener in self._listeners:
            getattr(listener, "on_native_key_count", lambda *_: None)(
                "on_l1_keys_deleted_by_manager", codes.count(L1Error.SUCCESS.value)
            )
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
        self._expand_pending()
        return [
            obj.handle
            if (obj := self._staging.get(key, {}).get(tag)) is not None
            else None
            for key in keys
        ]

    def _consume_staging(
        self, key: ObjectKey, tag: str, admitted: bool
    ) -> _RustLeasedMemoryObj:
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
        pending = self._pending
        if (
            pending is not None
            and not tag
            and not self._listeners
            and not self._event_bus.enabled
            and len(keys) == len(pending.keys)
            and all(map(is_, pending.keys, keys))
        ):
            # No other writer existed at reservation and competing mutations
            # expand this plan first. Still require exact grant/TTL validation.
            codes = self._core._finish_default(
                pending.batch,
                pending.grants,
                [key.identity for key in pending.keys] if self._return_victims else [],
            )
            if codes.count(_SUCCESS) == len(codes):
                self._pending = None
                return pending.completed
            self._expand_pending()
            for key, code in zip(keys, codes, strict=True):
                if code == _SUCCESS:
                    self._consume_staging(key, "", True)
            return dict(zip(keys, map(_ERRORS.__getitem__, codes), strict=True))
        if pending is None and not self._staging and not self._core.staging_bytes():
            # No generation, including packed reservations, can be completed.
            self._batch(keys)
            return dict.fromkeys(keys, L1Error.KEY_NOT_EXIST)
        keys = list(dict.fromkeys(keys))
        batch = self._batch(keys)
        # Check the current generation even if every attempt lost a race.
        writers = self._writers(keys, tag)
        resident = self._core.residents(batch)
        codes = self._core.finish_write(batch, writers, tag)
        if codes and codes.count(L1Error.KEY_NOT_EXIST.value) == len(codes):
            return dict.fromkeys(keys, L1Error.KEY_NOT_EXIST)
        results = dict(zip(keys, map(_ERRORS.__getitem__, codes), strict=True))
        stored = {}
        for key, old_size, code in zip(keys, resident, codes, strict=True):
            if code != _SUCCESS:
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
        self._reads.clear()
        self._expand_pending()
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
        return self._eviction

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
        if (
            self._pending is None
            and not self._staging
            and not self._listeners
            and not self._event_bus.has_subscribers(EventType.L1_KEYS_EVICTED)
        ):
            if self._core._evict_unobserved(ratio):
                self._reads.clear()
            return
        self._report_policy_evictions(self._core.evict_lru(ratio))

    def _report_policy_evictions(
        self, evicted: list[tuple[ObjectKeyIdentity, bool, int | None]]
    ) -> None:
        if evicted:
            self._reads.clear()
        self._expand_pending()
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
            plan = self._read_plan(keys)
            self._core.touch_policy_keys(
                plan.batch if plan is not None else self._batch(keys)
            )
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
            with self._batch_lock:
                self._batches.clear()
            self._pending = None
            self._reads.clear()
            self._recent.clear()
            self._staging.clear()
            self._quarantine.clear()
            self._pool = None
            with BaseL1Manager._gauge_lock:
                BaseL1Manager._gauge_targets.pop(self._l1_manager_id, None)


class PrototypeRustL1Manager(_NativeManager):
    """Keep the #53 constructor and count-based eviction over the production core."""

    _return_victims = True

    def __init__(
        self, memory_config: L1MemoryManagerConfig, *, hash_len: int = 32
    ) -> None:
        if hash_len <= 0:
            raise ValueError("hash_len must be positive")
        self._hash_len = hash_len
        # Match the original driver. Normal storage managers take both TTLs
        # from L1ManagerConfig instead.
        super().__init__(
            L1ManagerConfig(
                memory_config, read_ttl_seconds=315360000, write_ttl_seconds=315360000
            )
        )

    @l1_mgr_synchronized
    def evict(self, max_count: int) -> list[ObjectKey]:
        if max_count < 0:
            raise ValueError("max_count must be nonnegative")
        evicted = self._core._evict_count(max_count)
        self._report_policy_evictions(evicted)
        return [_policy_key(identity) for identity, _, _ in evicted]
