# SPDX-License-Identifier: Apache-2.0
"""Bridge the distributed storage manager to an opt-in Rust DRAM index."""

# Standard
from collections import OrderedDict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache, wraps
from itertools import repeat
from operator import is_
from threading import Condition, Lock, RLock, get_ident
from typing import TYPE_CHECKING, Any, cast, overload
import ctypes
import time
import weakref

# Third Party
import torch

# First Party
from lmcache.v1.common.frozen_dict import FrozenDict
from lmcache.v1.common.identity import ObjectKeyIdentity
from lmcache.v1.distributed.api import (
    L1BackendType,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.config import (
    DRAML1ManagerConfig,
    L1EvictionImplementation,
    L1ManagerConfig,
)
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
    _l1_quarantined_bytes_or_zero,
    _l1_staging_bytes_or_zero,
    _l1_usage_ratio_or_zero,
    l1_mgr_synchronized,
    next_l1_manager_id,
    validate_read_locks,
)
from lmcache.v1.distributed.rust_backend.api import HostMemoryBatch
from lmcache.v1.distributed.rust_backend.internal_api import (
    L1PolicyBoundary,
    L1PolicyEvent,
)
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    TensorMemoryObj,
    pinned_pool_segment_bytes,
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
        DramLease,
        NativeReadDeadline,
        ObjectKeyBatch,
        PackedReads,
        ReadOrder,
    )

_ERRORS = {error.value: error for error in L1Error}
_SUCCESS = L1Error.SUCCESS.value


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


def _cached_hash(key: ObjectKey) -> int:
    """Read the exact ObjectKey cache without forcing an instance dictionary."""
    value: int | None = getattr(key, "_hash_value", None)
    return hash(key) if value is None else value


def _policy_key(
    identity: ObjectKeyIdentity, extra_attributes: dict[str, object] | None = None
) -> ObjectKey:
    return ObjectKey(
        chunk_hash=identity.chunk_hash,
        model_name=identity.model_name,
        kv_rank=identity.kv_rank,
        object_group_id=identity.object_group_id,
        cache_salt=identity.cache_salt,
        # The native tags getter imports FrozenDict and builds a snapshot.
        # Let the public constructor create the private empty map once.
        tags=identity.tags if getattr(identity, "has_tags", True) else None,
        extra_attributes=extra_attributes,
    )


@dataclass(slots=True)
class _BatchPlan:
    """Batch encoding and optional hashes. Never owns request keys or leases."""

    anchor: weakref.ReferenceType[ObjectKey]
    identities: list[ObjectKeyIdentity]
    batch: "ObjectKeyBatch"
    write_order: "ReadOrder | None" = None


class _ReadEvent(Event):
    """Keep immutable identities, never leases. Key consumers still get lists."""

    def __init__(
        self, kind: EventType, batch: "ObjectKeyBatch", tag: str, codes: bytes = b""
    ) -> None:
        self.event_type = kind
        self._batch = batch
        self._tag = tag
        self._codes = codes
        self._metadata: dict[str, Any] | None = None
        self._hits = codes.count(_SUCCESS) if codes else len(batch)

    def key_count(self, field_name: str) -> int:
        if self._metadata is not None:
            return super().key_count(field_name)
        return (
            len(self._batch) - self._hits if field_name == "failed_keys" else self._hits
        )

    @property
    def metadata(self) -> dict[str, Any]:
        if self._metadata is not None:
            return self._metadata
        good: list[ObjectKey] = []
        bad: list[ObjectKey] = []
        for pos in range(len(self._batch)):
            ok = not self._codes or self._codes[pos] == _SUCCESS
            (good if ok else bad).append(_policy_key(self._batch[pos]))
        if self.event_type == EventType.SM_READ_PREFETCHED_FINISHED:
            self._metadata = {"succeeded_keys": good, "failed_keys": bad}
        else:
            self._metadata = {"l1_tag": self._tag, "keys": good}
        return self._metadata

    @metadata.setter
    def metadata(self, value: dict[str, Any]) -> None:
        self._metadata = value


class _PinnedPool:
    """Keep the pinned allocation registered while any buffer view exists."""

    def __init__(self, allocator: MixedMemoryAllocator, owner: int) -> None:
        self.owner = owner
        self.allocator = allocator
        self.ptr = self.allocator.buffer.data_ptr()
        self.view_lock = RLock()
        # Only immutable layout metadata. Never cache a buffer, address or lease.
        self._dense: tuple[torch.Size, torch.dtype, int, type[ctypes.Array]] | None = (
            None
        )
        # First Party
        from lmcache.v1.distributed._rust_core import ReadLease

        self.read_lease_type = ReadLease

    def exporter(self, handle: "DramLease") -> ctypes.Array:
        exporter = _leased_exporter_type(handle.extent).from_address(
            self.ptr + handle.offset
        )
        exporter.pool = self  # type: ignore[attr-defined]
        exporter.lease = handle  # type: ignore[attr-defined]
        return exporter

    def _inline_buffer(
        self, handle: "DramLease"
    ) -> tuple[torch.Size, torch.dtype, memoryview] | None:
        """Expose only the dense payload. The exporter retains the lease and pool."""
        layout = handle.layout
        if len(layout.shapes) != 1 or len(layout.dtypes) != 1:
            return None
        shape, dtype = layout.shapes[0], layout.dtypes[0]
        size = handle.used_size
        if (
            type(shape) is not torch.Size
            or type(dtype) is not torch.dtype
            or not size
            or size > handle.extent
            or size != shape.numel() * dtype.itemsize
        ):
            return None
        return shape, dtype, memoryview(self.exporter(handle)).cast("B")[:size]

    def _inline_batch(
        self, first: "DramLease", offsets: list[int]
    ) -> list[tuple[torch.Size, torch.dtype, memoryview]] | None:
        """Snapshot small, equal-layout rows without a ctypes exporter per lease."""
        size = first.used_size
        # Limit the extra copy. Larger transfers retain the leased buffer path.
        if size * len(offsets) > 4 * 1024 * 1024:
            return None
        dense = self._inline_buffer(first)
        if dense is None:
            return None
        shape, dtype, _ = dense
        data = memoryview(self.allocator.buffer.numpy()).cast("B")
        # Only copy the payload. No view of the pool or its padding may escape.
        return [
            (shape, dtype, memoryview(data[start : start + size].tobytes()))
            for start in offsets
        ]

    def _read_tensor(self, handle: "DramLease") -> torch.Tensor | None:
        # A pristine read has no mutable view state. Give the returned
        # storage its own lease instead of retaining Python metadata and
        # a cached raw tensor for every row until the entire batch exits.
        layout = handle.layout
        if len(layout.shapes) != 1 or len(layout.dtypes) != 1:
            return None
        shape, dtype = layout.shapes[0], layout.dtypes[0]
        size = handle.used_size
        dense = self._dense
        # The public descriptor contains mutable lists. Recheck both elements
        # and both sizes on every access, even if the descriptor is unchanged.
        if (
            dense is not None
            and shape is dense[0]
            and dtype is dense[1]
            and size == dense[2]
            and handle.extent == size
        ):
            exporter = dense[3].from_address(self.ptr + handle.offset)
            exporter.pool = self  # type: ignore[attr-defined]
            exporter.lease = handle  # type: ignore[attr-defined]
            tensor = torch.frombuffer(exporter, dtype=dtype)
            return tensor if len(shape) == 1 else tensor.view(shape)
        if size == 0 or size != shape.numel() * dtype.itemsize:
            return None
        if size == handle.extent and dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.uint8,
        ):
            if type(shape) is torch.Size and type(dtype) is torch.dtype:
                self._dense = (shape, dtype, size, _leased_exporter_type(size))
            tensor = torch.frombuffer(self.exporter(handle), dtype=dtype)
            return tensor if tensor.shape == shape else tensor.view(shape)
        # Keep the full allocation as backing storage, including padding.
        # Reinterpret the bytes just as TensorMemoryObj.tensor does.
        raw = torch.frombuffer(self.exporter(handle), dtype=torch.uint8)
        if size != handle.extent:
            raw = raw[:size]
        return raw.view(dtype).view(shape)

    def read_view(self, handle: "DramLease") -> "_RustLeasedMemoryObj":
        """Build the compatibility view on the first rich lease access."""
        return _RustLeasedMemoryObj(self, handle, self.owner)

    def __del__(self) -> None:
        self.allocator.close()


class _RustLeasedMemoryObj(TensorMemoryObj):
    """Retain a read or write lease and materialize views only on demand."""

    __slots__ = ("_pool", "handle", "_l1_manager_id")
    valid = True
    parent_allocator = None
    is_temporary = False

    def __init__(self, pool: _PinnedPool, handle: "DramLease", owner: int) -> None:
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
        return self._pool.exporter(self.handle)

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
        self, pool: _PinnedPool, handles: list["DramLease | None"], owner: int
    ) -> None:
        self._pool = pool
        self._handles = handles
        self._packed: PackedReads | None = None
        self._read_only = False
        self._owner = owner
        self._objects: dict[DramLease, MemoryObj] = {}

    @classmethod
    def from_reads(
        cls, pool: _PinnedPool, leases: "PackedReads", owner: int
    ) -> "RustTransferBatch":
        """Keep ordered reads native until a caller requests a handle."""
        batch = cls(pool, [], owner)
        batch._packed = leases
        batch._read_only = True
        return batch

    @property
    def handles(self) -> list["DramLease | None"]:
        """Return the original handles for stream-ordered completion."""
        if self._packed is not None:
            with self._pool.view_lock:
                if self._packed is not None:
                    self._handles = self._packed.handles()
                    self._packed = None
        return self._handles

    def __len__(self) -> int:
        packed = self._packed
        return len(packed) if packed is not None else len(self._handles)

    @overload
    def __getitem__(self, index: int) -> MemoryObj | None: ...

    @overload
    def __getitem__(self, index: slice) -> list[MemoryObj | None]: ...

    def __getitem__(
        self, index: int | slice
    ) -> MemoryObj | None | list[MemoryObj | None]:
        if isinstance(index, slice):
            return [self[pos] for pos in range(*index.indices(len(self)))]
        handle = self.handles[index]
        if handle is None:
            return None
        obj = self._objects.get(handle)
        if obj is None:
            if self._read_only:
                # Tensor-only consumers can use the original Step 7 fast path.
                # The lease defers metadata and retains its own pool reference.
                obj = self._pool.read_lease_type(handle, self._pool, self._pool.ptr)
            else:
                obj = _RustLeasedMemoryObj(self._pool, handle, self._owner)
            self._objects[handle] = obj
        return obj

    def host_regions(self) -> list[tuple[int, int, int] | None]:
        """Return transfer regions without constructing tensors or metadata."""
        # First Party
        from lmcache.v1.distributed._rust_core import _host_regions

        packed = self._packed
        if packed is not None:
            return packed.host_regions(self._pool.ptr)
        return _host_regions(self._handles, self._pool.ptr)

    def with_positions(
        self, count: int, positions: Iterable[int]
    ) -> "RustTransferBatch":
        """Map reserved handles to their positions in an object group's chunks."""
        handles: list[DramLease | None] = [None] * count
        for position, handle in zip(positions, self.handles, strict=True):
            handles[position] = handle
        # Both views must yield the same compatibility object for a given handle.
        batch = RustTransferBatch(self._pool, handles, self._owner)
        batch._objects = self._objects
        batch._read_only = self._read_only
        return batch

    def materialized_objects(self) -> Iterable[MemoryObj]:
        """Return compatibility objects used by a fallback transfer."""
        return self._objects.values()


class _ReadTurns:
    """Limit lock handoffs between readers without queuing writers here.

    Short calls can run back to back while the next reader wakes. When
    the time budget runs out, only the first waiter can start a turn.
    The manager's RLock still protects every operation, including callbacks.
    """

    def __init__(self) -> None:
        self._gate = RLock()
        self._waiting: deque[Condition] = deque()
        self._spare: Condition | None = None
        self.owner: int | None = None
        self._until = 0
        self.hot = False

    def __enter__(self) -> None:
        with self._gate:
            if self.owner is not None or (
                self._waiting and time.monotonic_ns() >= self._until
            ):
                # The last successful waiter has left its condition empty.
                # Reuse one under the gate without retaining worker threads.
                turn, self._spare = self._spare or Condition(self._gate), None
                self._waiting.append(turn)
                try:
                    while self.owner is not None or self._waiting[0] is not turn:
                        turn.wait()
                    # A reader that misses the window waits another queue
                    # rotation. Allow short follow-up calls to finish while
                    # bounding bypasses to 0.5 ms per turn.
                    budget = min(500_000, 4_400_000 // len(self._waiting))
                    self._until = time.monotonic_ns() + budget
                    self.owner = get_ident()
                    self._spare = turn
                finally:
                    self._waiting.remove(turn)
                    if self.owner is None and self._waiting:
                        self._waiting[0].notify()
            else:
                self.owner = get_ident()

    def __exit__(self, *exc: object) -> None:
        with self._gate:
            self.owner = None
            if self._waiting:
                self._waiting[0].notify()


def _queue_read(func):
    @wraps(func)
    def wrapper(self: "RustDramL1Manager", *args, **kwargs):
        # A listener might own the manager lock while an admitted reader
        # waits for it. Never queue a nested call behind that reader.
        turns = self._read_turns
        if not turns.hot or self._owns_lock() or turns.owner == get_ident():
            return func(self, *args, **kwargs)
        with turns:
            return func(self, *args, **kwargs)

    return wrapper


class RustDramL1Manager(L1ManagerInterface, L1PolicyBoundary):
    """Use the Rust state machine with the existing Python L1 interface.

    Only staging buffers need a Python table for write completion and pin
    tracking. Resident keys, locks, and allocation leases live in Rust.
    """

    def __init__(self, config: L1ManagerConfig) -> None:
        """Create a private host pool and hand its allocation geometry to Rust."""
        if isinstance(config, DRAML1ManagerConfig):
            config.validate_implementation()
        memory = config.memory_config
        if config.gds_l1_config is not None or memory.devdax_path:
            raise ValueError("Rust DRAM requires a DRAM pool")
        if memory.use_lazy or memory.shm_name or memory.use_hugepages or memory.mlock:
            raise ValueError(
                "Rust DRAM needs a fixed private pool without hugepages or mlock"
            )

        # The extension is optional on the default Python path.
        try:
            # First Party
            from lmcache.v1.distributed._rust_core import (
                LeaseLayout,
                ObjectKeyBatch,
                ReadLease,
                ReadOrder,
                RustDramL1,
                WriterBatch,
                _ReadResult,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Rust DRAM requires an LMCache build with LMCACHE_BUILD_RUST_CORE=1"
            ) from exc

        size, alignment = memory.size_in_bytes, memory.align_bytes
        self._config = config
        self._l1_manager_id = next_l1_manager_id()
        # The native lease implements the TensorMemoryObj contract, delegating
        # tensor operations to a per-lease view on first access.
        TensorMemoryObj.register(ReadLease)
        TensorMemoryObj.register(_ReadResult)
        self._read_lease = ReadLease
        self._read_order = ReadOrder
        self._recent: tuple[ObjectKeyBatch, ReadOrder] | None = None
        self._lease_layout = LeaseLayout
        self._writer_batch = WriterBatch
        # Keep independent snapshots for interleaved reservations. Each
        # key is already held by staging. The token only selects a candidate.
        self._pending: dict[
            int,
            tuple[str, list[ObjectKey], WriterBatch, ObjectKeyBatch, ReadOrder | None],
        ] = {}
        self._batch_type = ObjectKeyBatch
        self._batch_lock = Lock()
        self._batches: OrderedDict[int, _BatchPlan] = OrderedDict()
        self._core = RustDramL1(
            size,
            alignment,
            config.write_ttl_seconds * 1000,
            config.read_ttl_seconds * 1000,
            external=True,
            segment=pinned_pool_segment_bytes(size),
            eviction=self.eviction_implementation,
        )
        self._pool: _PinnedPool | None = _PinnedPool(
            MixedMemoryAllocator(size, align_bytes=alignment), self._l1_manager_id
        )
        self._lock = RLock()
        # Fall back to plain synchronization without an ownership probe.
        self._owns_lock = getattr(self._lock, "_is_owned", lambda: True)
        self._read_turns = _ReadTurns()
        self._listeners: list[L1ManagerListener] = []
        self._event_bus = get_event_bus()
        self._staging: dict[str, dict[ObjectKey, _RustLeasedMemoryObj]] = {}
        self._quarantine: list[MemoryObj] = []
        _register_gauges(self)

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

    def single_owner_keys(
        self, keys: list[ObjectKey], owners: dict[ObjectKey, int] | None
    ) -> list[ObjectKey] | None:
        """Return an independent snapshot only for an exact ordered owner map."""
        if type(keys) is list and type(owners) is dict and len(owners) == len(keys):
            unique = list(owners)
            owner_id = self.l1_manager_id
            if self._batch_type._same_identities(keys, unique, ObjectKey) and all(
                owner is owner_id for owner in owners.values()
            ):
                return unique
        return None

    def batch_from_keys(self, keys: list[ObjectKey]) -> "ObjectKeyBatch":
        """Map compatibility keys to positions in a native request capture."""
        return self._batch(keys)

    def _batch(self, keys: Iterable[ObjectKey]) -> "ObjectKeyBatch":
        if type(keys) is list and keys and type(keys[0]) is ObjectKey:
            token = id(keys[0].identity)
            with self._batch_lock:
                plan = self._batches.get(token)
                if plan is not None and plan.batch._matches_read_keys(keys):
                    self._batches.move_to_end(token)
                    return plan.batch
        identities = [key.identity for key in keys]
        # Cache immutable encoding only. Never retain request attributes,
        # live grants or lookup results. A caller can reorder its list.
        token = id(identities[0]) if identities else 0
        # batch_from_keys and is_key_evictable can run outside self._lock.
        with self._batch_lock:
            cached = self._batches.get(token)
            if cached is not None:
                batch = cached.batch
                # Keep the anchor alive during comparison so the weakref
                # callback cannot clear a matching prefix mid-iteration.
                live = cached.anchor()
                if live is not None and batch._same_identities(
                    cached.identities, identities
                ):
                    self._batches.move_to_end(token)
                    return batch
        packed = self._shared_hashes(identities) if identities else None
        if packed is not None:
            hashes, cacheable = packed
            first = identities[0]
            batch = self._batch_type(
                hashes,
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
                and cacheable
            ):
                # Anchor reuse to the first request key, never to an identity
                # held by this cache. Drop the entire identity list when that
                # key dies. The callback touches no lock or other cache entry.
                anchor = weakref.ref(keys[0], lambda _: identities.clear())
                with self._batch_lock:
                    if self._pool is None:
                        return batch
                    self._batches[token] = _BatchPlan(anchor, identities, batch)
                    self._batches.move_to_end(token)
                    if len(self._batches) > 32:
                        self._batches.popitem(last=False)
            return batch
        return self._batch_type.from_identities(identities)

    @staticmethod
    def _shared_hashes(
        identities: list[ObjectKeyIdentity],
    ) -> tuple[list[bytes], bool] | None:
        """Collect hashes and cache eligibility while checking the shared context."""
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
        hashes = []
        cacheable = True
        for identity in identities:
            if (
                type(identity) is not ObjectKeyIdentity
                or identity.model_name is not model
                or identity.kv_rank is not rank
                or identity.object_group_id is not group
                or identity.cache_salt is not salt
            ):
                return None
            digest = identity.chunk_hash
            hashes.append(digest)
            if type(digest) is not bytes:
                cacheable = False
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
        return hashes, cacheable

    def _memory_obj(self, handle: "DramLease") -> _RustLeasedMemoryObj:
        if self._pool is None:
            raise RuntimeError("Rust DRAM pool is closed")
        return _RustLeasedMemoryObj(self._pool, handle, self.l1_manager_id)

    def _read_results(
        self,
        keys: list[ObjectKey],
        codes: Iterable[int],
        handles: Iterable["DramLease | None"],
    ) -> dict[ObjectKey, L1OperationResult]:
        pool = self._pool
        if pool is None:
            return dict.fromkeys(keys, (L1Error.KEY_NOT_EXIST, None))
        wrap = self._read_lease
        base = pool.ptr
        return {
            key: (
                _ERRORS[code],
                wrap(handle, pool, base) if handle is not None else None,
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
        """Lock and track hits, returning positions without creating tensor leases."""
        count = validate_read_locks(read_locks)
        batch = self._batch(keys)

        def notify(hits: list[int]) -> None:
            self._report_read_reserved(
                keys.copy() if len(hits) == len(keys) else [keys[i] for i in hits]
            )

        return self._core.reserve_prefetch_hits(batch, count, notify)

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
            not _wants_keys(listener, method)
            for listener in self._listeners
            for method in (
                "on_l1_keys_reserved_read",
                "on_l1_keys_read_finished",
                "on_l1_keys_accessed",
            )
        )

    @l1_mgr_synchronized
    def _can_read_inline(self) -> bool:
        # Inline read events retain the identity batch for key consumers.
        return not self._event_bus.has_subscribers(
            EventType.L1_KEYS_ACCESSED
        ) and not any(
            _wants_keys(listener, method)
            for listener in self._listeners
            for method in (
                "on_l1_keys_reserved_read",
                "on_l1_keys_read_finished",
                "on_l1_keys_accessed",
            )
        )

    @l1_mgr_synchronized
    def _inline_event(self, batch: "ObjectKeyBatch", codes: bytes = b"") -> None:
        kind = EventType.L1_READ_FINISHED if codes else EventType.L1_READ_RESERVED
        method = "on_l1_keys_read_finished" if codes else "on_l1_keys_reserved_read"
        event = _ReadEvent(kind, batch, self.config.tag, codes)
        count = event.key_count("keys")
        if count:
            for listener in self._listeners:
                if _wants_keys(listener, method):
                    getattr(listener, method)(event.metadata["keys"])
                else:
                    _count_keys(listener, method, count)
            self._event_bus.publish(event)
        if codes:
            self._event_bus.publish(
                _ReadEvent(
                    EventType.SM_READ_PREFETCHED_FINISHED, batch, self.config.tag, codes
                )
            )

    @l1_mgr_synchronized
    def _finish_inline(
        self, batch: "ObjectKeyBatch", deadline: "NativeReadDeadline"
    ) -> None:
        if len(batch):
            codes, removed = self._core.finish_read_arrays(batch, 1, deadline)
            self._inline_event(batch, bytes(codes))
            if removed:
                self._report_deleted(
                    {_policy_key(batch[pos]): size for pos, size in removed}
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
        native_deadline: "NativeReadDeadline",
    ) -> list[MemoryObj] | None:
        """Return independent leases in request order for list consumers."""
        pool = self._pool
        if pool is None or time.monotonic() >= deadline:
            return None
        return self._core._ordered_views(batch, pool, pool.ptr, native_deadline)

    def _read_transfer_batch(
        self,
        batch: "ObjectKeyBatch",
        deadline: float,
        native_deadline: "NativeReadDeadline",
    ) -> RustTransferBatch | None:
        if time.monotonic() >= deadline:
            return None
        pool = self._pool
        if pool is None:
            return None
        leases = self._core.packed_reads(batch, native_deadline)
        if leases is None:
            return None
        return RustTransferBatch.from_reads(pool, leases, self.l1_manager_id)

    def finish_native_read(
        self,
        batch: "ObjectKeyBatch",
        deadline: float,
        native_deadline: "NativeReadDeadline",
    ) -> None:
        if not len(batch) or time.monotonic() >= deadline:
            return
        codes, removed = self._core.finish_read_arrays(batch, 1, native_deadline)
        with self._lock:
            method, event = "on_l1_keys_read_finished", EventType.L1_READ_FINISHED
            if self._event_bus.has_subscribers(event) or any(
                _wants_keys(listener, method) for listener in self._listeners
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
                    _count_keys(listener, method, codes.count(_SUCCESS))
            if removed:
                self._report_deleted(
                    {_policy_key(batch[pos]): size for pos, size in removed}
                )

    def _read_leases(
        self, keys: list[ObjectKey], count: int | None
    ) -> dict[ObjectKey, L1OperationResult]:
        # Keep the original key objects in position while native lookup
        # releases the GIL. Callers may mutate their input list.
        snapshot = list(keys)
        batch = self._batch(snapshot)
        pool = self._pool
        if pool is None:
            return dict.fromkeys(snapshot, (L1Error.KEY_NOT_EXIST, None))
        # The batch cache already compared the entire sequence. A new
        # order, a dead anchor or an ineligible identity gets a new batch.
        order = None
        if count is not None:
            # A planned reservation predicts short calls. Cold lookups can
            # release the GIL for longer, where a second queue only adds
            # delay. This hint never selects keys or skips the manager lock.
            planned = batch._has_read_plan()
            self._read_turns.hot = planned
            if (
                snapshot
                and len(snapshot) <= 2048
                and type(snapshot[0]) is ObjectKey
                and not planned
            ):
                with self._batch_lock:
                    cached = self._batches.get(id(snapshot[0].identity))
                if cached is not None and cached.batch is batch:
                    order = self._read_order(len(snapshot))
                    self._recent = (batch, order)
        elif self._recent is not None and self._recent[0] is batch:
            order = self._recent[1]
        return self._core.read_results(
            batch, snapshot, ObjectKey, _ERRORS, pool, pool.ptr, count, order
        )

    @_queue_read
    @l1_mgr_synchronized
    def reserve_read(
        self, keys: list[ObjectKey], read_locks: int = 1
    ) -> dict[ObjectKey, L1OperationResult]:
        results = self._read_leases(keys, validate_read_locks(read_locks))
        if self._listeners or self._event_bus.enabled:
            self._report_read_reserved(
                [key for key, (_, obj) in results.items() if obj is not None]
            )
        return results

    @_queue_read
    @l1_mgr_synchronized
    def unsafe_read(self, keys: list[ObjectKey]) -> dict[ObjectKey, L1OperationResult]:
        return self._read_leases(keys, None)

    @l1_mgr_synchronized
    def read_locked_views(self, keys: list[ObjectKey]) -> list[MemoryObj] | None:
        """Return ordered views when every key holds a live read lock."""
        pool = self._pool
        if pool is None:
            return None
        return self._core._ordered_views(self._batch(keys), pool, pool.ptr)

    @_queue_read
    @l1_mgr_synchronized
    def finish_read(
        self, keys: list[ObjectKey], read_locks: int = 1
    ) -> dict[ObjectKey, L1Error]:
        keys = list(keys)
        prepared = None
        cached = None
        if keys and type(keys[0]) is ObjectKey:
            with self._batch_lock:
                cached = self._batches.get(id(keys[0].identity))
            if cached is not None:
                candidate = cached.batch
                if candidate._has_read_plan():
                    prepared = candidate._matched_success(keys, L1Error.SUCCESS)
        batch = (
            cached.batch
            if prepared is not None and cached is not None
            else self._batch(keys)
        )
        codes, removed = self._core._release_public(
            batch, validate_read_locks(read_locks)
        )
        all_released = codes.count(_SUCCESS) == len(keys)
        if all_released:
            if (
                prepared is None
                and self._recent is not None
                and self._recent[0] is batch
            ):
                prepared = self._recent[1].success(keys, ObjectKey, L1Error.SUCCESS)
            results = (
                prepared
                if prepared is not None
                else batch._success_rows(keys, L1Error.SUCCESS, ObjectKey)
            )
            if results is None:
                results = dict.fromkeys(keys, L1Error.SUCCESS)
        else:
            results = dict(zip(keys, map(_ERRORS.__getitem__, codes), strict=True))
        if self._listeners or self._event_bus.enabled:
            successful = (
                list(results)
                if all_released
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

    def _discard(self, obj: MemoryObj) -> None:
        if obj.is_pinned:
            self._quarantine.append(obj)

    def _prune_staging(self, key: ObjectKey, tag: str | None = None) -> None:
        tags = tuple(self._staging) if tag is None else (tag,)
        for name in tags:
            writers = self._staging.get(name)
            if writers is None:
                continue
            obj = writers.get(key)
            if obj is not None and not obj.handle.writer_is_active():
                self._pending.clear()
                self._discard(writers.pop(key))
            if not writers:
                del self._staging[name]

    def _prune_retries(self, keys: list[ObjectKey], tag: str) -> None:
        # With the manager lock held, a tag whose writers are all active
        # has nothing to discard. Bound the scan for a small retry against
        # a large tag. Any revoked grant takes the per-key quarantine path.
        writers = self._staging.get(tag)
        if (
            writers
            and type(tag) is str
            and len(writers) <= min(2048, len(keys) * 2)
            and self._batch_type._same_identities(keys, keys, ObjectKey)
            and self._writer_batch._all_active(list(writers.values()))
        ):
            return
        for key in keys:
            self._prune_staging(key, tag)

    def _has_writer(self, key: ObjectKey) -> bool:
        return any(key in writers for writers in self._staging.values())

    def _write_plan(
        self, keys: list[ObjectKey]
    ) -> tuple[list[ObjectKey], "ObjectKeyBatch", "ReadOrder"] | None:
        """Reuse only the encoding and hashes of a validated distinct batch."""
        if type(keys) is not list or not keys or type(keys[0]) is not ObjectKey:
            return None
        token = id(keys[0].identity)
        with self._batch_lock:
            plan = self._batches.get(token)
        if (
            plan is None
            or plan.write_order is None
            or len(plan.identities) != len(keys)
        ):
            return None
        # Snapshot before validating. Never associate a cached hash with a
        # reordered key, a subclass, or a replacement identity.
        snapshot = keys.copy()
        if not self._batch_type._same_identities(snapshot, snapshot, ObjectKey):
            return None
        anchor = plan.anchor()
        if anchor is None or not self._batch_type._same_identities(
            plan.identities, [key.identity for key in snapshot]
        ):
            return None
        return snapshot, plan.batch, plan.write_order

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
        reused = self._write_plan(keys) if type(is_temporary) is list else None
        temporary = None
        if reused is not None:
            keys, batch, order = reused
            flags = is_temporary.copy()
        else:
            # Keep the last flag and the first key for duplicate requests.
            order = self._read_order(len(keys))
            temporary = (
                order._write_flags(keys, is_temporary, ObjectKey)
                if type(keys) is list and type(is_temporary) is list
                else None
            )
            if temporary is None:
                order = None
                temporary = dict(zip(keys, is_temporary, strict=True))
            keys = list(temporary)
            flags = list(temporary.values())
        size = sum(
            shape.numel() * dtype.itemsize
            for shape, dtype in zip(layout_desc.shapes, layout_desc.dtypes, strict=True)
        )
        if not keys:
            return {}
        layout = self._lease_layout(
            MemoryLayoutDesc, layout_desc.shapes, layout_desc.dtypes
        )
        if reused is None:
            batch = self._batch(keys)
        prior = self._staging.get(tag)
        retry = prior is not None and (
            order._overlaps(keys, prior)
            if order is not None
            else any(key in prior for key in keys)
        )
        if retry:
            self._pending.clear()
            # Release the adapter's own reference before retrying allocation.
            # Exposed views and quarantined writers still retain their leases.
            self._core.reap_expired_writers(batch, tag)
            self._prune_retries(keys, tag)
        snapshot = None
        if (
            not retry
            and type(tag) is str
            and len(keys) <= 2048
            and type(keys[0]) is ObjectKey
        ):
            with self._batch_lock:
                plan = self._batches.get(id(keys[0].identity))
            if plan is not None and plan.batch is batch:
                # Only the native flag builder guarantees an exact,
                # deduplicated key order. Never cache flags or leases.
                if order is not None and plan.write_order is None:
                    plan.write_order = order
                snapshot = self._writer_batch()
        codes, objects = self._core.reserve_writer_leases(
            batch,
            size,
            flags,
            tag,
            allow_resident,
            layout,
            self._pool,
            self._pool.ptr,
            snapshot,
        )
        if not objects:
            # The native bridge encodes uniform rejection as one status.
            if retry:
                self._prune_retries(keys, tag)
            failure = (_ERRORS[codes[0]], None)
            if temporary is None and order is not None:
                rejected = order.success(keys, ObjectKey, failure)
                if rejected is not None:
                    return rejected
            return dict.fromkeys(temporary if temporary is not None else keys, failure)
        results: dict[ObjectKey, L1OperationResult] = {}
        successful = []
        try:
            if retry:
                self._prune_retries(keys, tag)
            if codes.count(_SUCCESS) == len(keys) and not any(flags):
                rows = self._writer_batch._writer_rows(
                    keys, objects, L1Error.SUCCESS, ObjectKey
                )
                if rows is None:
                    results = dict(
                        zip(keys, zip(repeat(L1Error.SUCCESS), objects), strict=True)
                    )
                    successful = keys
                    self._staging.setdefault(tag, {}).update(
                        zip(keys, objects, strict=True)
                    )
                else:
                    results, staged = rows
                    successful = keys
                    writers = self._staging.setdefault(tag, staged)
                    if writers is not staged:
                        writers.update(staged)
                if snapshot is not None:
                    if len(self._pending) >= 16:
                        self._pending.pop(next(iter(self._pending)))
                    self._pending[id(keys[0])] = (
                        tag,
                        keys.copy(),
                        snapshot,
                        batch,
                        order,
                    )
            else:
                for key, code, obj, flag in zip(
                    keys, codes, objects, flags, strict=True
                ):
                    if obj is None:
                        results[key] = (_ERRORS[code], None)
                        continue
                    if flag:
                        obj.is_temporary = True
                    successful.append(key)
                    self._staging.setdefault(tag, {})[key] = obj
                    results[key] = (L1Error.SUCCESS, obj)
        except Exception:
            handles = [obj.handle if obj is not None else None for obj in objects]
            self._core.finish_write_and_delete(batch, handles, tag)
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
            not _wants_keys(listener, "on_l1_keys_reserved_write")
            for listener in self._listeners
        )

    @l1_mgr_synchronized
    def reserve_write_batch(
        self, batch: "ObjectKeyBatch", layout_desc: MemoryLayoutDesc, tag: str
    ) -> list[_RustLeasedMemoryObj | None]:
        writers = self._reserve_transfer_batch(batch, layout_desc, tag)
        try:
            return [
                self._memory_obj(handle) if handle is not None else None
                for handle in writers.handles
            ]
        except Exception:
            self._core.finish_write_and_delete(batch, writers.handles, tag)
            raise

    @l1_mgr_synchronized
    def _reserve_transfer_batch(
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
        _, handles = self._core.reserve_writer_arrays(
            batch,
            size,
            [False] * len(batch),
            tag,
            False,
            self._lease_layout(
                MemoryLayoutDesc, layout_desc.shapes, layout_desc.dtypes
            ),
        )
        try:
            return RustTransferBatch(pool, handles, self.l1_manager_id)
        except Exception:
            self._core.finish_write_and_delete(batch, handles, tag)
            raise

    @l1_mgr_synchronized
    def finish_write_batch(
        self,
        batch: "ObjectKeyBatch",
        objects: list[_RustLeasedMemoryObj | None],
        tag: str,
        commit: bool,
        extra_attributes: dict[str, object] | None,
    ) -> list[int]:
        return self._finish_transfer_batch(
            batch, objects, tag, commit, extra_attributes
        )

    @l1_mgr_synchronized
    def _finish_transfer_batch(
        self,
        batch: "ObjectKeyBatch",
        objects: RustTransferBatch | list[_RustLeasedMemoryObj | None],
        tag: str,
        commit: bool,
        extra_attributes: dict[str, object] | None,
    ) -> list[int]:
        """Commit or abort the exact writers held by the stream completion."""
        handles = (
            objects.handles
            if isinstance(objects, RustTransferBatch)
            else [obj.handle if obj is not None else None for obj in objects]
        )
        if commit:
            method = "on_l1_keys_write_finished"
            event = EventType.L1_WRITE_FINISHED
            observe = self._event_bus.has_subscribers(event) or any(
                _wants_keys(listener, method) for listener in self._listeners
            )
            codes, conflicts = self._core.publish_writers(batch, handles, tag)
            lost = set(conflicts)
            for pos in conflicts:
                obj = objects[pos]
                if obj is not None:
                    self._discard(obj)
            if observe:
                stored = {
                    _policy_key(batch[pos], extra_attributes): handle.used_size
                    for pos, handle in enumerate(handles)
                    if handle is not None
                    and codes[pos] == L1Error.SUCCESS.value
                    and pos not in lost
                }
                self._notify_sizes(method, event, stored)
            else:
                for listener in self._listeners:
                    _count_keys(
                        listener, method, codes.count(L1Error.SUCCESS.value) - len(lost)
                    )
            return codes
        codes = self._core.finish_write_and_delete(batch, handles, tag)
        for listener in self._listeners:
            _count_keys(
                listener,
                "on_l1_keys_deleted_by_manager",
                codes.count(L1Error.SUCCESS.value),
            )
        views = (
            objects.materialized_objects()
            if isinstance(objects, RustTransferBatch)
            else objects
        )
        for obj in views:
            if obj is not None:
                self._discard(obj)
        return codes

    @l1_mgr_synchronized
    def quarantine_batch(self, objects: Sequence[MemoryObj | None]) -> None:
        """Keep every possibly in-flight allocation alive until shutdown."""
        for index in range(len(objects)):
            obj = objects[index]
            if obj is not None:
                self._quarantine.append(obj)

    def _writers(self, keys: list[ObjectKey], tag: str) -> list["DramLease | None"]:
        writers = self._staging.get(tag)
        if not writers:
            return [None] * len(keys)
        return [
            obj.handle if (obj := writers.get(key)) is not None else None
            for key in keys
        ]

    def _consume_staging(
        self, key: ObjectKey, tag: str, admitted: bool
    ) -> _RustLeasedMemoryObj:
        writers = self._staging[tag]
        self._pending.clear()
        obj = writers.pop(key)
        if not writers:
            del self._staging[tag]
        if not admitted:
            self._discard(obj)
        return obj

    @l1_mgr_synchronized
    def finish_write(
        self, keys: list[ObjectKey], tag: str = ""
    ) -> dict[ObjectKey, L1Error]:
        writers = self._staging.get(tag)
        if writers is None and type(tag) is str and tag.isascii():
            # A rejected reservation is commonly followed by finish_write.
            # Validate the deduplicated input as usual. A packed transfer
            # can own a native grant even when Python has no writer.
            if self._core._staging_empty():
                reused = self._write_plan(keys)
                if reused is not None:
                    snapshot, _, plan = reused
                    result = plan.success(snapshot, ObjectKey, L1Error.KEY_NOT_EXIST)
                    if result is not None:
                        return result
            missing = (
                self._read_order(0).success(keys, ObjectKey, L1Error.KEY_NOT_EXIST)
                if type(keys) is list
                else None
            )
            if missing is None:
                missing = dict.fromkeys(keys, L1Error.KEY_NOT_EXIST)
            keys = list(missing)
            batch = self._batch(keys)
            if self._core._staging_empty():
                return missing
            codes, _ = self._core.publish_writer_leases(batch, [None] * len(keys), tag)
            return dict(zip(keys, map(_ERRORS.__getitem__, codes), strict=True))
        # Compare every key against the private, deduplicated reservation
        # order. Never use the snapshot for a reordered or partial commit.
        pending = (
            self._pending.pop(id(keys[0]), None)
            if type(keys) is list and keys
            else None
        )
        distinct = None
        order = None
        leases: list[_RustLeasedMemoryObj | None]
        if (
            pending is not None
            and type(tag) is str
            and tag == pending[0]
            and writers is not None
            and len(writers) >= len(keys)
            and self._batch_type._same_identities(keys, pending[1], ObjectKey)
        ):
            keys = pending[1]
            order = pending[4]
            whole = len(writers) == len(keys)
            if not whole:
                distinct = (
                    order.success(keys, ObjectKey, L1Error.SUCCESS)
                    if order is not None
                    else dict.fromkeys(keys, L1Error.SUCCESS)
                )
            leases = list(writers.values()) if whole and self._listeners else []
            codes, conflicts = self._core._publish_batch(pending[3], pending[2], tag)
        else:
            # A partial, reordered or rebuilt request can consume rows
            # from several snapshots. Retire them before publishing.
            self._pending.clear()
            whole = (
                writers is not None
                and len(keys) == len(writers)
                and (
                    self._batch_type._same_identities(keys, list(writers))
                    if type(keys) is list
                    else all(map(is_, keys, writers))
                )
            )
            if whole and writers is not None:
                leases = list(writers.values())
            else:
                distinct = dict.fromkeys(keys, L1Error.SUCCESS)
                keys = list(distinct)
                leases = list(map((writers or {}).get, keys))
            codes, conflicts = self._core.publish_writer_leases(
                self._batch(keys), leases, tag
            )
        # Matching every distinct key to a successful writer consumes this
        # entire tag, even if the caller rebuilt or reordered the input.
        # Listeners need current keys, while event subscribers also need sizes.
        if (
            writers is not None
            and len(keys) == len(writers)
            and not conflicts
            and codes.count(_SUCCESS) == len(keys)
            and not self._event_bus.enabled
        ):
            del self._staging[tag]
            results = dict.fromkeys(writers if whole else keys, L1Error.SUCCESS)
            if self._listeners:
                stored_keys = [
                    key
                    for key, obj in zip(keys, leases, strict=True)
                    if obj is not None and not obj.is_temporary
                ]
                self._notify("on_l1_keys_write_finished", None, stored_keys)
            return results
        observe = self._listeners or self._event_bus.enabled
        # Concurrent reservations can share a tag but own disjoint keys.
        # The native publication checked every generation and performed
        # admission and LRU updates. If every row won, reuse the private
        # deduplication map and retire just these keys. Other writers stay
        # live. Mixed outcomes and observable writes take the usual path.
        if (
            not observe
            and distinct is not None
            and writers is not None
            and len(keys) < len(writers)
            and not conflicts
            and codes.count(_SUCCESS) == len(keys)
            and type(tag) is str
            and self._batch_type._same_identities(keys, keys, ObjectKey)
        ):
            if order is not None:
                order._retire(keys, writers)
            else:
                for key in keys:
                    del writers[key]
            return distinct
        results = dict(zip(keys, map(_ERRORS.__getitem__, codes), strict=True))
        stored = {}
        lost = set(conflicts)
        for position, (key, code) in enumerate(zip(keys, codes, strict=True)):
            if code != _SUCCESS:
                continue
            admitted = position not in lost
            obj = self._consume_staging(key, tag, admitted)
            if observe and admitted and not obj.is_temporary:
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
                if old_size is None and not self._has_writer(key):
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
            if old_size is None and not self._has_writer(key):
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
        if isinstance(self._config, DRAML1ManagerConfig):
            return self._config.eviction_implementation
        return "python"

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
        if not self._staging and not self._listeners and not self._event_bus.enabled:
            self._core.evict_lru(ratio, report=False)
            return
        evicted = self._core.evict_lru(ratio)
        # A concurrent writer on an unrelated key does not require a Python
        # victim list. Check grants after eviction so that revoked writers
        # still take the reconciliation path, even without listeners.
        if (
            not self._listeners
            and not self._event_bus.enabled
            and all(
                self._writer_batch._all_active(list(writers.values()))
                for writers in self._staging.values()
            )
        ):
            return
        self._report_policy_evictions(evicted)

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

    @_queue_read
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
            with self._batch_lock:
                self._batches.clear()
                self._pool = None
            self._pending.clear()
            self._recent = None
            self._staging.clear()
            self._quarantine.clear()
            _unregister_gauges(self._l1_manager_id)


def _register_gauges(manager: "RustDramL1Manager") -> None:
    """Include an open L1 manager in the process-wide gauges."""
    with BaseL1Manager._gauge_lock:
        BaseL1Manager._gauge_targets[manager.l1_manager_id] = cast(
            BaseL1Manager, manager
        )
        if not BaseL1Manager._gauge_registered:
            BaseL1Manager._gauge_registered = True
            register_gauge(
                "lmcache.l1_manager",
                "lmcache_mp.l1_memory_usage_bytes",
                "Bytes currently held in L1 cache",
                lambda: BaseL1Manager._observations(lambda m: m.get_memory_usage()[0]),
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
            register_gauge(
                "lmcache.l1_manager",
                "lmcache_mp.l1_quarantined_bytes",
                (
                    "Bytes held by quarantined L1 staging objects withheld "
                    "from the allocator until close"
                ),
                lambda: BaseL1Manager._observations(_l1_quarantined_bytes_or_zero),
            )


def _unregister_gauges(manager_id: int) -> None:
    """Remove a closed L1 manager from the process-wide gauges."""
    with BaseL1Manager._gauge_lock:
        BaseL1Manager._gauge_targets.pop(manager_id, None)


def _wants_keys(listener: L1ManagerListener, method: str) -> bool:
    wants = getattr(listener, "wants_key_batch", None)
    return True if wants is None else bool(wants(method))


def _count_keys(listener: L1ManagerListener, method: str, count: int) -> None:
    callback = getattr(listener, "on_native_key_count", None)
    if callback is not None:
        callback(method, count)
