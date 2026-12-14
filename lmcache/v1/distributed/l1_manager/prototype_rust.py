# SPDX-License-Identifier: Apache-2.0
"""Benchmark L1 binding to ApostaC's original, separately installed Rust index."""

# Standard
from array import array
from collections import OrderedDict
from collections.abc import Callable
from importlib import import_module
from operator import is_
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
from lmcache.v1.distributed.l1_manager._rust_arena import Arena, Layout, Slice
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


_Group = tuple[int, int, bytes, list[ObjectKey]]


class _Plan:
    """Bounded, identity-checked packing and result templates for repeated keys.

    There is no cached index decision. Each operation runs in Rust. Only
    identical successful reads at the same eviction generation can reuse
    buffer bindings. Never expose a mutable template to the caller.
    """

    def __init__(self, group: _Group) -> None:
        self.group = group
        self.read: dict[ObjectKey, L1OperationResult] = {}
        self.handles = b""
        self.epoch = -1
        self.completed: dict[ObjectKey, L1Error] = {}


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
        self._arena = None
        # Lazy pools expand incrementally. Keep their existing allocation path.
        if (
            not memory_config.use_lazy
            and memory_config.size_in_bytes > 0
            and memory_config.align_bytes > 0
            and memory_config.align_bytes & (memory_config.align_bytes - 1) == 0
            and memory_config.size_in_bytes % memory_config.align_bytes == 0
            and hasattr(import_module("lmcache_l1_index_rs"), "_Arena")
        ):
            try:
                self._arena = Arena(
                    self._pool,
                    hash_len,
                    memory_config.size_in_bytes,
                    memory_config.align_bytes,
                )
                self._index = cast(_Index, self._arena.native.index)
            except Exception:
                self._pool.close()
                raise
        self._plans: OrderedDict[int, _Plan] = OrderedDict()
        self._epoch = 0
        self._lock = RLock()
        # A shared lock excludes external pin acquisition while a batch of
        # slots is retired. The fallback path owns no slices.
        self._retirement = self._arena.lock if self._arena else self._lock
        self._listeners: list[L1ManagerListener] = []
        self._event_bus = get_event_bus()
        self._buffers: dict[int, MemoryObj] = {}
        self._fallback_keys: dict[int, ObjectKey] = {}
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

    def _batches(self, keys: list[ObjectKey]) -> list[_Group]:
        """Encode homogeneous native batches while preserving order within each."""
        index = self._native()
        if not keys:
            return []
        # Compare every identity. Neither a list address nor equality accounts
        # for a caller replacing an entry with different extra_attributes.
        token = id(keys[0])
        plan = self._plans.get(token)
        if plan is not None:
            snapshot = plan.group[3]
            if len(keys) == len(snapshot) and all(map(is_, keys, snapshot)):
                self._plans.move_to_end(token)
                return [plan.group]
        first = keys[0].identity
        rank = first.kv_rank
        if not -(1 << 63) <= rank < (1 << 63):
            raise ValueError("Prototype requires a signed 64-bit KV rank")
        chunks: list[bytes] = []
        for key in keys:
            item = key.identity
            if len(item.chunk_hash) != self._hash_len:
                raise ValueError(f"Expected {self._hash_len}-byte chunk hashes")
            if (
                item.kv_rank != rank
                or item.model_name != first.model_name
                or item.object_group_id != first.object_group_id
                or item.cache_salt != first.cache_salt
                or item.tags != first.tags
            ):
                return self._mixed_batches(keys)
            chunks.append(item.chunk_hash)
        if len(set(chunks)) != len(keys):
            return self._mixed_batches(keys)
        prefix = (
            first.model_name,
            first.object_group_id,
            first.cache_salt,
            tuple(first.tags.items()),
        )
        pid = index.intern_prefix(json.dumps(prefix, separators=(",", ":")).encode())
        batch = pid, rank, b"".join(chunks), keys.copy()
        # Bound both entry count and the size of each retained request.
        if len(keys) <= 2048:
            self._plans[token] = _Plan(batch)
            self._plans.move_to_end(token)
            if len(self._plans) > 32:
                self._plans.popitem(last=False)
        return [batch]

    def _plan(self, group: list[ObjectKey]) -> _Plan | None:
        plan = self._plans.get(id(group[0]))
        return plan if plan and plan.group[3] is group else None

    def _mixed_batches(self, keys: list[ObjectKey]) -> list[_Group]:
        """Deduplicate mixed identities, keeping the first occurrence per key."""
        index = self._native()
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
        batches = [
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
        return batches

    def _notify(
        self, method: str, event: EventType, keys: list[ObjectKey], **meta: object
    ) -> None:
        if not keys:
            return
        for listener in self._listeners:
            getattr(listener, method)(keys)
        if not self._event_bus.enabled:
            return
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
            plan = self._plan(group)
            if plan is not None and not any(codes):
                if plan.epoch == self._epoch and plan.handles == handles:
                    return plan.read.copy()
                plan.read = dict(
                    zip(
                        group,
                        (
                            (_STATUS[0], self._buffers[h])
                            for h in memoryview(handles).cast("Q")
                        ),
                        strict=True,
                    )
                )
                plan.epoch, plan.handles = self._epoch, handles
                return plan.read.copy()
            for key, status, handle in zip(
                group, codes, memoryview(handles).cast("Q"), strict=True
            ):
                result[key] = (
                    _STATUS[status],
                    self._buffers[handle] if handle else None,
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
            if self._listeners or self._event_bus.enabled:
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
            result: dict[ObjectKey, L1Error] = {}
            for p, rank, hashes, group in self._batches(keys):
                codes = index.finish_read(p, rank, hashes, count)
                plan = self._plan(group)
                if plan is not None and not any(codes):
                    if not plan.completed:
                        plan.completed = dict.fromkeys(
                            plan.read or group, L1Error.SUCCESS
                        )
                    result = plan.completed.copy()
                else:
                    result.update(
                        zip(group, map(_STATUS.__getitem__, codes), strict=True)
                    )
            if self._listeners or self._event_bus.enabled:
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
            if self._quarantined:
                with self._retirement:
                    self._reap_quarantine()
            if self._arena is not None:
                return self._reserve_slices(batches, layout_desc)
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
                        self._buffers[handle] = obj
                        self._fallback_keys[handle] = key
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

    def _reserve_slices(
        self,
        batches: list[_Group],
        layout: MemoryLayoutDesc,
    ) -> dict[ObjectKey, L1OperationResult]:
        assert self._arena is not None
        spec = Layout(self._arena, layout, self._l1_manager_id)
        native = self._arena.native
        # Check aggregate space under the manager lock before staging mixed groups.
        if len(batches) > 1 and not native.fits(
            sum(len(b[3]) for b in batches), spec.stride
        ):
            return {
                key: (L1Error.OUT_OF_MEMORY, None)
                for *_, group in batches
                for key in group
            }
        result: dict[ObjectKey, L1OperationResult] = {}
        for prefix, rank, hashes, group in batches:
            outcome = native.reserve(prefix, rank, hashes, spec.stride)
            if outcome is None:
                return dict.fromkeys(group, (L1Error.OUT_OF_MEMORY, None))
            codes, handles = outcome
            if len(batches) == 1 and codes.count(3) == len(group):
                plan = self._plan(group)
                return dict.fromkeys(
                    plan.completed if plan and plan.completed else group,
                    (L1Error.KEY_NOT_WRITABLE, None),
                )
            for key, code, handle in zip(
                group, codes, memoryview(handles).cast("Q"), strict=True
            ):
                if code:
                    result[key] = (_STATUS[code], None)
                else:
                    obj = Slice(spec, handle, key)
                    self._buffers[handle] = obj
                    self._staged[key] = handle
                    result[key] = (_STATUS[0], obj)
        if self._listeners or self._event_bus.enabled:
            self._notify(
                "on_l1_keys_reserved_write",
                EventType.L1_WRITE_RESERVED,
                [k for k, (_, obj) in result.items() if obj is not None],
                tag="",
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
            result: dict[ObjectKey, L1Error] = {}
            groups = self._batches(keys)
            for p, rank, hashes, group in groups:
                codes = index.finish_write(p, rank, hashes)
                if len(groups) == 1:
                    if codes.count(1) == len(group):
                        plan = self._plan(group)
                        return dict.fromkeys(
                            plan.completed if plan and plan.completed else group,
                            L1Error.KEY_NOT_EXIST,
                        )
                    if (
                        not self._event_bus.enabled
                        and not self._listeners
                        and len(self._staged) == len(group)
                        and not any(codes)
                    ):
                        result = (
                            dict.fromkeys(self._staged, L1Error.SUCCESS)
                            if all(map(is_, group, self._staged))
                            else dict.fromkeys(group, L1Error.SUCCESS)
                        )
                        self._staged.clear()
                        plan = self._plan(group)
                        if plan is not None:
                            plan.completed = result.copy()
                        return result
                result.update(zip(group, map(_STATUS.__getitem__, codes), strict=True))
            admitted = [
                key for key, error in result.items() if error is L1Error.SUCCESS
            ]
            if not self._event_bus.enabled:
                for key in admitted:
                    self._staged.pop(key)
                if self._listeners:
                    self._notify(
                        "on_l1_keys_write_finished",
                        EventType.L1_WRITE_FINISHED,
                        admitted,
                    )
                return result
            sizes = [
                L1ObjectMeta(
                    self._buffers[self._staged.pop(key)].get_size(),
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
        if not self._quarantined:
            return
        held: list[MemoryObj] = []
        releasable: list[MemoryObj] = []
        for obj in self._quarantined:
            (releasable if self._retire(obj) else held).append(obj)
        self._quarantined = held
        if releasable:
            self._release(releasable)

    def _retire(self, obj: MemoryObj) -> bool:
        if self._arena is not None:
            return cast(Slice, obj).retire()
        return not obj.is_pinned

    def _release(self, objects: list[MemoryObj]) -> None:
        if self._arena is None:
            self._pool.free(objects)
            return
        handles = array("Q")
        for obj in objects:
            handles.append(cast(Slice, obj).handle)
        self._arena.native.reclaim(handles.tobytes())

    def evict(self, max_count: int) -> list[ObjectKey]:
        """Discard up to max_count native LRU victims and return their keys."""
        with self._lock:
            index = self._native()
            if max_count < 0:
                raise ValueError("max_count must be >= 0")
            handles = (
                self._arena.native.evict(max_count, True)
                if self._arena
                else index.evict(max_count)
            )
            keys: list[ObjectKey] = []
            free: list[MemoryObj] = []
            sizes: list[L1ObjectMeta] = []
            events = self._event_bus.enabled
            if handles:
                self._epoch += 1
            if self._arena is not None:
                slots = cast(dict[int, Slice], self._buffers)
                reclaim = array("Q")
                with self._retirement:
                    for handle in memoryview(handles).cast("Q"):
                        slot = slots.pop(handle)
                        keys.append(slot.key)
                        if events:
                            sizes.append(
                                L1ObjectMeta(slot.get_size(), self.backend_type)
                            )
                        if slot.retire():
                            reclaim.append(handle)
                        else:
                            self._quarantined.append(slot)
                if reclaim:
                    self._arena.native.reclaim(
                        handles if len(reclaim) == len(keys) else reclaim.tobytes()
                    )
            else:
                for handle in memoryview(handles).cast("Q"):
                    obj = self._buffers.pop(handle)
                    keys.append(self._fallback_keys.pop(handle))
                    if events:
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
            objects = list(self._buffers.values()) + self._quarantined
            with self._retirement:
                if any(obj.is_pinned for obj in objects):
                    raise RuntimeError(
                        "Drain all buffer pins before resetting the prototype manager"
                    )
                self._plans.clear()
                self._fallback_keys.clear()
                if self._arena is not None:
                    self._arena.reset()
                    self._index = cast(_Index, self._arena.native.index)
                    for obj in objects:
                        cast(Slice, obj).retire()
                else:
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
            if self._arena is not None and self._index is not None:
                return self._arena.native.used(), self._arena.capacity
            return self._pool.get_memory_usage()

    def get_staging_memory_usage(self) -> int:
        """Return the logical bytes of outstanding native write reservations."""
        with self._lock:
            return sum(
                self._buffers[handle].get_size() for handle in self._staged.values()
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
                and (
                    self._arena is None
                    or self._arena.native.allocation_count()
                    == len(self._buffers) + len(self._quarantined)
                )
                and bool(self._pool.memcheck())
            )

    def close(self) -> None:
        """Release the index and arena after readers and writers have drained."""
        with self._lock:
            if self._index is not None:
                self.clear(force=True)
                self._index = None
                if self._arena is not None:
                    self._arena.close()
                    self._arena = None
                self._pool.close()
