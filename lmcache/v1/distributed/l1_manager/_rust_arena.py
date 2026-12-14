# SPDX-License-Identifier: Apache-2.0
"""DRAM ownership and on-demand tensor views for the Rust L1 manager."""

# Standard
from collections.abc import Callable
from importlib import import_module
from threading import Lock
from typing import Protocol, cast

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.memory_manager import L1MemoryManager
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)


class NativeArena(Protocol):
    """Offsets are one-based on the native wire, zero indicates no allocation."""

    @property
    def index(self) -> object: ...
    def reserve(
        self, prefix: int, rank: int, hashes: bytes, stride: int
    ) -> tuple[bytes, bytes] | None: ...
    def fits(self, count: int, stride: int) -> bool: ...
    def used(self) -> int: ...
    def allocation_count(self) -> int: ...
    def extent(self, handle: int) -> int: ...
    def evict(self, count: int, defer: bool) -> bytes: ...
    def reclaim(self, handles: bytes) -> None: ...


class Arena:
    """Subdivide one LMCache DRAM allocation without creating tensors per key."""

    def __init__(
        self, pool: L1MemoryManager, hash_len: int, capacity: int, align: int
    ) -> None:
        self.lock = Lock()
        self.pool = pool
        self.align = align
        self.capacity = capacity
        self._factory = cast(
            Callable[[int, int, int], NativeArena],
            import_module("lmcache_l1_index_rs")._Arena,
        )
        self._hash_len = hash_len
        self.reset()
        layout = MemoryLayoutDesc([torch.Size([capacity])], [torch.uint8])
        error, blocks = pool.allocate(layout, 1)
        if error is not L1Error.SUCCESS:
            raise MemoryError("Could not reserve the L1 DRAM arena")
        self.blocks = blocks
        self.data = blocks[0].raw_tensor
        assert self.data is not None
        self.base_ptr = self.data.data_ptr()

    def reset(self) -> None:
        """Replace native state after callers and pins have drained."""
        self.native = self._factory(self._hash_len, self.capacity, self.align)

    def view(self, handle: int) -> torch.Tensor:
        """Return the allocated region for a packed caller holding a grant.

        Only valid between reserve and finish. Complete any asynchronous
        transfer and discard the tensor before releasing the grant.
        """
        if not self.blocks:
            raise RuntimeError("Arena is closed")
        size = self.native.extent(handle)
        assert self.data is not None
        return self.data[handle - 1 : handle - 1 + size]

    def close(self) -> None:
        """Return the whole allocation exactly once."""
        if self.blocks:
            self.pool.free(self.blocks)
            self.blocks.clear()


class Layout:
    """Share immutable batch dimensions; mutable metadata is private per slice."""

    def __init__(self, arena: Arena, layout: MemoryLayoutDesc, owner: int) -> None:
        self.shapes = list(layout.shapes)
        self.dtypes = list(layout.dtypes)
        self.owner = owner
        self.base_ptr = arena.base_ptr
        self.data = arena.data
        assert self.data is not None
        self.ends = [0]
        for shape, dtype in zip(self.shapes, self.dtypes, strict=True):
            self.ends.append(self.ends[-1] + shape.numel() * dtype.itemsize)
        if not self.ends[-1]:
            raise ValueError("size must be greater than 0")
        self.stride = (self.ends[-1] + arena.align - 1) // arena.align * arena.align
        self.lock = arena.lock


class Slice(TensorMemoryObj):
    """A real aligned buffer. Create the Tensor and metadata on first access.

    The parent allocation belongs exclusively to Arena. A slice is retired by
    the manager, never by an individual TensorMemoryObj destructor.
    """

    __slots__ = (
        "key",
        "_layout",
        "_offset",
        "_metadata",
        "_raw",
        "_l1_manager_id",
        "valid",
        "_used_size_override",
    )
    parent_allocator = None

    def __init__(self, layout: Layout, handle: int, key: ObjectKey) -> None:
        self.key = key
        self._layout = layout
        self._offset = handle - 1
        self._metadata: MemoryObjMetadata | None = None
        self._raw: torch.Tensor | None = None
        self._l1_manager_id = layout.owner
        self.valid = True
        self._used_size_override: int | None = None

    def __getattr__(self, name: str) -> object:
        # TensorMemoryObj expects these attributes on the instance. Populate
        # once, under a shared initialization lock, including the per-view lock.
        if name not in ("meta", "lock", "group_prefix_sum"):
            raise AttributeError(name)
        with self._layout.lock:
            self._ensure_view()
            return self.__dict__[name]

    def _ensure_view(self) -> None:
        spec = self._layout
        if not self.valid:
            raise RuntimeError("Attempted access to a retired L1 slice")
        if self._metadata is None:
            meta = MemoryObjMetadata(
                spec.shapes[0],
                spec.dtypes[0],
                self._offset,
                spec.stride,
                1,
                0,
                MemoryFormat.KV_2LTD,
                shapes=spec.shapes.copy(),
                dtypes=spec.dtypes.copy(),
            )
            self.__dict__.update(
                meta=meta, group_prefix_sum=spec.ends.copy(), lock=Lock()
            )
            self._metadata = meta

    def pin(self) -> bool:
        """Synchronize the last possible pin with retirement."""
        if not self.valid:
            return False
        with self._layout.lock:
            if not self.valid:
                return False
            self._ensure_view()
            return super().pin()

    @property
    def shm_offset(self) -> int:
        """Return the byte offset without creating metadata for an extent."""
        if not self.valid:
            raise RuntimeError("Attempted access to a retired L1 slice")
        return self._offset

    @property
    def data_ptr(self) -> int:
        """Pointer-based backends do not need a Torch view for each key."""
        return self._layout.base_ptr + self.shm_offset

    @property
    def raw_data(self) -> torch.Tensor:
        """A raw transfer does not need any of the per-object metadata."""
        if self._raw is None:
            spec = self._layout
            with spec.lock:
                if not self.valid:
                    raise RuntimeError("Attempted access to a retired L1 slice")
                if self._raw is None:
                    assert spec.data is not None
                    self._raw = spec.data[self._offset : self._offset + spec.stride]
        return self._raw

    def retire(self) -> bool:
        """Caller holds the arena lock across pin checks and slot retirement."""
        if self._metadata is not None and self.is_pinned:
            return False
        self.valid = False
        self._raw = None
        return True

    def get_physical_size(self) -> int:
        """Return aligned size without instantiating metadata."""
        return self._layout.stride

    def get_size(self) -> int:
        """Return the current logical size without forcing tensor creation."""
        n = self._used_size_override
        return self._layout.ends[-1] if n is None else n

    @property
    def is_pinned(self) -> bool:
        """Unmaterialized views have never been pinned."""
        return self._metadata is not None and super().is_pinned

    @property
    def handle(self) -> int:
        """Return the offset encoding used by the native index."""
        return self._offset + 1
