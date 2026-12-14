# SPDX-License-Identifier: Apache-2.0
"""Measure the private packed DRAM core separately from the public manager.

This diagnostic reuses the original workload and returns real one-based pool
offsets instead of synthetic caller-supplied handles. It does not measure
ObjectKey conversion, Python results, listeners, tensor access or external pins.
Use bench_l1_manager.py for the public API comparison.
"""

# Standard
from pathlib import Path
from typing import Any
import argparse
import sys

# First Party
from lmcache.v1.distributed.config import L1MemoryManagerConfig
from lmcache.v1.distributed.l1_manager._rust_arena import Arena
from lmcache.v1.distributed.memory_manager import L1MemoryManager

ROOT = Path(__file__).resolve().parents[1] / "prototype" / "native_l1_index"
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT))

# Third Party
import baseline  # noqa: E402
import bench_l1_index as driver  # noqa: E402
import implementations  # noqa: E402


class _Packed:
    """Own an isolated arena with no Python aliases to individual slots."""

    def __init__(self, hash_len: int, capacity: int) -> None:
        self.hash_len = hash_len
        self.stride = baseline._OBJECT_BYTES
        size = capacity * self.stride
        self.pool = L1MemoryManager(
            L1MemoryManagerConfig(
                size_in_bytes=size, use_lazy=False, align_bytes=self.stride, shm_name=""
            )
        )
        self.arena = Arena(self.pool, hash_len, size, self.stride)
        self.index = self.arena.native.index

    def __getattr__(self, name: str) -> Any:
        return getattr(self.index, name)

    def reserve_write(
        self, prefix: int, rank: int, hashes: bytes, handles: bytes
    ) -> bytes:
        """Reserve DRAM and let the arena choose the handles."""
        if len(handles) != (len(hashes) // self.hash_len) * 8:
            raise ValueError("Expected one offset per key")
        result = self.arena.native.reserve(prefix, rank, hashes, self.stride)
        if result is None:
            raise MemoryError("DRAM pool exhausted")
        return result[0]

    def evict(self, count: int) -> bytes:
        """Recycle unlocked offsets immediately, as no tensor views escape."""
        result = self.arena.native.evict(count, False)
        if len(result) != count * 8:
            raise RuntimeError(f"short eviction {len(result) // 8} of {count}")
        return result

    def close(self) -> None:
        """Check final occupancy and return the allocation."""
        try:
            if (
                self.staged_count()
                or self.resident_count() != self.arena.native.allocation_count()
                or self.resident_count() * self.stride != self.arena.native.used()
            ):
                raise RuntimeError("Inconsistent DRAM arena")
        finally:
            self.arena.close()
            self.pool.close()


def main() -> None:
    """Run the unchanged benchmark in its own process."""
    parser = argparse.ArgumentParser(description=__doc__)
    driver._add_run_args(parser)
    args = parser.parse_args()
    if not __debug__ or not args.threads:
        parser.error("Enable assertions and supply at least one thread count")
    args.impl = "rust_arena"
    capacity = args.objects + args.batch * (max(args.threads) + 2)
    implementation = implementations.Implementation(
        args.impl, lambda width: _Packed(width, capacity)
    )
    original = implementations.load
    try:
        implementations.load = lambda _: implementation
        driver.run(args)
    finally:
        implementations.load = original


if __name__ == "__main__":
    main()
