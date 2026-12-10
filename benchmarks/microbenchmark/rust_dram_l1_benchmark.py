# SPDX-License-Identifier: Apache-2.0

"""Compare CPU L1 hit reservation and release with equivalent prebuilt keys."""

# Standard
from argparse import ArgumentParser
from collections.abc import Callable
from statistics import median
from time import perf_counter_ns
import json

# Third Party
import torch

# First Party
from lmcache.v1.distributed._rust_core import ObjectKeyBatch, RustDramL1
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager


def sample(operation: Callable[[], None], iterations: int) -> list[float]:
    """Time repeated calls in microseconds after warming up the operation."""
    for _ in range(50):
        operation()
    samples = []
    for _ in range(iterations):
        start = perf_counter_ns()
        operation()
        samples.append((perf_counter_ns() - start) / 1_000)
    return samples


def main() -> None:
    """Seed both arenas and measure batches of L1 hits."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--resident", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=250)
    args = parser.parse_args()
    if args.resident < 1024 or args.iterations < 1:
        parser.error("use at least 1024 resident objects and one iteration")

    allocation = 4096
    capacity = allocation * args.resident
    layout = MemoryLayoutDesc([torch.Size([allocation])], [torch.uint8])
    hashes = [index.to_bytes(8, "big") for index in range(args.resident)]
    keys = [ObjectKey(chunk_hash, "bench", 0) for chunk_hash in hashes]
    rust_keys = ObjectKeyBatch(hashes, [0], "bench")
    python_l1 = DramL1Manager(
        L1ManagerConfig(L1MemoryManagerConfig(capacity, use_lazy=False, shm_name=""))
    )
    rust_l1 = RustDramL1(capacity)
    try:
        payload = bytes(allocation)
        tensor = torch.zeros(allocation, dtype=torch.uint8)
        for begin in range(0, args.resident, 256):
            group = keys[begin : begin + 256]
            rust_group = rust_keys[begin : begin + 256]
            flags = [False] * len(group)
            python_reservations = python_l1.reserve_write(group, flags, layout)
            rust_reservations = rust_l1.reserve_write(rust_group, allocation, flags)
            for status, obj in python_reservations.values():
                if status != L1Error.SUCCESS or obj is None or obj.tensor is None:
                    raise RuntimeError("Python L1 could not seed the cache")
                obj.tensor.copy_(tensor)
            rust_writes = []
            for code, handle in rust_reservations:
                if code != L1Error.SUCCESS.value or handle is None:
                    raise RuntimeError("Rust L1 could not seed the cache")
                handle.write(payload)
                rust_writes.append(handle)
            python_l1.finish_write(group)
            if rust_l1.finish_write(rust_group, rust_writes) != [
                L1Error.SUCCESS.value
            ] * len(group):
                raise RuntimeError("Rust L1 could not commit the seed")

        for batch_size in (1, 16, 128, 1024):
            python_group = keys[:batch_size]
            rust_group = rust_keys[:batch_size]

            def python_hit(group: list[ObjectKey] = python_group) -> None:
                python_l1.reserve_read(group)
                python_l1.finish_read(group)

            def rust_hit(group: ObjectKeyBatch = rust_group) -> None:
                hits = rust_l1.reserve_read(group)
                rust_l1.finish_read(group, [handle for _, handle in hits])

            if any(
                code != L1Error.SUCCESS
                for code, _ in python_l1.reserve_read(python_group).values()
            ):
                raise RuntimeError("a Python L1 probe missed")
            python_l1.finish_read(python_group)
            hits = rust_l1.reserve_read(rust_group)
            if any(code != L1Error.SUCCESS.value for code, _ in hits):
                raise RuntimeError("a Rust L1 probe missed")
            rust_l1.finish_read(rust_group, [handle for _, handle in hits])

            py_samples: list[float] = []
            rs_samples: list[float] = []
            for first, second in ((python_hit, rust_hit), (rust_hit, python_hit)):
                measured = {op: sample(op, args.iterations) for op in (first, second)}
                py_samples.extend(measured[python_hit])
                rs_samples.extend(measured[rust_hit])
            print(
                json.dumps(
                    {
                        "resident": args.resident,
                        "batch": batch_size,
                        "python_median_us": median(py_samples),
                        "rust_median_us": median(rs_samples),
                        "python_p95_us": sorted(py_samples)[
                            len(py_samples) * 95 // 100
                        ],
                        "rust_p95_us": sorted(rs_samples)[len(rs_samples) * 95 // 100],
                    }
                )
            )
    finally:
        python_l1.close()


if __name__ == "__main__":
    main()
