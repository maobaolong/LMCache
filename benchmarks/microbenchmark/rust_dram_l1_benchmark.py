# SPDX-License-Identifier: Apache-2.0

"""Compare CPU L1 hit reservation and release with equivalent prebuilt keys."""

# Standard
from argparse import ArgumentParser
from collections.abc import Callable
from functools import partial
from statistics import median
from time import perf_counter_ns
import gc
import json
import logging

# Third Party
import torch

# First Party
from lmcache.v1.distributed._rust_core import ObjectKeyBatch, RustDramL1
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    DRAML1ManagerConfig,
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager, create_l1_manager
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of


def sample(operation: Callable[[], None], iterations: int) -> list[float]:
    """Time repeated calls in microseconds after warming up the operation."""
    gc.collect()
    for _ in range(50):
        operation()
    samples = []
    for _ in range(iterations):
        start = perf_counter_ns()
        operation()
        samples.append((perf_counter_ns() - start) / 1_000)
    return samples


def report_hits(
    keys: list[ObjectKey],
    batch_size: int,
    iterations: int,
    python_hit: Callable[[], None],
    rust_hit: Callable[[], None],
    path: str,
) -> None:
    """Measure identical hit batches in both orders and print their timings."""
    result: dict[str, int | float | str] = {
        "resident": len(keys),
        "batch": batch_size,
        "path": path,
        "gc_enabled": gc.isenabled(),
    }
    samples: dict[str, list[float]] = {"python": [], "rust": []}
    operations = (("python", python_hit), ("rust", rust_hit))
    for order in (operations, operations[::-1]):
        for name, op in order:
            samples[name].extend(sample(op, iterations))
    for name, measurements in samples.items():
        result[f"{name}_median_us"] = median(measurements)
        result[f"{name}_p95_us"] = sorted(measurements)[len(measurements) * 95 // 100]
    print(json.dumps(result))


def benchmark_managers(
    keys: list[ObjectKey],
    memory: L1MemoryManagerConfig,
    layout: MemoryLayoutDesc,
    iterations: int,
) -> None:
    """Measure both factory-selected L1s as used by the Python server."""
    python = create_l1_manager(DRAML1ManagerConfig(memory))
    try:
        rust = create_l1_manager(DRAML1ManagerConfig(memory, implementation="rust"))
        try:
            for manager in (python, rust):
                for begin in range(0, len(keys), 256):
                    group = keys[begin : begin + 256]
                    for status, obj in manager.reserve_write(
                        group, [False] * len(group), layout
                    ).values():
                        if (
                            status != L1Error.SUCCESS
                            or obj is None
                            or obj.tensor is None
                        ):
                            raise RuntimeError("Could not seed the cache")
                        obj.tensor.zero_()
                    manager.finish_write(group)
            for size in (1, 16, 128, 1024):
                group = keys[:size]

                def python_hit(group: list[ObjectKey] = group) -> None:
                    python.reserve_read(group)
                    python.finish_read(group)

                def rust_hit(group: list[ObjectKey] = group) -> None:
                    rust.reserve_read(group)
                    rust.finish_read(group)

                for manager in (python, rust):
                    if any(
                        code != L1Error.SUCCESS
                        for code, _ in manager.reserve_read(group).values()
                    ):
                        raise RuntimeError("A configured L1 probe missed")
                    manager.finish_read(group)
                report_hits(keys, size, iterations, python_hit, rust_hit, "manager")
        finally:
            rust.close()
    finally:
        python.close()


def benchmark_storage(
    keys: list[ObjectKey],
    memory: L1MemoryManagerConfig,
    layout: MemoryLayoutDesc,
    iterations: int,
) -> None:
    """Measure L1 prefetch hits, tensor access and release via StorageManager."""
    eviction = EvictionConfig("noop", trigger_watermark=1.0)
    managers: list[StorageManager] = []
    log_level = logging.root.manager.disable
    logging.disable(logging.INFO)
    try:
        for implementation in ("python", "rust"):
            config = DRAML1ManagerConfig(
                memory, implementation="rust" if implementation == "rust" else "python"
            )
            storage = StorageManager(StorageManagerConfig(config, eviction))
            managers.append(storage)
            for begin in range(0, len(keys), 256):
                group = keys[begin : begin + 256]
                reservations = storage.reserve_write(group, layout)
                if len(reservations) != len(group):
                    raise RuntimeError("StorageManager could not seed the cache")
                for obj in reservations.values():
                    tensor = obj.raw_tensor
                    if tensor is None:
                        raise RuntimeError("Expected a tensor-backed reservation")
                    tensor.zero_()
                storage.finish_write(group, l1_owners_of(reservations))

        def hit(storage: StorageManager, spec: PrefetchTaskSpec) -> None:
            group = spec.key_groups[0].keys
            task = storage.submit_prefetch_task(spec)
            result = storage.query_prefetch_status(task)
            if result is None or result.l1_hit_count != len(group):
                raise RuntimeError("StorageManager L1 probe missed")
            with storage.read_prefetched_results(group, result.l1_owners) as objects:
                if objects is None or len(objects) != len(group):
                    raise RuntimeError("Expected every reserved memory object")
                for obj in objects:
                    tensor = obj.raw_tensor
                    if tensor is None or tensor.data_ptr() == 0:
                        raise RuntimeError("Expected a valid tensor view")
            storage.finish_read_prefetched(group, l1_owners=result.l1_owners)

        for size in (1, 16, 128, 1024):
            spec = PrefetchTaskSpec(
                key_groups=[GroupedObjectKeys(keys[:size], 0, layout)],
                allowed_l2_memory_tags=frozenset(),
            )
            report_hits(
                keys,
                size,
                iterations,
                partial(hit, managers[0], spec),
                partial(hit, managers[1], spec),
                "storage_manager",
            )
    finally:
        for storage in reversed(managers):
            storage.close()
        logging.disable(log_level)


def main() -> None:
    """Seed both arenas and measure batches of L1 hits."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--resident", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=250)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--through-manager",
        action="store_true",
        help="Use both configured L1 managers with the same Python keys.",
    )
    mode.add_argument(
        "--through-storage-manager",
        action="store_true",
        help="Measure prefetch hits and retrieval through StorageManager.",
    )
    args = parser.parse_args()
    if args.resident < 1024 or args.iterations < 1:
        parser.error("use at least 1024 resident objects and one iteration")
    gc.enable()

    allocation = 4096
    capacity = allocation * args.resident
    layout = MemoryLayoutDesc([torch.Size([allocation])], [torch.uint8])
    hashes = [index.to_bytes(8, "big") for index in range(args.resident)]
    keys = [ObjectKey(chunk_hash, "bench", 0) for chunk_hash in hashes]
    if args.through_manager or args.through_storage_manager:
        memory = L1MemoryManagerConfig(capacity, use_lazy=False, shm_name="")
        benchmark = benchmark_managers if args.through_manager else benchmark_storage
        benchmark(keys, memory, layout, args.iterations)
        return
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

            report_hits(keys, batch_size, args.iterations, python_hit, rust_hit, "core")
    finally:
        python_l1.close()


if __name__ == "__main__":
    main()
