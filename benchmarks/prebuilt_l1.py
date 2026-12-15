# SPDX-License-Identifier: Apache-2.0
"""Time the L1Manager API with ObjectKey inputs prepared outside the clock."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, Lock
from time import perf_counter
import argparse
import gc
import json
import os
import platform
import random
import sys

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.eviction import L1EvictionPolicy
from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy
from lmcache.v1.distributed.l1_manager.dram import DramL1Manager
from lmcache.v1.distributed.l1_manager.prototype_rust import PrototypeRustL1Manager

PROTOTYPE = Path(__file__).resolve().parents[1] / "prototype" / "native_l1_index"
sys.path.insert(0, str(PROTOTYPE))
sys.path.insert(0, str(PROTOTYPE / "bench"))

# Third Party
import baseline  # noqa: E402
import bench_l1_index as driver  # noqa: E402

_MODEL = driver.PREFIX.hex()


class _ManagerRun:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.work = driver.Workload(args)
        self.flags = [False] * args.batch
        capacity = args.objects + args.batch * (max(args.threads, default=0) + 2)
        memory = L1MemoryManagerConfig(
            size_in_bytes=capacity * baseline._OBJECT_BYTES,
            use_lazy=False,
            align_bytes=baseline._OBJECT_BYTES,
            shm_name="",
        )
        self.manager: DramL1Manager | PrototypeRustL1Manager
        if args.impl == "python_keys":
            self.manager = DramL1Manager(
                L1ManagerConfig(
                    memory,
                    read_ttl_seconds=baseline._TEN_YEARS_SECONDS,
                    write_ttl_seconds=baseline._TEN_YEARS_SECONDS,
                )
            )
            self.policy = LRUEvictionPolicy()
            self.manager.register_listener(L1EvictionPolicy(self.policy))
            self.eviction_lock = Lock()
        else:
            self.manager = PrototypeRustL1Manager(memory, hash_len=args.hash_len)

    def run(self) -> dict[str, object]:
        """Return the original driver metrics plus per-point GC and write counts."""
        try:
            elapsed = self._fill()
            self._check_occupancy()
            rss = driver._rss_mb()
            latency = self._latency()
            collections = driver._gc()
            scaling = self._scaling()
            self._check_occupancy()
            return {
                "fill": {"seconds": elapsed, "keys_per_s": self.work.n / elapsed},
                "rss_mb_after_fill": rss,
                "latency": latency,
                "gc": collections,
                "scaling": scaling,
            }
        finally:
            self.manager.close()

    def _keys(self, hashes: bytes, rank: int = 0) -> list[ObjectKey]:
        width = self.work.hash_len
        return [
            ObjectKey(chunk_hash=hashes[i : i + width], model_name=_MODEL, kv_rank=rank)
            for i in range(0, len(hashes), width)
        ]

    def _check_occupancy(self) -> None:
        status = self.manager.report_status()
        if (
            status["staging_object_count"]
            or status["total_object_count"] != self.work.n
        ):
            raise RuntimeError(f"Unexpected L1 occupancy: {status}")

    def _evict(self, count: int) -> None:
        if isinstance(self.manager, PrototypeRustL1Manager):
            removed = len(self.manager.evict(count))
        else:
            # Serialize victim selection with deletion, not unrelated L1 calls.
            with self.eviction_lock:
                tracked = self.policy.get_num_tracked_keys()
                actions = self.policy.get_eviction_actions(
                    min(1.0, (count + 0.5) / tracked),
                    key_eligible_filter=self.manager.is_key_evictable,
                )
                victims = [key for action in actions for key in action.keys][:count]
                removed = sum(
                    code is L1Error.SUCCESS
                    for code in self.manager.delete(victims).values()
                )
        if removed != count:
            raise RuntimeError(f"Evicted {removed} keys, expected {count}")

    def _fill(self) -> float:
        w = self.work
        elapsed = 0.0
        for start in range(0, w.n, w.batch):
            batch = self._keys(w.fill_batch(start))
            begin = perf_counter()
            reserved = self.manager.reserve_write(batch, self.flags, baseline._LAYOUT)
            finished = self.manager.finish_write(batch)
            elapsed += perf_counter() - begin
            if (
                len(reserved) != w.batch
                or len(finished) != w.batch
                or any(
                    code is not L1Error.SUCCESS or obj is None
                    for code, obj in reserved.values()
                )
                or any(code is not L1Error.SUCCESS for code in finished.values())
            ):
                raise RuntimeError(f"Fill failed at key {start}")
            del reserved, finished
        return elapsed

    def _latency(self) -> dict[str, dict[str, float]]:
        w = self.work
        rng = random.Random(self.args.seed)
        samples: dict[str, list[float]] = {name: [] for name in driver.LATENCY_METHODS}
        for i in range(self.args.calls):
            write = self._keys(w.write_hashes(i), driver.WRITE_RANK_BASE + i)
            read = self._keys(w.fill_batch(rng.randrange(w.n // 2, w.n - w.batch)))
            touch = self._keys(w.fill_batch(rng.randrange(w.n // 2, w.n - w.batch)))
            start = perf_counter()
            reserved = self.manager.reserve_write(write, self.flags, baseline._LAYOUT)
            staged = perf_counter()
            published = self.manager.finish_write(write)
            written = perf_counter()
            locked = self.manager.reserve_read(read)
            # Both managers now use an explicit touch.
            if isinstance(self.manager, (DramL1Manager, PrototypeRustL1Manager)):
                self.manager.touch_keys(read)
            acquired = perf_counter()
            buffers = self.manager.unsafe_read(read)
            fetched = perf_counter()
            released = self.manager.finish_read(read)
            unlocked = perf_counter()
            self.manager.touch_keys(touch)
            touched = perf_counter()
            self._evict(w.batch)
            end = perf_counter()
            for result in (reserved, locked, buffers):
                if len(result) != w.batch or any(
                    code is not L1Error.SUCCESS or obj is None
                    for code, obj in result.values()
                ):
                    raise RuntimeError("Latency sample missed a reservation or buffer")
            for codes in (published, released):
                if len(codes) != w.batch or any(
                    code is not L1Error.SUCCESS for code in codes.values()
                ):
                    raise RuntimeError("Latency sample failed to complete")
            times = [start, staged, written, acquired, fetched, unlocked, touched, end]
            for index, name in enumerate(driver.LATENCY_METHODS):
                samples[name].append(times[index + 1] - times[index])
            del reserved, published, locked, buffers, released, result, codes
        summary = {}
        for name, values in samples.items():
            stats = driver._summary_ms(values)
            for minimum, percentile in ((100, "p99_ms"), (1000, "p999_ms")):
                if len(values) >= minimum:
                    stats[percentile] = (
                        driver._percentile(sorted(values), 1 - 1 / minimum) * 1000
                    )
            summary[name] = stats
        return summary

    def _scaling(self) -> list[dict[str, object]]:
        points = []
        rank = driver.WRITE_RANK_BASE + self.args.calls
        w = self.work
        for workload in ("read", "write"):
            lookup = (
                self._keys(w.hashes[(w.n // 2) * w.hash_len :])
                if workload == "read"
                else []
            )
            for key_set in ("disjoint", "overlapping"):
                for threads in self.args.threads:
                    point, rank = self._point(lookup, key_set, threads, rank)
                    points.append(
                        dict(
                            workload=workload, key_set=key_set, threads=threads, **point
                        )
                    )
        return points

    def _point(
        self, lookup: list[ObjectKey], key_set: str, threads: int, rank: int
    ) -> tuple[dict[str, float], int]:
        w = self.work
        overlap = key_set == "overlapping"
        randoms = [random.Random(t) for t in range(threads)]
        width = (len(lookup) - w.batch) // threads
        elapsed = gc_seconds = 0.0
        gc_start = 0.0
        iterations = committed = evictions = 0
        # Bound the input bank even for long runs. When a worker exhausts
        # its keys, drain all workers and prepare fresh ranks off the clock.
        stride = 1 if overlap else threads
        bank_size = (
            max(1, min(512_000, max(16_384, w.n)) // (stride * w.batch)) * stride
        )

        def record_gc(phase: str, info: dict[str, int]) -> None:
            nonlocal gc_start, gc_seconds
            if info["generation"] == 2:
                if phase == "start":
                    gc_start = perf_counter()
                else:
                    gc_seconds += perf_counter() - gc_start

        begin = deadline = 0.0

        def start_window() -> None:
            nonlocal begin, deadline
            begin = perf_counter()
            deadline = begin + (self.args.scaling_seconds - elapsed)

        def worker(t: int) -> tuple[int, int, int]:
            calls = admitted = removals = 0
            rng = randoms[t]
            offset = 0 if overlap else t
            barrier.wait()
            while not stop.is_set() and perf_counter() < deadline:
                if lookup:
                    start = (
                        rng.randrange(driver.OVERLAP_BATCHES) * w.batch
                        if overlap
                        else t * width + rng.randrange(max(1, width - w.batch))
                    )
                    batch = lookup[start : start + w.batch]
                    self.manager.reserve_read(batch)
                    if isinstance(
                        self.manager, (DramL1Manager, PrototypeRustL1Manager)
                    ):
                        self.manager.touch_keys(batch)
                    self.manager.unsafe_read(batch)
                    released = self.manager.finish_read(batch)
                    if len(released) != w.batch or any(
                        code is not L1Error.SUCCESS for code in released.values()
                    ):
                        raise RuntimeError(
                            "Scaling read failed to release a full batch"
                        )
                else:
                    batch = writes[offset]
                    self.manager.reserve_write(batch, self.flags, baseline._LAYOUT)
                    result = self.manager.finish_write(batch)
                    count = sum(code is L1Error.SUCCESS for code in result.values())
                    if not overlap and count != w.batch:
                        raise RuntimeError(
                            "Disjoint write failed to commit a full batch"
                        )
                    if count:
                        self._evict(count)
                        admitted += count
                        removals += 1
                    offset += stride
                    if offset >= len(writes):
                        stop.set()
                calls += 1
            return calls, admitted, removals

        with ThreadPoolExecutor(max_workers=threads) as pool:
            while elapsed < self.args.scaling_seconds:
                writes = (
                    []
                    if lookup
                    else [
                        self._keys(w.write_hashes(j), rank + j)
                        for j in range(bank_size)
                    ]
                )
                rank += len(writes)
                barrier = Barrier(threads + 1, action=start_window)
                stop = Event()
                futures = [pool.submit(worker, t) for t in range(threads)]
                gc.callbacks.append(record_gc)
                try:
                    barrier.wait()
                    for future in futures:
                        loops, successes, deletes = future.result()
                        iterations += loops
                        committed += successes
                        evictions += deletes
                    elapsed += perf_counter() - begin
                finally:
                    stop.set()
                    gc.callbacks.remove(record_gc)
                del writes
        if not iterations or (not lookup and not committed):
            raise RuntimeError("No successful work during scaling window")
        calls = iterations * (3 if lookup else 2)
        attempted = 0 if lookup else iterations * w.batch
        return {
            "seconds": elapsed,
            "keys_per_s": (calls * w.batch + committed) / elapsed,
            "calls_per_s": (calls + evictions) / elapsed,
            "gc_seconds": gc_seconds,
            "attempted_keys": attempted,
            "committed_keys": committed,
        }, rank


def run_prebuilt(args: argparse.Namespace) -> None:
    """Write one manager's metrics using validated original driver arguments."""
    result = _ManagerRun(args).run()
    result.update(
        impl=args.impl,
        params={
            key: value
            for key, value in vars(args).items()
            if key not in ("impl", "cmd", "out_dir")
        },
        env=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            machine=platform.machine(),
            cpu_count=os.cpu_count(),
            gil_enabled=getattr(sys, "_is_gil_enabled", lambda: True)(),
        ),
    )
    path = Path(args.out_dir) / f"{args.impl}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {path}")
