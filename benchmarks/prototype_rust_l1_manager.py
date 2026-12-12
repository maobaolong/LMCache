# SPDX-License-Identifier: Apache-2.0
"""Run the original benchmark with its Rust lane routed through a DRAM L1 manager."""

# Standard
from pathlib import Path
from threading import Lock
import runpy
import sys

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.config import L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1OperationResult
from lmcache.v1.distributed.l1_manager.prototype_rust import PrototypeRustL1Manager

_PROTOTYPE = Path(__file__).resolve().parents[1] / "prototype" / "native_l1_index"
sys.path.insert(0, str(_PROTOTYPE))

# Third Party
import baseline  # noqa: E402
import implementations  # noqa: E402


class _ManagerAdapter(baseline.BaselineL1Index):
    """Use the baseline's key decoding and benchmark-facing method signatures."""

    def __init__(self, hash_len: int, capacity: int) -> None:
        self._hash_len = hash_len
        self._lock = Lock()
        self._prefix_ids: dict[bytes, int] = {}
        self._model_names: list[str] = []
        self._handles: dict[ObjectKey, int] = {}
        self._manager = PrototypeRustL1Manager(
            L1MemoryManagerConfig(
                size_in_bytes=capacity * baseline._OBJECT_BYTES,
                use_lazy=False,
                align_bytes=baseline._OBJECT_BYTES,
                shm_name="",
            ),
            hash_len=hash_len,
        )

    def reserve_write(
        self, prefix_id: int, kv_rank: int, chunk_hashes: bytes, handles: bytes
    ) -> bytes:
        """Reserve actual buffers and record the benchmark's synthetic handles."""
        keys = self._keys(prefix_id, kv_rank, chunk_hashes)
        if len(handles) != len(keys) * 8:
            raise ValueError("Expected one uint64 handle per key")
        handle_view = memoryview(handles).cast("Q")
        with self._lock:
            results = self._manager.reserve_write(
                keys, [False] * len(keys), baseline._LAYOUT
            )
            status = bytearray(len(keys))
            for i, key in enumerate(keys):
                error, memory_obj = results[key]
                status[i] = baseline._STATUS[error]
                if error is L1Error.SUCCESS and memory_obj is not None:
                    self._handles[key] = handle_view[i]
            return bytes(status)

    def _read_results(
        self, keys: list[ObjectKey], results: dict[ObjectKey, L1OperationResult]
    ) -> tuple[bytes, bytes]:
        status = bytearray(len(keys))
        handles = bytearray()
        for i, key in enumerate(keys):
            error, obj = results[key]
            status[i] = baseline._STATUS[error]
            handle = self._handles[key] if obj is not None else 0
            handles += baseline._handle_bytes(handle)
        return bytes(status), bytes(handles)

    def reserve_read(
        self, prefix_id: int, kv_rank: int, chunk_hashes: bytes, read_locks: int = 1
    ) -> tuple[bytes, bytes]:
        """Acquire read locks and refresh recency in one native operation."""
        baseline._check_read_locks(read_locks)
        keys = self._keys(prefix_id, kv_rank, chunk_hashes)
        with self._lock:
            return self._read_results(
                keys, self._manager.reserve_read(keys, read_locks)
            )

    def evict(self, max_count: int) -> bytes:
        """Return the synthetic handles of native LRU victims."""
        with self._lock:
            victims = self._manager.evict(max_count)
            return b"".join(
                baseline._handle_bytes(self._handles.pop(key)) for key in victims
            )


class _ManagerImplementation(implementations.Implementation):
    def create(self, hash_len: int, capacity: int) -> _ManagerAdapter:
        return _ManagerAdapter(hash_len, capacity)


def main() -> None:
    """Delegate argument parsing, workloads and output to the original driver."""
    if sys.argv[1:2] == ["all"]:
        raise SystemExit("Use run --impl rust for the manager lane")
    if sys.argv[1:2] == ["report"]:
        implementations.ALL_NAMES += ("rust_manager",)
    load = implementations.load

    def load_with_manager(name: str) -> implementations.Implementation:
        if name == "rust":
            return _ManagerImplementation("rust_manager", _ManagerAdapter)
        return load(name)

    bench = str(_PROTOTYPE / "bench" / "bench_l1_index.py")
    implementations.load = load_with_manager
    sys.argv[0] = bench
    runpy.run_path(bench, run_name="__main__")


if __name__ == "__main__":
    main()
