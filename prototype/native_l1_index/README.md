# Rust L1 index benchmark baseline

This experimental testbed compares ApostaC's PyO3 L1 object index against
the Python path built from `DramL1Manager`, the production LRU policy, and
an adapter for the shared batch interface. It lives outside the serving path.
The Rust index owns metadata and opaque handles. The Python baseline also
allocates small buffers through the real L1 memory pool.

The [original prototype and measurements](https://github.com/ApostaC/LMCache/blob/169889a8f824c5411a03a697e8635a82c43402b7/prototype/native_l1_index/RESULTS.md)
are pinned to ApostaC's fork. Use the same host and build settings when
comparing later revisions. In particular, peak RSS is sensitive to how the
process is launched, and the scaling counters include unsuccessful attempts.

## Build and verify

In a Python 3.12 environment with CPU PyTorch, the LMCache runtime and build
dependencies, pytest, and maturin installed, run from the repository root:

```bash
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD"
NO_GPU_EXT=1 python setup.py build_ext --inplace
maturin build --manifest-path rust/l1_index/Cargo.toml --release --locked
python -m pip install rust/l1_index/target/wheels/lmcache_l1_index_rs-*.whl
python -c 'import lmcache_l1_index_rs'
python -m pytest -q prototype/native_l1_index/tests
```

Check the output for 54 Rust passes, 50 Python passes and four strict Python
xfails. The xfails document the two baseline differences in duplicate-key
handling and eviction order within a batch.

## Run the benchmark

```bash
# Full workload. Three runs, each implementation in its own process.
for run in 1 2 3; do
  python prototype/native_l1_index/bench/bench_l1_index.py all \
    --out-dir "/tmp/l1-index-bench/run$run"
done

# Quick verification.
python prototype/native_l1_index/bench/bench_l1_index.py all \
  --objects 20000 --batch 256 --calls 20 --threads 1,2,4 \
  --scaling-seconds 0.2 --out-dir /tmp/l1-index-quick
```

The defaults are 1,000,000 resident objects, 1,000 keys per call,
300 calls per method, 32-byte hashes, and 1, 2, 4, 8 and 16 threads for
two seconds per scaling point. On Linux, use `numactl` to bind the launcher
and its children to physical cores and memory on a single NUMA node. Pick
the CPU IDs from the host topology. The benchmark writes separate JSON
files and a Markdown comparison.

## Reference measurements

The table records the independent Linux reproduction on ApostaC's original
revision, `169889a8f824c5411a03a697e8635a82c43402b7`. Each cell is the median
of three full runs of `run --impl python` or `run --impl rust` with the default
workload. These numbers are a reference for the port.

The host had Xeon Platinum 8460Y+ CPUs and ran Ubuntu 22.04 with Linux 5.15.
The commands used `numactl --physcpubind=8-39 --membind=0`, one SMT thread
per physical core on NUMA node 0. The toolchain was CPython 3.12.16, CPU
PyTorch 2.11.0, GCC 11.4 and rustc 1.100.0. The Python extensions used
`NO_GPU_EXT=1`, and the Rust module was built with `maturin build --release`
using the crate's thin LTO profile.

| Metric | Python | Rust |
| --- | ---: | ---: |
| `reserve_write` batch latency (ms) | 9.881 | 0.132 |
| `reserve_read` batch latency (ms) | 6.704 | 0.149 |
| `evict` batch latency (ms) | 7.300 | 0.237 |
| Fill (keys/s) | 31,483 | 2,048,867 |
| Full GC (ms) | 1,681.1 | 2.978 |
| Disjoint read, 16 threads (million key operations/s) | 0.048 | 13.38 |
| Overlapping read, 16 threads (million key operations/s) | 0.029 | 17.45 |

Rust's read throughput peaked at four threads for disjoint reads and eight
threads for overlapping reads on this host. ApostaC's Xeon 8480C host
recorded higher throughput at 16 threads. For a regression comparison,
use fresh runs on the same hardware with the same CPU affinity and launcher.
