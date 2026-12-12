# ApostaC Rust index through a DRAM L1 manager

Use this experimental in-process manager to measure the cost of using the
unchanged ApostaC Rust index through LMCache's L1 API. It delegates key state,
read locks and LRU to `lmcache_l1_index_rs.L1Index`. LMCache's existing
`L1MemoryManager` owns the buffers. The bridge maps the index's opaque handles
to allocated objects and holds a manager lock around operations that update
both structures.

The comparison covers fixed-width hashes, permanent objects, one default
writer tag, explicit read-lock release, and count-based LRU eviction. The
prototype has no TTL, arbitrary deletion, or write-abort operation. The bridge
exposes the supported L1 methods through an explicit constructor for this
experiment. It leaves serving backend selection on the existing managers.
Callers must drain their readers, writers and transfers before a forced reset
or close.

Run from the LMCache checkout with its CPU extensions installed and the
prototype wheel from `rust/l1_index` built in release mode and installed in
the same environment. On the Linux H200 host used for the CPU comparison,
verify NUMA node 0 and physical CPUs 8–39 before binding.

```bash
pin=(numactl --physcpubind=8-39 --membind=0)
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD"
for round in 1 2 3; do
    dst="l1-results/run${round}"
    "${pin[@]}" python prototype/native_l1_index/bench/bench_l1_index.py \
        run --impl rust --out-dir "$dst"
    "${pin[@]}" python benchmarks/prototype_rust_l1_manager.py \
        run --impl rust --out-dir "$dst"
    python benchmarks/prototype_rust_l1_manager.py report "$dst"
done
```

The runner uses the original driver and writes `rust_manager.json`. The
original direct run writes `rust.json`. Compare all p50, p90 and mean
latencies, fill metrics, peak RSS, GC metrics and all 20 thread points.
The read operation uses the prototype's built-in LRU update once.
