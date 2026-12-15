# Rust DRAM L1 and request orchestration

This port of the [production core](https://github.com/maobaolong/LMCache/tree/5271816575d1ebd1ad71e794e2451efc8b95c968/rust/core)
keeps the Python L1 as the default. The existing prototype constructor uses
the same native engine and still returns victims from count-based eviction.
The standalone prototype index remains available for direct comparisons.

## Building

The Linux CUDA and Apple Silicon CPU release wheels bundle the extension.
A regular source install defaults to Python. Set `LMCACHE_BUILD_RUST_CORE=1`
to build it from source with Rust 1.83 or newer. This also works with
`NO_GPU_EXT=1`. Setting `NO_NATIVE_EXT=1` omits the extension.

For development
with a Linux LMCache environment, Python 3.12, Rust 1.100 and the test
dependencies installed, the extension can also be built from the project root.

```bash
export PYO3_PYTHON="$(command -v python)"
export CARGO_TARGET_DIR="$PWD/rust/core/target"
cargo build --manifest-path rust/core/Cargo.toml --locked --release
cp "$CARGO_TARGET_DIR/release/liblmcache_rust_core.so" "lmcache/v1/distributed/_rust_core$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
python lmcache/v1/transport/grpc/_proto_gen/_generate.py
PYTHONPATH=. python -m pytest --noconftest -q tests/v1/distributed/rust_core_contract tests/v1/distributed/l1_manager/test_stage_cost.py tests/v1/distributed/l1_manager/test_rust_dram_config.py tests/v1/distributed/storage_controllers/test_controller_state.py
```

On macOS, use the compiled .dylib as the copy source. Use a fixed private
DRAM pool with lazy allocation disabled. Set `implementation` to `rust`
in the DRAM configuration. For LRU, `eviction_implementation` accepts
`python`, `queued` and `rust`. The last mode handles recency and eviction
entirely in the native registry. Native controller scheduling, storage
planning and packed request keys are separate options selected with
`--storage-controllers rust`, `--storage-manager rust` and
`--native-request-keys`. Unsupported request layouts, policies and observers
can require the Python key path.

## Benchmark boundary

The prebuilt manager driver uses 64-byte allocations and ten-year grant
timeouts. Production uses configured TTLs. It checks admission, occupancy,
release and eviction, and includes an explicit LRU touch in the reserve-read
window. Timed calls do not consume tensors, run a model or issue GPU copies.
The latency of first buffer access matters for workloads that export views.
