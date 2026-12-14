# Native L1 for the prototype manager

This experiment uses the L1 subset of [the production core](https://github.com/maobaolong/LMCache/tree/5271816575d1ebd1ad71e794e2451efc8b95c968/rust/core).
It preserves the existing prototype constructor and count-based eviction.
The original standalone index remains separately available for direct comparisons.
The default Python manager and factory are unchanged.

With Rust 1.100, an active Python 3.12 LMCache development environment and a Linux host,
build the extension from the repository root before running the manager.

```bash
export PYO3_PYTHON="$(command -v python)"
export CARGO_TARGET_DIR="$PWD/rust/core/target"
cargo build --manifest-path rust/core/Cargo.toml --locked --release
cp "$CARGO_TARGET_DIR/release/liblmcache_rust_core.so" "lmcache/v1/distributed/_rust_core$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PYTHONPATH=. python -m pytest --noconftest -q tests/v1/distributed/l1_manager/test_stage_cost.py
```

For macOS, use the compiled .dylib as the copy source.
The prebuilt driver uses a preallocated private CPU pool, 64-byte alignment,
a ten-year lock TTL and native LRU. This snapshot registers a contiguous pool.
Production deployments with segmented pinning must use the corresponding platform
span when constructing the arena, as in the production checkout.
