# LMCache Rust core

`lmcache.v1.common._rust_core.ObjectKeyIdentity` stores the same six identity fields
as `lmcache.v1.common.identity.ObjectKeyIdentity`. With the extension loaded,
the Rust handle owns the original immutable field values. The Python dataclass
keeps the handle and uses the same values for attribute access, mixed comparisons,
and serialization. The L1 resident index uses the handle for batched lookup,
insertion, and deletion. Its values reference the existing Python entries, whose
locks and memory objects are still managed by Python.

To try the extension from an LMCache checkout with its Python test dependencies
installed, run from the repository root on Linux or macOS:

```sh
cargo build --release --locked --manifest-path rust/core/Cargo.toml
case "$(uname -s)" in
    Darwin) library=liblmcache_rust_core.dylib ;;
    Linux) library=liblmcache_rust_core.so ;;
esac
suffix=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
cp -i "rust/core/target/release/$library" "lmcache/v1/common/_rust_core$suffix"
python -m pytest tests/v1/distributed/test_object_key_identity.py tests/v1/distributed/test_l1_resident_index.py
```
