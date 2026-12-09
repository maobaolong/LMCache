# LMCache Rust core

`lmcache.v1.common._rust_core.ObjectKeyIdentity` stores the same six identity fields
as `lmcache.v1.common.identity.ObjectKeyIdentity`. With the extension loaded,
the dataclass builds a Rust key for eligible identities and retains the original
Python field objects for attribute access and mixed comparisons. Validation,
hashing, and serialization retain the Python contract, including in
installations without the extension.

To try the extension from an LMCache checkout with its Python test dependencies
installed, run from the repository root on Linux or macOS:

```sh
cargo build --locked --manifest-path rust/core/Cargo.toml
case "$(uname -s)" in
    Darwin) library=liblmcache_rust_core.dylib ;;
    Linux) library=liblmcache_rust_core.so ;;
esac
suffix=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
cp -i "rust/core/target/debug/$library" "lmcache/v1/common/_rust_core$suffix"
python -m pytest tests/v1/distributed/test_object_key_identity.py
```
