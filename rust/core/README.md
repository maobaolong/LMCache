# LMCache Rust core

The extension `lmcache.v1.distributed._rust_core` exports `ObjectKeyIdentity`,
`ObjectKeyBatch`, and `RustDramL1`. The MP server uses Python DRAM L1 by default.

`ObjectKeyBatch(chunk_hashes, kv_ranks, model_name, object_group_id=0,
cache_salt=None, tags=None)` holds the identities for one object group. It
orders keys first by the supplied chunk hashes, then by the supplied KV ranks.
The batch owns packed hash bytes, ranks, and the group's shared identity
fields. Indexing and iteration create identities on demand. Slices share the
Rust storage and keep it alive independently of the original batch. Native
consumers can borrow a key for the batch's lifetime without copying its hash
or rank. Only consumers that retain a key need to convert it to an owned key.

The Rust batch represents identity fields. Callers still own request metadata
such as `ObjectKey.extra_attributes`. Equality and hashing apply within
each identity type. An L1 implementation must convert incoming keys to one
representation before indexing. The MP server bridge snapshots heterogeneous
Python identities with `ObjectKeyBatch.from_identities` and leaves request
metadata with the Python callers.

The main Linux CUDA and Apple Silicon CPU release wheels bundle the prebuilt
extension. A regular source install uses Python and needs no Rust toolchain.
The source distribution includes the Rust sources and lockfile. To build the
extension from source as part of an LMCache install, set
`LMCACHE_BUILD_RUST_CORE=1` on the regular build command with Rust 1.83 or newer
installed. This works with `NO_GPU_EXT=1` for CPU builds. `NO_NATIVE_EXT=1`
omits the extension.

Build and test the extension from the repository root on Linux or macOS with
the LMCache Python test dependencies installed:

```sh
(
    set -e
    cargo build --locked --manifest-path rust/core/Cargo.toml --target-dir rust/core/target
    case "$(uname -s)" in
        Darwin) library=liblmcache_rust_core.dylib ;;
        Linux) library=liblmcache_rust_core.so ;;
    esac
    suffix=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
    extension="lmcache/v1/distributed/_rust_core$suffix"
    if [ -e "$extension" ] || [ -L "$extension" ]; then
        echo "A Rust extension already exists at $extension. Move it aside before running these tests." >&2
        exit 1
    fi
    ln -s "$PWD/rust/core/target/debug/$library" "$extension"
    trap 'rm -f "$extension"' EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
    python -m pytest tests/v1/distributed/rust_core_contract
)
```

## Native DRAM L1

The opt-in `RustDramL1` extension consumes `ObjectKeyBatch` directly. The index
uses borrowed keys for hits and owns the key only when recording new state. Rust
also owns the aligned arena, resident entries, staged writes, and read grants.

The stand-alone core uses a byte-copy binding and requires initialization
before admission. The MP server bridge uses the existing host pool allocation
and registration. Rust handles the index, lock transitions, and pool offsets.
A tensor or byte view keeps its allocation leased until the view is released.

The [MP server configuration](../../docs/source/mp/multi_l1.rst)
describes how to select Rust DRAM. Prefetch reserves read locks through a
native batch, and retrieval creates the Python buffer views on demand.
The native LRU uses per-shard recency logs and discards eligible entries in
one transaction. The server dispatches existing listener and event callbacks
after reclamation. Python still orchestrates store and prefetch requests and
runs L2 adapters.
