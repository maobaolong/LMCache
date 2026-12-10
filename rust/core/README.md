# LMCache Rust core

The extension `lmcache.v1.distributed._rust_core` exports `ObjectKeyIdentity` and
`ObjectKeyBatch`. The existing Python dataclass and server keep their current
implementation.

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
representation before indexing. Native DRAM L1 memory handles must retain
buffers through async use and prevent reuse until those accesses finish.
The L1 implementation will test this boundary alongside its locks and allocator.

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

The draft `RustDramL1` extension consumes `ObjectKeyBatch` directly. The index
uses borrowed keys for hits and owns the key only when recording new state. Rust
also owns the aligned arena, resident entries, staged writes, and read grants.

A write handle must initialize its block before commit. Each completion
identifies the grant it belongs to. Expiring, finishing, or evicting a key
changes its index state. The allocation stays reserved until its last handle
is dropped. The Python binding provides byte copies for this first CPU
integration boundary. Connecting it to the server's `L1ManagerInterface` still
requires a pinned backing pool, tensor views that retain their lease through
async transfers, and compatibility with L1 listeners and result routing.

Run the metadata-only hit comparison on an installed CPU wheel with the
Rust extension enabled and built in release mode.

```sh
python benchmarks/microbenchmark/rust_dram_l1_benchmark.py --resident 4096 --iterations 250
```

Each sample includes read reservation, Python result conversion and release.
It excludes construction of request keys, payload copies, and server RPCs.
