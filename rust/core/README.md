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

The draft `RustDramL1` extension consumes `ObjectKeyBatch` directly. The index
uses borrowed keys for hits and owns the key only when recording new state. Rust
also owns the aligned arena, resident entries, staged writes, and read grants.

The stand-alone core uses a byte-copy binding and requires initialization
before admission. The MP server bridge uses the existing host pool allocation
and registration. Rust handles the index, lock transitions, and pool offsets.
A tensor or byte view keeps its allocation leased until the view is released.

Select the Rust backend for a preallocated private DRAM L1 through the MP
server configuration.

```sh
lmcache server --eviction-policy LRU \
  --l1-manager '{"type":"DRAM","tag":"_default","size_gb":8,"implementation":"rust"}'
```

Python remains the default. The Rust option requires the extension and
supports fixed-size private DRAM pools. It rejects lazy allocation, shared
memory, hugepages, and mlock. Eviction, store and prefetch policies and L2
adapters continue to use the Python L1 interface.

For an L1 prefetch hit, Rust takes the read locks and accounts for them
using one native batch. The controller receives the hit positions, and the
read path creates the Python buffer views when it retrieves the data.
Grouped keys that share one identity context use a packed batch. Heterogeneous
keys retain the per-identity conversion.

The Rust manager can reuse one bounded packed read batch when the same
immutable identities arrive in the same order. Read results hold their own
allocation lease and create tensor and metadata views on demand. A single-L1
StorageManager can consume ordered views on an all-hit retrieval.

Run the metadata-only hit comparison on an installed CPU wheel with the
Rust extension enabled and built in release mode.

```sh
python benchmarks/microbenchmark/rust_dram_l1_benchmark.py --resident 4096 --iterations 250
```

Each sample includes read reservation, Python result conversion and release.
It excludes construction of request keys, payload copies, and server RPCs.

Pass `--through-manager` to compare the configured L1 read reservation and
release APIs, or `--through-storage-manager` to compare the L1-hit prefetch,
tensor view access and release path. Both modes include Python/Rust boundary
work and run with automatic Python garbage collection enabled.
Use `--backend python` and `--backend rust` in separate processes to isolate
their GC heaps. Pass `--rotate-batches` to cycle through disjoint key groups
with query keys constructed independently from the resident keys.
