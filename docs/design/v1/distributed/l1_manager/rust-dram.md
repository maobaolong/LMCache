# Rust DRAM L1

`RustDramL1Manager(config)` implements the existing [L1 manager contract](../l1_manager_interface.md).
Construct it directly with an `L1ManagerConfig` for a fixed private DRAM pool
(`use_lazy=False`, `shm_name=""`, no hugepages or mlock). The factory and
server configuration still select the existing managers. Building the
optional extension requires `LMCACHE_BUILD_RUST_CORE=1`.

The manager snapshots each input row into an object key batch. Native
lookups borrow keys and the index owns only stored identities. Requests
with different ranks, salts or tags can share a call. The result dictionary
uses the caller's keys, including their request attributes.

Rust manages aligned offsets in a host pool registered by the platform.
Each allocation belongs to one registration segment. A batch that cannot
fit leaves the free list unchanged. Writers stage by (identity, tag) and
publish under the index lock. A racing writer cannot overwrite a resident.
The combined publish and read operation locks the winner before returning.
See [staging and write tags](staging-and-write-tags.md) for listener events.

A lock authorizes an operation. A lease keeps bytes alive. Expiry or
deletion can end access through the index while an exported tensor, byte
view or handle still owns its block. Only the final owner returns the
offset to the arena. Aborted pinned writers are quarantined until teardown.
Callers must keep a view alive until an asynchronous transfer completes.

The existing Python eviction policy observes the normal listener callbacks
in request order. It decides which keys to delete, including suffix-first
LRU eviction. The native index checks locks again during deletion.

## Handle and request lifetimes

The standalone native arena returns Step 2's immutable `MemoryHandle` to
readers. A write reservation is a separate capability. It can initialize
the payload before publication but cannot modify a published handle.
For the manager's externally registered pool the bytes may still be
mutable. Its leases retain the pool and expose tensor-compatible views
without treating external data as an immutable Rust slice.

Each read returns an independent lease on the same allocation. On GIL
CPython 3.12 the result can defer construction of `ReadLease` until the
caller accesses an attribute. A full tensor can use the pool directly.
The buffer exporter retains the pool and the block after the read ends.
Pinning or accessing mutable metadata creates a private view. A later
`unsafe_read` shares the bytes and has its own pin state.

A repeated read may reuse an encoded batch only for the same ordered
request. It still performs a fresh lookup and creates independent read
reservations. The manager lock protects calls, including reentrant listeners.

Disjoint writes sharing a tag may finish in either order. Up to 16 batch
snapshots accelerate exact commits. A partial commit, retry or changed
order falls back to the live staging table. Native grant checks always
decide whether a write may publish.

## Opt-in storage and multiprocess modules

The standard parser, factory and server entry point keep their original
behavior. Applications that construct their own storage stack can select
the separate backend explicitly.

```python
from lmcache.v1.distributed.rust_backend.config import parse_args
from lmcache.v1.distributed.rust_backend.storage_manager import StorageManager

config = parse_args([
    "--storage-manager", "rust",
    "--eviction-policy", "LRU",
    "--l1-manager", '{"type":"DRAM","tag":"host","size_gb":1,'
                    '"implementation":"rust","use_lazy":false,'
                    '"eviction_implementation":"rust"}',
])
storage = StorageManager(config)
storage.close()
```

For packed requests, add `--native-request-keys` to this parser's arguments.
Use the `MPCacheServerContext`, `LookupModule` and
`LMCacheDrivenTransferModule` from `lmcache.v1.multiprocess.rust_backend`
together. The context constructs its own storage manager. See
`tests/v1/multiprocess/test_native_request_keys.py` for the registration,
request server and shutdown sequence. The CPU test substitutes the device
transfer and checks the request lifetime through gRPC.

## Reader contention and tensor views

On the contended path a queue limits the window during which short reads
can bypass a waking reader. This window is at most 0.5 ms and shrinks as
the queue grows. It does not bound request latency. The existing manager
lock still protects state, including reentrant listener calls.
A full dense tensor may use a typed buffer directly. Other layouts keep
the byte view and the usual layout conversion. Both paths retain the owner.
