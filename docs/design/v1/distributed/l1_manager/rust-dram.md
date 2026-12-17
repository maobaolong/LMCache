# Rust DRAM L1

`RustDramL1Manager(config)` implements the existing [L1 manager contract](../l1_manager_interface.md).
The L1 factory returns the PyO3 object directly. Each instance owns a
native index and an arena that allocates offsets in the registered pool.
Rust makes the admission, publication, locking and reclamation decisions.
Python supplies the pool, request plans, tensor views and event callbacks.
No operation goes through the Python DRAM manager.

The standard LMCache server can select Rust for individual DRAM pools.
Build the optional extension with `LMCACHE_BUILD_RUST_CORE=1`, then start
the same server used for Python pools.

```sh
lmcache server --eviction-policy LRU \
  --l1-manager '{"type":"DRAM-RUST","tag":"host","size_gb":1}'
```

`DRAM` and legacy `--l1-size-gb` keep using Python. Repeat `--l1-manager`
to mix `DRAM` and `DRAM-RUST` pools. Give each a distinct tag. The
`_default` tag is reserved for `DRAM`. Both report the `dram` medium
and `DRAM/LOCAL` memory tags for capacity accounting and L2 affinity.

`DRAM-RUST` requires a preallocated private pool and the Rust extension.
Lazy allocation, shared memory, hugepages, mlock and SPDK configurations
requiring hugepages are unsupported. The pool's `/status` entry reports
`implementation: rust`. Neither type accepts `implementation` as a
configuration field.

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
