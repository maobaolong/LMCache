// SPDX-License-Identifier: Apache-2.0

use crate::eviction::{EvictionState, PolicyEvent, PolicyRelease};
use crate::object_key_batch::ObjectKeyBatch;
use crate::object_key_identity::{ObjectKeyData, ObjectKeyIdentity, ObjectKeyRef};
use foldhash::fast::RandomState;
use hashbrown::HashMap as NativeIndex;
use indexmap::{
    map::{raw_entry_v1::RawEntryMut, RawEntryApiV1},
    IndexMap,
};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::BuildHasher;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

// These codes follow lmcache.v1.distributed.error.L1Error.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Code {
    Success = 1,
    Missing = 2,
    NotReadable = 3,
    NotWritable = 4,
    WrongState = 5,
    Locked = 6,
    OutOfMemory = 7,
}

type Outcome = (u32, Option<MemoryHandle>);
type PublicReleases<'py> = (Bound<'py, PyBytes>, Vec<(usize, usize)>);
type ReleasedReads = (Vec<u32>, Vec<(usize, usize)>);

fn outcome(code: Code) -> Outcome {
    (code as u32, None)
}

struct Arena {
    bytes: Option<Vec<u8>>,
    capacity: usize,
    segment: usize,
    free: BTreeMap<usize, usize>,
    used: usize,
}

impl Arena {
    fn allocate(
        arena: &Arc<Mutex<Self>>,
        size: usize,
        alignment: usize,
        layout: Option<Arc<Py<PyAny>>>,
    ) -> Option<Arc<Block>> {
        let extent = size.checked_add(alignment - 1)? & !(alignment - 1);
        let mut allocator = arena.lock().unwrap();
        let (&offset, &available) = allocator.free.iter().find(|(_, len)| **len >= extent)?;
        allocator.free.remove(&offset);
        if available > extent {
            allocator.free.insert(offset + extent, available - extent);
        }
        allocator.used += extent;
        Some(Arc::new(Block {
            arena: Arc::clone(arena),
            offset,
            size,
            extent,
            layout,
            used_size: AtomicUsize::new(size),
        }))
    }

    /// Consume a contiguous run under one allocator lock when the first
    /// eligible range covers this batch. Preserve first-fit placement for
    /// fragmented arenas and keep an independent lease per object.
    fn allocate_batch(
        arena: &Arc<Mutex<Self>>,
        count: usize,
        size: usize,
        alignment: usize,
        layout: Option<Arc<Py<PyAny>>>,
    ) -> Option<Vec<Arc<Block>>> {
        if count == 0 {
            return Some(Vec::new());
        }
        let extent = size.checked_add(alignment - 1)? & !(alignment - 1);
        let total = extent.checked_mul(count)?;
        let mut blocks = Vec::with_capacity(count);
        let offset = {
            let mut allocator = arena.lock().unwrap();
            let (&start, &available) = allocator.free.iter().find(|(_, len)| **len >= extent)?;
            if available < total {
                drop(allocator);
                return (0..count)
                    .map(|_| Self::allocate(arena, size, alignment, layout.clone()))
                    .collect();
            }
            allocator.free.remove(&start);
            if available > total {
                allocator.free.insert(start + total, available - total);
            }
            allocator.used += total;
            start
        };
        for i in 0..count {
            blocks.push(Arc::new(Block {
                arena: arena.clone(),
                offset: offset + i * extent,
                size,
                extent,
                layout: layout.clone(),
                used_size: AtomicUsize::new(size),
            }));
        }
        Some(blocks)
    }

    fn release(&mut self, mut offset: usize, mut extent: usize) {
        self.used -= extent;
        let segment = offset / self.segment;
        if let Some((&previous, &size)) = self.free.range(..offset).next_back() {
            if previous + size == offset && previous / self.segment == segment {
                self.free.remove(&previous);
                offset = previous;
                extent += size;
            }
        }
        let next = offset + extent;
        if next / self.segment == segment {
            if let Some(size) = self.free.remove(&next) {
                extent += size;
            }
        }
        self.free.insert(offset, extent);
    }
}

struct Block {
    arena: Arc<Mutex<Arena>>,
    offset: usize,
    size: usize,
    extent: usize,
    layout: Option<Arc<Py<PyAny>>>,
    used_size: AtomicUsize,
}

impl Drop for Block {
    fn drop(&mut self) {
        self.arena.lock().unwrap().release(self.offset, self.extent);
    }
}

struct WriteState {
    active: bool,
    initialized: bool,
}

struct WriteGrant {
    deadline: Instant,
    state: Mutex<WriteState>,
}

impl WriteGrant {
    fn is_live(&self, now: Instant) -> bool {
        now < self.deadline && self.state.lock().unwrap().active
    }

    fn revoke(&self) {
        self.state.lock().unwrap().active = false;
    }
}

struct ReadGrant {
    epoch: u64,
    remaining: Mutex<usize>,
}

#[derive(Clone)]
enum Access {
    Write(Arc<WriteGrant>),
    Read(Arc<ReadGrant>),
    ExternalRead,
}

/// Keeps the backing bytes reserved even after the index removes the key.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
#[derive(Clone)]
pub(super) struct MemoryHandle {
    block: Arc<Block>,
    access: Access,
}

#[pymethods]
impl MemoryHandle {
    #[getter]
    fn offset(&self) -> usize {
        self.block.offset
    }

    #[getter]
    fn extent(&self) -> usize {
        self.block.extent
    }

    #[getter]
    fn layout(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.block
            .layout
            .as_ref()
            .map(|layout| layout.clone_ref(py))
    }

    #[getter]
    fn used_size(&self) -> usize {
        self.block.used_size.load(Ordering::Relaxed)
    }

    fn set_used_size(&self, size: usize) -> PyResult<()> {
        if self.block.layout.is_none() || size > self.block.extent {
            return Err(PyValueError::new_err("invalid external buffer size"));
        }
        let Access::Write(grant) = &self.access else {
            return Err(PyRuntimeError::new_err("a write handle is required"));
        };
        let state = grant.state.lock().unwrap();
        if !state.active || Instant::now() >= grant.deadline {
            return Err(PyRuntimeError::new_err("no live write reservation"));
        }
        self.block.used_size.store(size, Ordering::Relaxed);
        Ok(())
    }

    fn writer_is_active(&self) -> bool {
        matches!(&self.access, Access::Write(grant) if grant.state.lock().unwrap().active)
    }

    /// Initialize this live staging buffer with exactly its reserved byte length.
    fn write(&self, py: Python<'_>, data: &Bound<'_, PyBytes>) -> PyResult<()> {
        let data = data.as_bytes();
        if data.len() != self.block.size {
            return Err(PyValueError::new_err(
                "data length differs from the reservation",
            ));
        }
        py.detach(|| {
            let Access::Write(grant) = &self.access else {
                return Err(PyRuntimeError::new_err("no live write reservation"));
            };
            let mut state = grant.state.lock().unwrap();
            if !state.active || Instant::now() >= grant.deadline {
                return Err(PyRuntimeError::new_err("no live write reservation"));
            }
            let mut arena = self.block.arena.lock().unwrap();
            let start = self.block.offset;
            let bytes = arena.bytes.as_mut().ok_or_else(|| {
                PyRuntimeError::new_err("external buffers are accessed through their owner")
            })?;
            bytes[start..start + self.block.size].copy_from_slice(data);
            state.initialized = true;
            Ok(())
        })
    }

    /// Copy the bytes from a read handle while retaining its allocation.
    fn read<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        if !matches!(self.access, Access::Read(_) | Access::ExternalRead) {
            return Err(PyRuntimeError::new_err("a read handle is required"));
        }
        PyBytes::new_with(py, self.block.size, |output| {
            py.detach(|| {
                let arena = self.block.arena.lock().unwrap();
                let start = self.block.offset;
                let bytes = arena.bytes.as_ref().ok_or_else(|| {
                    PyRuntimeError::new_err("external buffers are accessed through their owner")
                })?;
                output.copy_from_slice(&bytes[start..start + self.block.size]);
                Ok(())
            })
        })
    }
}

struct Staged {
    // Stable for the lifetime of this index. Still compare the complete
    // identity when the writer publishes after a competing admission.
    location: (usize, u64),
    recency: usize,
    block: Arc<Block>,
    grant: Arc<WriteGrant>,
    temporary: bool,
}

/// Avoid allocating and hashing an inner table for the default tag. Named
/// reservations can coexist and are removed independently in either order.
#[derive(Default)]
struct Writers {
    default: Option<Staged>,
    named: HashMap<String, Staged>,
}

impl Writers {
    fn get(&self, tag: &str) -> Option<&Staged> {
        if tag.is_empty() {
            self.default.as_ref()
        } else {
            self.named.get(tag)
        }
    }

    fn insert(&mut self, tag: &str, entry: Staged) {
        if tag.is_empty() {
            self.default = Some(entry);
        } else {
            self.named.insert(tag.to_owned(), entry);
        }
    }

    fn remove(&mut self, tag: &str) -> Option<Staged> {
        if tag.is_empty() {
            self.default.take()
        } else {
            self.named.remove(tag)
        }
    }

    fn is_empty(&self) -> bool {
        self.default.is_none() && self.named.is_empty()
    }

    fn values(&self) -> impl Iterator<Item = &Staged> {
        self.default.iter().chain(self.named.values())
    }

    fn retain(&mut self, mut keep: impl FnMut(&Staged) -> bool) {
        if self.default.as_ref().is_some_and(|entry| !keep(entry)) {
            self.default = None;
        }
        self.named.retain(|_, entry| keep(entry));
    }
}

/// Slot hints never hold a block or a grant. An ordinal is unique across
/// managers and resets, so even a swap-removal cannot redirect a stale read.
static NEXT_RESIDENT: AtomicU64 = AtomicU64::new(1);

pub(super) struct ReadSlot {
    recency: usize,
    shard: usize,
    row: usize,
    serial: u64,
}

struct Resident {
    recency: usize,
    serial: u64,
    source: Option<Py<PyAny>>,
    block: Arc<Block>,
    temporary: bool,
    readers: usize,
    deadline: Instant,
    epoch: u64,
    prefetched: bool,
}

impl Resident {
    fn is_locked(&self, now: Instant) -> bool {
        self.readers > 0 && now < self.deadline
    }

    fn read_handle(&self, count: usize) -> MemoryHandle {
        let access = if self.block.layout.is_some() {
            Access::ExternalRead
        } else {
            Access::Read(Arc::new(ReadGrant {
                epoch: self.epoch,
                remaining: Mutex::new(count),
            }))
        };
        MemoryHandle {
            block: Arc::clone(&self.block),
            access,
        }
    }

    fn lock_read(&mut self, now: Instant, ttl: Duration, count: usize) {
        if !self.is_locked(now) {
            self.readers = 0;
            self.epoch += 1;
            self.prefetched = false;
        }
        self.readers += count;
        self.deadline = now + ttl;
    }

    fn finish(&mut self, handle: Option<&MemoryHandle>, now: Instant, count: usize) -> Code {
        let Some(MemoryHandle {
            block,
            access: Access::Read(grant),
        }) = handle
        else {
            return Code::WrongState;
        };
        if !Arc::ptr_eq(block, &self.block) || self.epoch != grant.epoch || !self.is_locked(now) {
            return Code::WrongState;
        }
        let mut remaining = grant.remaining.lock().unwrap();
        if count > *remaining {
            return Code::WrongState;
        }
        *remaining -= count;
        self.readers -= count;
        Code::Success
    }
}

const RESIDENT_SHARDS: usize = 64;
type ResidentTable = IndexMap<ObjectKeyData, Resident, RandomState>;

struct ResidentShard {
    entries: ResidentTable,
    prefetched: NativeIndex<ObjectKeyData, (), RandomState>,
}

struct ResidentIndex {
    hash: RandomState,
    shards: [RwLock<ResidentShard>; RESIDENT_SHARDS],
}

impl Default for ResidentIndex {
    fn default() -> Self {
        let hash = RandomState::default();
        Self {
            shards: std::array::from_fn(|_| {
                RwLock::new(ResidentShard {
                    entries: ResidentTable::with_hasher(hash),
                    prefetched: NativeIndex::with_hasher(hash),
                })
            }),
            hash,
        }
    }
}

impl ResidentIndex {
    fn locate(&self, key: ObjectKeyRef<'_>) -> (usize, u64) {
        let hash = self.hash.hash_one(key);
        // Leave the low bucket bits and high SwissTable tag bits available.
        ((hash >> 32) as usize & (RESIDENT_SHARDS - 1), hash)
    }

    fn shard_mut(&mut self, key: ObjectKeyRef<'_>) -> &mut ResidentShard {
        let (shard, _) = self.locate(key);
        self.shards[shard].get_mut().unwrap()
    }

    fn shards_mut(&mut self) -> impl Iterator<Item = &mut ResidentShard> {
        self.shards.iter_mut().map(|shard| shard.get_mut().unwrap())
    }

    fn contains_key(&self, key: &ObjectKeyRef<'_>) -> bool {
        self.contains_at(key, self.locate(*key))
    }

    fn contains_at(&self, key: &ObjectKeyRef<'_>, (shard, hash): (usize, u64)) -> bool {
        self.shards[shard]
            .read()
            .unwrap()
            .entries
            .raw_entry_v1()
            .from_key_hashed_nocheck(hash, key)
            .is_some()
    }

    fn slot_mut(&mut self, slot: &ReadSlot) -> Option<&mut Resident> {
        let entries = &mut self.shards[slot.shard].get_mut().unwrap().entries;
        let (_, entry) = entries.get_index_mut(slot.row)?;
        (entry.serial == slot.serial).then_some(entry)
    }

    fn get_mut(&mut self, key: &ObjectKeyRef<'_>) -> Option<&mut Resident> {
        self.lookup(key, None)
    }

    fn lookup(
        &mut self,
        key: &ObjectKeyRef<'_>,
        capture: Option<&mut Vec<ReadSlot>>,
    ) -> Option<&mut Resident> {
        let (shard, hash) = self.locate(*key);
        match self.shards[shard]
            .get_mut()
            .unwrap()
            .entries
            .raw_entry_mut_v1()
            .from_key_hashed_nocheck(hash, key)
        {
            RawEntryMut::Occupied(row) => {
                if let Some(slots) = capture {
                    if !row.get().temporary {
                        slots.push(ReadSlot {
                            shard,
                            row: row.index(),
                            serial: row.get().serial,
                            recency: row.get().recency,
                        });
                    }
                }
                Some(row.into_mut())
            }
            RawEntryMut::Vacant(_) => None,
        }
    }

    fn publish(
        &mut self,
        key: ObjectKeyData,
        staged: Staged,
        now: Instant,
        source: Option<Py<PyAny>>,
    ) {
        self.admit_if_absent(
            staged.location,
            key,
            Resident {
                serial: NEXT_RESIDENT
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                    .expect("resident ID exhausted"),
                source,
                block: staged.block,
                temporary: staged.temporary,
                recency: staged.recency,
                readers: 0,
                deadline: now,
                epoch: 0,
                prefetched: false,
            },
        );
    }

    fn admit_if_absent(
        &mut self,
        (shard, hash): (usize, u64),
        key: ObjectKeyData,
        value: Resident,
    ) {
        match self.shards[shard]
            .get_mut()
            .unwrap()
            .entries
            .raw_entry_mut_v1()
            .from_key_hashed_nocheck(hash, &key)
        {
            // A competing resident retains both its bytes and reader state.
            RawEntryMut::Occupied(_) => {}
            RawEntryMut::Vacant(row) => {
                row.insert_hashed_nocheck(hash, key, value);
            }
        }
    }

    fn remove_unlocked(
        &mut self,
        key: ObjectKeyRef<'_>,
        now: Instant,
        force: bool,
    ) -> Result<Option<Resident>, Code> {
        let (index, hash) = self.locate(key);
        let shard = self.shards[index].get_mut().unwrap();
        let RawEntryMut::Occupied(row) = shard
            .entries
            .raw_entry_mut_v1()
            .from_key_hashed_nocheck(hash, &key)
        else {
            return Ok(None);
        };
        if !force && row.get().is_locked(now) {
            return Err(Code::Locked);
        }
        let removed = row.swap_remove();
        if !shard.prefetched.is_empty() {
            shard.prefetched.remove(&key);
        }
        Ok(Some(removed))
    }

    fn remove(&mut self, key: &ObjectKeyRef<'_>) {
        let shard = self.shard_mut(*key);
        shard.entries.swap_remove(key);
        shard.prefetched.remove(key);
    }
}

impl ResidentShard {
    fn release(
        &mut self,
        key: ObjectKeyRef<'_>,
        hash: u64,
        count: usize,
        deadline: Option<Instant>,
    ) -> (u32, Option<usize>) {
        let shard = self;
        let now = Instant::now();
        if deadline.is_some_and(|deadline| now >= deadline) {
            return (Code::WrongState as u32, None);
        }
        let RawEntryMut::Occupied(mut row) = shard
            .entries
            .raw_entry_mut_v1()
            .from_key_hashed_nocheck(hash, &key)
        else {
            return (Code::Missing as u32, None);
        };
        let entry = row.get_mut();
        if !entry.is_locked(now) {
            return (Code::WrongState as u32, None);
        }
        entry.readers = entry.readers.saturating_sub(count);
        let unlocked = entry.readers == 0;
        let removed =
            (unlocked && entry.temporary).then(|| entry.block.used_size.load(Ordering::Relaxed));
        if removed.is_some() {
            row.swap_remove();
        }
        if unlocked && !shard.prefetched.is_empty() {
            if let hashbrown::hash_map::RawEntryMut::Occupied(slot) = shard
                .prefetched
                .raw_entry_mut()
                .from_key_hashed_nocheck(hash, &key)
            {
                slot.remove();
            }
        }

        (Code::Success as u32, removed)
    }

    fn track_prefetched(&mut self, key: ObjectKeyRef<'_>, now: Instant) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.prefetched = entry.is_locked(now);
            if entry.prefetched && !self.prefetched.contains_key(&key) {
                self.prefetched.insert(key.into_owned(), ());
            }
        }
    }
}

#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct NativeReadDeadline(Instant);

#[derive(Default)]
struct Index {
    resident: ResidentIndex,
    staging: IndexMap<ObjectKeyData, Writers, RandomState>,
    staging_bytes: usize,
    eviction: Mutex<Option<EvictionState>>,
}

impl Drop for Index {
    fn drop(&mut self) {
        for writers in self.staging.values() {
            for staged in writers.values() {
                staged.grant.revoke();
            }
        }
    }
}

impl Index {
    /// An uncontested default reservation populates the staging index in
    /// request order. Validate the entire plan before removing any entries.
    /// A reordered, partial, expired or competing reservation must instead
    /// produce the original per-key statuses.
    fn publish_default(
        &mut self,
        batch: &ObjectKeyBatch,
        handles: &[Option<MemoryHandle>],
        now: Instant,
        sources: &mut impl Iterator<Item = Py<PyAny>>,
    ) -> bool {
        if self.staging.len() != batch.len() || handles.len() != batch.len() {
            return false;
        }
        for (((owned, writers), key), handle) in self.staging.iter().zip(batch.keys()).zip(handles)
        {
            let Some(staged) = &writers.default else {
                return false;
            };
            let Some(MemoryHandle {
                access: Access::Write(grant),
                ..
            }) = handle
            else {
                return false;
            };
            if !writers.named.is_empty()
                || owned.as_key() != key
                || !Arc::ptr_eq(grant, &staged.grant)
                || now >= grant.deadline
            {
                return false;
            }
        }
        // The registry write lock excludes expiry, deletion and other
        // completions. External grants start initialized. Revocation still
        // synchronizes with users of an exported write handle.
        for (key, writers) in self.staging.drain(..) {
            let staged = writers.default.unwrap();
            staged.grant.revoke();
            self.staging_bytes -= staged.block.size;
            self.resident.publish(key, staged, now, sources.next());
        }
        true
    }

    fn forget_absent_key(&mut self, key: ObjectKeyRef<'_>) {
        if let Some(policy) = self.eviction.get_mut().unwrap().as_mut() {
            if !self.resident.contains_key(&key) && !self.staging.contains_key(&key) {
                policy.remove(key);
            }
        }
    }

    fn is_evictable(&self, key: ObjectKeyRef<'_>, now: Instant) -> bool {
        let (shard, hash) = self.resident.locate(key);
        let resident = self.resident.shards[shard].read().unwrap();
        resident
            .entries
            .raw_entry_v1()
            .from_key_hashed_nocheck(hash, &key)
            .is_some_and(|(_, entry)| !entry.is_locked(now))
            || (!self.staging.is_empty()
                && self
                    .staging
                    .get(&key)
                    .is_some_and(|writers| writers.values().any(|entry| !entry.grant.is_live(now))))
    }

    fn evict(&mut self, key: ObjectKeyRef<'_>, now: Instant) -> Option<PolicyRelease> {
        let staged_before = self.staging_bytes;
        let (code, resident) = self.delete(key, now, false, false);
        let removed = matches!(code, Code::Success);
        // A live reader or writer can keep the key while expired writers are reclaimed.
        (removed || staged_before != self.staging_bytes).then(|| {
            let mut identity = ObjectKeyIdentity::from_data(key.into_owned());
            let size = resident.map(|entry| {
                identity.source = entry.source;
                entry.block.used_size.load(Ordering::Relaxed)
            });
            (identity, removed, size.filter(|_| removed))
        })
    }

    fn discard_expired_writer(&mut self, key: ObjectKeyRef<'_>, tag: &str, now: Instant) -> bool {
        if self.staging.is_empty() {
            return true;
        }
        if let Some(writers) = self.staging.get_mut(&key) {
            if let Some(staged) = writers.get(tag) {
                if staged.grant.is_live(now) {
                    return false;
                }
                staged.grant.revoke();
                self.staging_bytes -= staged.block.size;
                writers.remove(tag);
            }
            if writers.is_empty() {
                self.staging.swap_remove(&key);
                self.forget_absent_key(key);
            }
        }
        true
    }

    fn finish_write(
        &mut self,
        key: ObjectKeyRef<'_>,
        handle: Option<&MemoryHandle>,
        tag: &str,
        now: Instant,
        admit: bool,
        source: Option<Py<PyAny>>,
    ) -> Code {
        let RawEntryMut::Occupied(mut row) = self.staging.raw_entry_mut_v1().from_key(&key) else {
            return Code::Missing;
        };
        let writers = row.get_mut();
        let Some(staged) = writers.get(tag) else {
            return Code::Missing;
        };
        let Some(MemoryHandle {
            access: Access::Write(grant),
            ..
        }) = handle
        else {
            return Code::WrongState;
        };
        if !Arc::ptr_eq(grant, &staged.grant) {
            return Code::WrongState;
        }
        {
            let mut writer = grant.state.lock().unwrap();
            if !writer.active || now >= grant.deadline || (admit && !writer.initialized) {
                return Code::WrongState;
            }
            writer.active = false;
        }
        let staged = writers.remove(tag).unwrap();
        self.staging_bytes -= staged.block.size;
        let released_key = if writers.is_empty() {
            Some(row.swap_remove_entry().0)
        } else {
            None
        };
        if admit {
            self.resident.publish(
                released_key.unwrap_or_else(|| key.into_owned()),
                staged,
                now,
                source,
            );
        }
        if !admit {
            self.forget_absent_key(key);
        }
        Code::Success
    }

    fn delete(
        &mut self,
        key: ObjectKeyRef<'_>,
        now: Instant,
        force: bool,
        clear: bool,
    ) -> (Code, Option<Resident>) {
        let mut removed = false;
        if let Some(writers) = self.staging.get_mut(&key) {
            writers.retain(|staged| {
                if !force && staged.grant.is_live(now) {
                    return true;
                }
                staged.grant.revoke();
                self.staging_bytes -= staged.block.size;
                removed = true;
                false
            });
            if writers.is_empty() {
                self.staging.swap_remove(&key);
            } else if !clear {
                return (Code::Locked, None);
            }
        }
        let size = match self.resident.remove_unlocked(key, now, force) {
            Ok(size) => size,
            Err(code) => return (code, None),
        };
        if removed || size.is_some() {
            // A successful removal leaves no resident to check again.
            if self.staging.is_empty() || !self.staging.contains_key(&key) {
                if let Some(policy) = self.eviction.get_mut().unwrap().as_mut() {
                    policy.remove(key);
                }
            }
            (Code::Success, size)
        } else {
            (Code::Missing, None)
        }
    }
}

/// Exact generations owned by the public default-writer reservation.
/// Lookup and completion still go through the same native state machine.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
struct WriteBatch(Vec<Option<MemoryHandle>>);

/// Native DRAM storage with batched lookup, reservations and allocation.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct RustDramL1 {
    // Writers with cross-key or staging operations take the registry exclusively.
    // Packed reads share it and lock only the shard of the current key.
    state: RwLock<Index>,
    arena: Arc<Mutex<Arena>>,
    alignment: usize,
    write_ttl: Duration,
    read_ttl: Duration,
    external: bool,
}

#[pymethods]
impl RustDramL1 {
    #[new]
    #[pyo3(signature = (capacity, alignment=4096, write_ttl_ms=600_000, read_ttl_ms=300_000, *, external=false, segment=None, eviction="python"))]
    fn new(
        capacity: usize,
        alignment: usize,
        write_ttl_ms: u64,
        read_ttl_ms: u64,
        external: bool,
        segment: Option<usize>,
        eviction: &str,
    ) -> PyResult<Self> {
        let eviction = match eviction {
            "python" => None,
            "rust" => Some(EvictionState::new(false)),
            "queued" => Some(EvictionState::new(true)),
            _ => return Err(PyValueError::new_err("unknown eviction implementation")),
        };
        if capacity == 0 || !alignment.is_power_of_two() {
            return Err(PyValueError::new_err(
                "capacity must be positive and alignment a power of two",
            ));
        }
        let segment = match segment {
            Some(span) if span == 0 || span % alignment != 0 => {
                return Err(PyValueError::new_err(
                    "segment must be a positive multiple of alignment",
                ));
            }
            Some(span) => span,
            None => capacity,
        };
        let free = (0..capacity)
            .step_by(segment)
            .map(|offset| (offset, segment.min(capacity - offset)))
            .collect();
        let bytes = if external {
            None
        } else {
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(capacity)
                .map_err(|_| PyMemoryError::new_err("cannot reserve DRAM arena"))?;
            bytes.resize(capacity, 0);
            Some(bytes)
        };
        let mut state = Index::default();
        state.eviction = Mutex::new(eviction);
        Ok(Self {
            state: RwLock::new(state),
            arena: Arc::new(Mutex::new(Arena {
                bytes,
                capacity,
                segment,
                free,
                used: 0,
            })),
            alignment,
            write_ttl: Duration::from_millis(write_ttl_ms),
            read_ttl: Duration::from_millis(read_ttl_ms),
            external,
        })
    }

    /// Reserve aligned space atomically for the eligible keys in this batch.
    #[allow(clippy::too_many_arguments)] // Preserve the Python API with an optional external layout.
    #[pyo3(signature = (batch, size, temporary, tag="", *, allow_resident=false, layout=None))]
    fn reserve_write(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        size: usize,
        temporary: Vec<bool>,
        tag: &str,
        allow_resident: bool,
        layout: Option<Py<PyAny>>,
    ) -> PyResult<Vec<Outcome>> {
        if self.external != layout.is_some() {
            return Err(PyValueError::new_err("external buffers require a layout"));
        }
        let layout = layout.map(Arc::new);
        if size == 0 || temporary.len() != batch.keys().len() {
            return Err(PyValueError::new_err(
                "positive size and one temporary flag per key required",
            ));
        }
        Ok(py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let mut eligible = Vec::new();
            let mut seen =
                HashSet::with_capacity_and_hasher(temporary.len(), RandomState::default());
            let mut results = vec![outcome(Code::NotWritable); temporary.len()];
            for (position, key) in batch.keys().enumerate() {
                let location = state.resident.locate(key);
                if !seen.insert(key)
                    || (!allow_resident && state.resident.contains_at(&key, location))
                    || !state.discard_expired_writer(key, tag, now)
                {
                    continue;
                }
                eligible.push((position, key, location, usize::MAX));
            }
            let blocks =
                Arena::allocate_batch(&self.arena, eligible.len(), size, self.alignment, layout);
            if let Some(blocks) = blocks {
                state.staging_bytes += blocks.len() * size;
                let deadline = Instant::now() + self.write_ttl;
                if let Some(policy) = state
                    .eviction
                    .get_mut()
                    .unwrap()
                    .as_mut()
                    .filter(|p| !p.queues_events())
                {
                    // Preserve the same reverse order as the queued policy.
                    for (_, key, _, recency) in eligible.iter_mut().rev() {
                        *recency = policy.reserve_position(*key);
                    }
                }
                for ((position, key, location, recency), block) in eligible.into_iter().zip(blocks)
                {
                    let writers = state.staging.entry(key.into_owned()).or_default();
                    let grant = Arc::new(WriteGrant {
                        deadline,
                        state: Mutex::new(WriteState {
                            active: true,
                            initialized: self.external,
                        }),
                    });
                    writers.insert(
                        tag,
                        Staged {
                            location,
                            block: Arc::clone(&block),
                            grant: Arc::clone(&grant),
                            temporary: temporary[position],
                            recency,
                        },
                    );
                    results[position] = (
                        Code::Success as u32,
                        Some(MemoryHandle {
                            block,
                            access: Access::Write(grant),
                        }),
                    );
                }
            } else {
                for (position, _, _, _) in eligible {
                    results[position] = outcome(Code::OutOfMemory);
                }
            }
            if let Some(policy) = state
                .eviction
                .get_mut()
                .unwrap()
                .as_mut()
                .filter(|p| p.queues_events())
            {
                policy.record(
                    "reserved",
                    batch.keys().zip(&results).filter_map(|(key, result)| {
                        (result.0 == Code::Success as u32).then_some(key)
                    }),
                );
            }
            results
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn _reserve_default<'py>(
        &self,
        py: Python<'py>,
        keys: &Bound<'py, PyList>,
        batch: &ObjectKeyBatch,
        size: usize,
        layout: Py<PyAny>,
        errors: &Bound<'py, PyDict>,
        make_view: Py<PyAny>,
        pool: Py<PyAny>,
        owner: usize,
    ) -> PyResult<(Option<Bound<'py, PyDict>>, Option<WriteBatch>)> {
        if keys.len() != batch.len() {
            return Err(PyValueError::new_err("one key per reservation required"));
        }
        let outcomes = self.reserve_write(
            py,
            batch,
            size,
            vec![false; batch.len()],
            "",
            false,
            Some(layout),
        )?;
        // A fully resident batch needs no grants or per-key views. The
        // caller can fill a fresh dictionary from its deduplicated keys.
        if outcomes
            .iter()
            .all(|(code, _)| *code == Code::NotWritable as u32)
        {
            return Ok((None, None));
        }
        let grants = outcomes
            .iter()
            .any(|(_, handle)| handle.is_some())
            .then(|| WriteBatch(outcomes.iter().map(|(_, h)| h.clone()).collect()));
        match crate::read_view::assemble(keys, outcomes, errors, make_view, pool, owner) {
            Ok(rows) => Ok((Some(rows), grants)),
            Err(error) => {
                if let Some(grants) = grants {
                    self.complete_grants(py, batch, &grants.0, "", false, vec![]);
                }
                Err(error)
            }
        }
    }

    /// A duplicate request can be rejected without dismantling the outstanding
    /// completion batch. Partial matches and expired grants need the normal path.
    fn _all_default_busy(&self, batch: &ObjectKeyBatch, size: usize) -> bool {
        let state = self.state.read().unwrap();
        let now = Instant::now();
        size != 0
            && batch.keys().all(|key| {
                state
                    .staging
                    .get(&key)
                    .and_then(|writers| writers.default.as_ref())
                    .is_some_and(|staged| staged.grant.is_live(now))
            })
    }

    fn _finish_default(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        grants: &WriteBatch,
        identities: Vec<Py<PyAny>>,
    ) -> PyResult<Vec<u32>> {
        if batch.len() != grants.0.len()
            || (!identities.is_empty() && identities.len() != batch.len())
        {
            return Err(PyValueError::new_err("one handle per key required"));
        }
        Ok(self.complete_grants(py, batch, &grants.0, "", true, identities))
    }

    /// Commit the supplied writer generations. A racing resident keeps its bytes.
    #[pyo3(signature = (batch, handles, tag=""))]
    fn finish_write(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        handles: Vec<Option<PyRef<'_, MemoryHandle>>>,
        tag: &str,
    ) -> PyResult<Vec<u32>> {
        self.complete_write(py, batch, handles, tag, true)
    }

    /// Commit this batch and lock the winning resident in the same transaction.
    #[pyo3(signature = (batch, handles, read_locks=1, tag=""))]
    fn finish_write_and_reserve_read(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        handles: Vec<Option<PyRef<'_, MemoryHandle>>>,
        read_locks: usize,
        tag: &str,
    ) -> PyResult<Vec<Outcome>> {
        let handles = owned_handles(batch, handles)?;
        let count = read_locks.clamp(1, 128);
        Ok(py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let results: Vec<_> = batch
                .keys()
                .zip(&handles)
                .map(|(key, handle)| {
                    let code = state.finish_write(key, handle.as_ref(), tag, now, true, None);
                    if !matches!(code, Code::Success) {
                        return outcome(code);
                    }
                    // Successful admission leaves this key resident under the same guard.
                    let resident = state.resident.get_mut(&key).expect("committed resident");
                    resident.lock_read(now, self.read_ttl, count);
                    (Code::Success as u32, Some(resident.read_handle(count)))
                })
                .collect();
            if let Some(policy) = state.eviction.get_mut().unwrap().as_mut() {
                policy.record(
                    "created",
                    batch.keys().zip(&results).filter_map(|(key, result)| {
                        (result.0 == Code::Success as u32).then_some(key)
                    }),
                );
            }
            results
        }))
    }

    /// Abort these reservations. Any held handle continues to protect its block.
    #[pyo3(signature = (batch, handles, tag=""))]
    fn finish_write_and_delete(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        handles: Vec<Option<PyRef<'_, MemoryHandle>>>,
        tag: &str,
    ) -> PyResult<Vec<u32>> {
        self.complete_write(py, batch, handles, tag, false)
    }

    /// Take a read grant on each resident key and return its byte handle.
    #[pyo3(signature = (batch, read_locks=1))]
    fn reserve_read(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        read_locks: usize,
    ) -> Vec<Outcome> {
        self.read_outcomes(py, batch, Some(read_locks.clamp(1, 128)))
    }

    /// Capture the cutoff before locking keys, so an old request cannot release
    /// another reader's locks when it waits behind a busy shard.
    fn new_read_deadline(&self) -> NativeReadDeadline {
        NativeReadDeadline(Instant::now() + self.read_ttl)
    }

    /// Lock the uncached suffix through the first miss and touch the full hit prefix.
    fn lookup_prefix(&self, py: Python<'_>, batch: &ObjectKeyBatch, covered: usize) -> usize {
        py.detach(|| {
            let state = self.state.read().unwrap();
            let resident = &state.resident;
            let mut found = 0;
            for key in batch.keys().skip(covered) {
                let (shard, hash) = resident.locate(key);
                let mut shard = resident.shards[shard].write().unwrap();
                let RawEntryMut::Occupied(mut row) = shard
                    .entries
                    .raw_entry_mut_v1()
                    .from_key_hashed_nocheck(hash, &key)
                else {
                    break;
                };
                let entry = row.get_mut();
                let now = Instant::now();
                entry.lock_read(now, self.read_ttl, 1);
                if !entry.prefetched && entry.is_locked(now) {
                    entry.prefetched = true;
                    if let hashbrown::hash_map::RawEntryMut::Vacant(slot) = shard
                        .prefetched
                        .raw_entry_mut()
                        .from_key_hashed_nocheck(hash, &key)
                    {
                        slot.insert_hashed_nocheck(hash, key.into_owned(), ());
                    }
                }
                found += 1;
            }
            if let Some(policy) = state.eviction.lock().unwrap().as_mut() {
                // Recency runs in reverse so earlier chunks survive longer.
                policy.record("touched", batch.keys().take(covered.saturating_add(found)));
            }
            found
        })
    }

    /// Acquire prefetch read locks and return the hit positions in input order.
    fn reserve_prefetch_hits(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        read_locks: usize,
    ) -> Vec<usize> {
        let count = read_locks.clamp(1, 128);
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            batch
                .keys()
                .enumerate()
                .filter_map(|(position, key)| {
                    let entry = state.resident.get_mut(&key)?;
                    entry.lock_read(now, self.read_ttl, count);
                    Some(position)
                })
                .collect()
        })
    }

    /// Undo an unreported reservation without consuming temporary objects.
    fn rollback_prefetch_hits(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        positions: Vec<usize>,
        read_locks: usize,
    ) {
        let count = read_locks.clamp(1, 128);
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            for key in positions.into_iter().filter_map(|pos| batch.get_key(pos)) {
                if let Some(entry) = state.resident.get_mut(&key) {
                    if entry.is_locked(now) {
                        entry.readers = entry.readers.saturating_sub(count);
                    }
                }
            }
        });
    }

    /// Borrow a buffer already protected by a read reservation.
    fn unsafe_read(&self, py: Python<'_>, batch: &ObjectKeyBatch) -> Vec<Outcome> {
        self.read_outcomes(py, batch, None)
    }

    /// Produce a real dictionary without first allocating Python handle and status lists.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(keys,batch,errors,make_view,pool,owner,hot,read_locks=None,cached=None))]
    fn _read_dict<'py>(
        &self,
        py: Python<'py>,
        keys: &Bound<'py, PyList>,
        batch: &ObjectKeyBatch,
        errors: &Bound<'py, PyDict>,
        make_view: Py<PyAny>,
        pool: Py<PyAny>,
        owner: usize,
        hot: bool,
        read_locks: Option<usize>,
        cached: Option<Py<crate::read_view::ReadFrame>>,
    ) -> PyResult<(Bound<'py, PyDict>, Option<Py<crate::read_view::ReadFrame>>)> {
        if keys.len() != batch.len() {
            return Err(PyValueError::new_err("one key per lease required"));
        }
        // Snapshot input before releasing the GIL for the native transaction.
        let captured = keys.get_slice(0, keys.len());
        let count = read_locks.map(|n| n.clamp(1, 128));
        let outcomes = if let Some(frame) = cached {
            if let Some(rows) = frame.get().checkout(&captured)? {
                match self.read_transaction(py, batch, count, Some(frame.get())) {
                    Some(outcomes) => outcomes,
                    None => return Ok((rows, Some(frame))),
                }
            } else {
                self.read_outcomes(py, batch, count)
            }
        } else {
            self.read_outcomes(py, batch, count)
        };
        let rows = crate::read_view::assemble(&captured, outcomes, errors, make_view, pool, owner)?;
        if hot {
            if let Some(frame) = crate::read_view::ReadFrame::capture(&rows, captured.len()) {
                return Ok((rows.copy()?, Some(Py::new(py, frame)?)));
            }
        }
        Ok((rows, None))
    }

    /// Export read results as two arrays to avoid a Python tuple per key.
    #[pyo3(signature = (batch, read_locks=None))]
    fn read_arrays(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        read_locks: Option<usize>,
    ) -> (Vec<u32>, Vec<Option<MemoryHandle>>) {
        let count = read_locks.map(|count| count.clamp(1, 128));
        self.read_outcomes(py, batch, count).into_iter().unzip()
    }

    /// Export ordered leases only when the entire batch is read locked.
    #[pyo3(signature = (batch, deadline=None))]
    fn read_locked_leases(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        deadline: Option<&NativeReadDeadline>,
    ) -> Option<Vec<MemoryHandle>> {
        let deadline = deadline.map(|deadline| deadline.0);
        py.detach(|| {
            let state = self.state.read().unwrap();
            let resident = &state.resident;
            batch
                .keys()
                .map(|key| {
                    let (shard, hash) = resident.locate(key);
                    let shard = resident.shards[shard].read().unwrap();
                    let now = Instant::now();
                    if deadline.is_some_and(|deadline| now >= deadline) {
                        return None;
                    }
                    let (_, entry) = shard
                        .entries
                        .raw_entry_v1()
                        .from_key_hashed_nocheck(hash, &key)?;
                    entry.is_locked(now).then(|| entry.read_handle(0))
                })
                .collect()
        })
    }

    /// Release aggregate locks used by the Python L1 interface.
    /// The second field is the byte length of a deleted temporary object.
    fn finish_read_by_key(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        read_locks: usize,
    ) -> PyResult<Vec<(u32, Option<usize>)>> {
        self.release_reads(py, batch, read_locks, None)
    }

    /// Public ObjectKey calls already serialize on the manager. Borrow the
    /// shards once per transaction. Deadline-sensitive packed requests keep
    /// the concurrent, per-shard path below. Both use the same release logic.
    fn _release_public<'py>(
        &self,
        py: Python<'py>,
        batch: &ObjectKeyBatch,
        read_locks: usize,
    ) -> PyResult<PublicReleases<'py>> {
        if !self.external {
            return Err(PyRuntimeError::new_err(
                "aggregate locks require an external arena",
            ));
        }
        let count = read_locks.clamp(1, 128);
        let (codes, removed) = py.detach(|| {
            let mut state = self.state.write().unwrap();
            let mut codes = Vec::with_capacity(batch.len());
            let mut removed = Vec::new();
            let slots = batch.slots.get();
            for (pos, key) in batch.keys().enumerate() {
                if let Some(slot) = slots.map(|s| &s[pos]) {
                    // Keep the full release path for prefetched and temporary
                    // entries, including removal and observer notifications.
                    if state.resident.shards[slot.shard]
                        .get_mut()
                        .unwrap()
                        .prefetched
                        .is_empty()
                    {
                        if let Some(entry) = state.resident.slot_mut(slot) {
                            let code = if entry.is_locked(Instant::now()) {
                                entry.readers = entry.readers.saturating_sub(count);
                                Code::Success
                            } else {
                                Code::WrongState
                            };
                            codes.push(code as u8);
                            continue;
                        }
                    }
                }
                let (shard, hash) = state.resident.locate(key);
                let (code, size) = state.resident.shards[shard]
                    .get_mut()
                    .unwrap()
                    .release(key, hash, count, None);
                if let Some(size) = size {
                    removed.push((pos, size));
                    state.forget_absent_key(key);
                }
                codes.push(code as u8);
            }
            (codes, removed)
        });
        Ok((PyBytes::new(py, &codes), removed))
    }

    /// Return dense status codes and the positions and sizes of deleted objects.
    #[pyo3(signature = (batch, read_locks, deadline=None))]
    fn finish_read_arrays(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        read_locks: usize,
        deadline: Option<&NativeReadDeadline>,
    ) -> PyResult<ReleasedReads> {
        let outcomes = self.release_reads(py, batch, read_locks, deadline.map(|value| value.0))?;
        let mut codes = Vec::with_capacity(outcomes.len());
        let mut deleted = Vec::new();
        for (position, (code, size)) in outcomes.into_iter().enumerate() {
            codes.push(code);
            if let Some(size) = size {
                deleted.push((position, size));
            }
        }
        Ok((codes, deleted))
    }

    fn residents(&self, py: Python<'_>, batch: &ObjectKeyBatch) -> Vec<Option<usize>> {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            batch
                .keys()
                .map(|key| {
                    state
                        .resident
                        .get_mut(&key)
                        .map(|entry| entry.block.used_size.load(Ordering::Relaxed))
                })
                .collect()
        })
    }

    fn keys(&self, py: Python<'_>) -> Vec<ObjectKeyIdentity> {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let Index {
                resident, staging, ..
            } = &mut *state;
            resident
                .shards_mut()
                .flat_map(|shard| shard.entries.keys())
                .chain(staging.keys())
                .map(|key| ObjectKeyIdentity::from_data(key.as_key().into_owned()))
                .collect()
        })
    }

    /// Revoke expired writers before a caller drops its staging tensor views.
    fn reap_expired_writers(&self, py: Python<'_>, batch: &ObjectKeyBatch, tag: &str) {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            for key in batch.keys() {
                state.discard_expired_writer(key, tag, now);
            }
        });
    }

    fn is_evictable(&self, batch: &ObjectKeyBatch) -> bool {
        let state = self.state.read().unwrap();
        let now = Instant::now();
        batch.keys().any(|key| state.is_evictable(key, now))
    }

    /// Advance recency on explicit L1 touches.
    fn touch_policy_keys(&self, py: Python<'_>, batch: &ObjectKeyBatch) {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            if let Some(policy) = state.eviction.get_mut().unwrap().as_mut() {
                policy.touch(batch);
            }
        });
    }

    /// Drain the policy's event stream, with a snapshot after queue overflow.
    fn poll_policy_events(&self, py: Python<'_>) -> Vec<PolicyEvent> {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let Index {
                eviction, resident, ..
            } = &mut *state;
            eviction
                .get_mut()
                .unwrap()
                .as_mut()
                .filter(|policy| policy.queues_events())
                .map_or_else(Vec::new, |policy| {
                    policy.poll(|key| resident.contains_key(&key))
                })
        })
    }

    /// Apply versioned discard commands without invalidating live reservations.
    fn apply_eviction(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        versions: Vec<u64>,
    ) -> PyResult<Vec<PolicyRelease>> {
        if batch.keys().len() != versions.len() {
            return Err(PyValueError::new_err("one policy version per key required"));
        }
        Ok(py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            batch
                .keys()
                .zip(versions)
                .filter_map(|(key, version)| {
                    let policy = state
                        .eviction
                        .get_mut()
                        .unwrap()
                        .as_ref()
                        .filter(|policy| policy.queues_events())?;
                    (policy.version(key) == Some(version)).then_some(())?;
                    state.evict(key, now)
                })
                .collect()
        }))
    }

    /// Select and discard LRU candidates under the same native index lock.
    fn evict_lru(&self, py: Python<'_>, ratio: f64) -> Vec<PolicyRelease> {
        self.evict_selected(py, ratio, None)
    }

    /// The ratio API returns no keys. Keep the exact same eviction
    /// transaction, but drop its records before translating them to Python.
    fn _evict_unobserved(&self, py: Python<'_>, ratio: f64) -> usize {
        self.evict_selected(py, ratio, None).len()
    }

    fn _evict_count(&self, py: Python<'_>, count: usize) -> Vec<PolicyRelease> {
        self.evict_selected(py, 1.0, Some(count))
    }

    #[pyo3(signature = (ratio, count=None))]
    fn evict_selected(
        &self,
        py: Python<'_>,
        ratio: f64,
        count: Option<usize>,
    ) -> Vec<PolicyRelease> {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let policy_guard = state.eviction.lock().unwrap();
            let Some(policy) = policy_guard
                .as_ref()
                .filter(|policy| !policy.queues_events())
            else {
                return Vec::new();
            };
            if !(ratio > 0.0 && ratio <= 1.0) {
                return Vec::new();
            }
            let now = Instant::now();
            let target = count.unwrap_or_else(|| ((policy.len() as f64 * ratio) as usize).max(1));
            if state.staging.is_empty() {
                drop(policy_guard);
                let index = &mut *state;
                let policy = index.eviction.get_mut().unwrap().as_mut().unwrap();
                return policy
                    .take_oldest(target, |key| {
                        index
                            .resident
                            .remove_unlocked(key, now, false)
                            .ok()
                            .flatten()
                    })
                    .into_iter()
                    .map(|(key, entry)| {
                        let mut identity = ObjectKeyIdentity::from_data(key);
                        identity.source = entry.source;
                        (
                            identity,
                            true,
                            Some(entry.block.used_size.load(Ordering::Relaxed)),
                        )
                    })
                    .collect();
            }
            let candidates: Vec<_> = policy
                .oldest()
                .filter(|&key| state.is_evictable(key, now))
                .take(target)
                .map(ObjectKeyRef::into_owned)
                .collect();
            drop(policy_guard);
            candidates
                .iter()
                .filter_map(|key| state.evict(key.as_key(), now))
                .collect()
        })
    }

    /// Account for all batch keys or just the supplied hit positions.
    #[pyo3(signature = (batch, positions=None))]
    fn track_prefetch_locked(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        positions: Option<Vec<usize>>,
    ) {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let track = |key: ObjectKeyRef<'_>| {
                state.resident.shard_mut(key).track_prefetched(key, now);
            };
            if let Some(positions) = positions {
                positions
                    .into_iter()
                    .filter_map(|pos| batch.get_key(pos))
                    .for_each(track);
            } else {
                batch.keys().for_each(track);
            }
        });
    }

    fn prefetch_locked_bytes(&self, py: Python<'_>) -> usize {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let mut bytes = 0;
            for shard in state.resident.shards_mut() {
                shard.prefetched.retain(|key, _| {
                    if let Some(entry) = shard.entries.get(key) {
                        if entry.prefetched && entry.is_locked(now) {
                            bytes += entry.block.used_size.load(Ordering::Relaxed);
                            return true;
                        }
                    }
                    false
                });
            }
            bytes
        })
    }

    fn status(&self, py: Python<'_>) -> HashMap<&'static str, usize> {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let mut staging_count = 0;
            let mut write_locked = 0;
            let mut temporary = 0;
            for staged in state.staging.values().flat_map(|writers| writers.values()) {
                staging_count += 1;
                write_locked += usize::from(staged.grant.is_live(now));
                temporary += usize::from(staged.temporary);
            }
            let mut read_locked = 0;
            let mut resident_count = 0;
            for shard in state.resident.shards_mut() {
                resident_count += shard.entries.len();
                for entry in shard.entries.values() {
                    read_locked += usize::from(entry.is_locked(now));
                    temporary += usize::from(entry.temporary);
                }
            }
            HashMap::from([
                ("total_object_count", resident_count + staging_count),
                ("staging_object_count", staging_count),
                ("staging_bytes", state.staging_bytes),
                ("temporary_count", temporary),
                ("write_locked_count", write_locked),
                ("read_locked_count", read_locked),
            ])
        })
    }

    /// Release locks associated with these specific grants.
    #[pyo3(signature = (batch, handles, read_locks=1))]
    fn finish_read(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        handles: Vec<Option<PyRef<'_, MemoryHandle>>>,
        read_locks: usize,
    ) -> PyResult<Vec<u32>> {
        if self.external {
            return Err(PyRuntimeError::new_err(
                "external arenas release aggregate locks by key",
            ));
        }
        let handles = owned_handles(batch, handles)?;
        let count = read_locks.clamp(1, 128);
        Ok(py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            batch
                .keys()
                .zip(&handles)
                .map(|(key, handle)| {
                    let Some(entry) = state.resident.get_mut(&key) else {
                        return Code::Missing as u32;
                    };
                    let code = entry.finish(handle.as_ref(), now, count);
                    if matches!(code, Code::Success) && entry.temporary && entry.readers == 0 {
                        state.resident.remove(&key);
                        state.forget_absent_key(key);
                    }
                    code as u32
                })
                .collect()
        }))
    }

    /// Delete resident objects and expired staging entries.
    #[pyo3(signature = (batch, force=false, *, clear=false))]
    fn delete(&self, py: Python<'_>, batch: &ObjectKeyBatch, force: bool, clear: bool) -> Vec<u32> {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            batch
                .keys()
                .map(|key| state.delete(key, now, force, clear).0 as u32)
                .collect()
        })
    }

    /// Report aligned bytes in use, including blocks retained by handles.
    fn memory_usage(&self) -> (usize, usize) {
        let arena = self.arena.lock().unwrap();
        (arena.used, arena.capacity)
    }

    fn staging_bytes(&self) -> usize {
        self.state.write().unwrap().staging_bytes
    }

    fn reset(&self, py: Python<'_>) {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let mut previous = std::mem::take(&mut *state);
            *state.eviction.get_mut().unwrap() = previous.eviction.get_mut().unwrap().take();
            if let Some(policy) = state.eviction.get_mut().unwrap().as_mut() {
                policy.reset();
            }
            drop(previous);
        });
    }

    fn memcheck(&self, py: Python<'_>) -> bool {
        py.detach(|| {
            let arena = self.arena.lock().unwrap();
            arena.used + arena.free.values().sum::<usize>() == arena.capacity
        })
    }
}

impl RustDramL1 {
    fn release_reads(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        read_locks: usize,
        deadline: Option<Instant>,
    ) -> PyResult<Vec<(u32, Option<usize>)>> {
        if !self.external {
            return Err(PyRuntimeError::new_err(
                "aggregate locks require an external arena",
            ));
        }
        let count = read_locks.clamp(1, 128);
        Ok(py.detach(|| {
            let state = self.state.read().unwrap();
            let resident = &state.resident;
            batch
                .keys()
                .map(|key| {
                    let (shard, hash) = resident.locate(key);
                    let mut shard = resident.shards[shard].write().unwrap();
                    let (code, removed) = shard.release(key, hash, count, deadline);
                    drop(shard);
                    if removed.is_some() && !state.staging.contains_key(&key) {
                        if let Some(policy) = state.eviction.lock().unwrap().as_mut() {
                            policy.remove(key);
                        }
                    }
                    (code, removed)
                })
                .collect()
        }))
    }

    fn read_outcomes(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        count: Option<usize>,
    ) -> Vec<Outcome> {
        self.read_transaction(py, batch, count, None)
            .unwrap_or_default()
    }

    /// Recheck every key against the native registry on every call. Until
    /// the first miss or replaced block, the private frame already owns each
    /// exact lease. If one differs, rebuild the preceding successful prefix
    /// without locking it twice, then collect the rest of this transaction.
    fn read_transaction(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        count: Option<usize>,
        frame: Option<&crate::read_view::ReadFrame>,
    ) -> Option<Vec<Outcome>> {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let mut output = frame.is_none().then(|| Vec::with_capacity(batch.len()));
            let slots = batch.slots.get();
            let mut capture =
                (self.external && slots.is_none() && count.is_some() && batch.len() <= 2048)
                    .then(|| Vec::with_capacity(batch.len()));
            for (pos, key) in batch.keys().enumerate() {
                let candidate = slots.and_then(|s| state.resident.slot_mut(&s[pos]));
                let entry = match candidate {
                    Some(current) => Some(current),
                    None => state.resident.lookup(&key, capture.as_mut()),
                };
                let result = match entry {
                    None => outcome(Code::Missing),
                    Some(entry) if count.is_none() && !entry.is_locked(now) => {
                        outcome(Code::NotReadable)
                    }
                    Some(entry) => {
                        if let Some(n) = count {
                            entry.lock_read(now, self.read_ttl, n);
                        }
                        if output.is_none()
                            && frame.is_some_and(|cached| {
                                Arc::ptr_eq(&entry.block, &cached.handle(pos).block)
                            })
                        {
                            continue;
                        }
                        (
                            Code::Success as u32,
                            Some(entry.read_handle(count.unwrap_or(0))),
                        )
                    }
                };
                output
                    .get_or_insert_with(|| {
                        let mut rows = Vec::with_capacity(batch.len());
                        if let Some(cached) = frame {
                            rows.extend(
                                (0..pos).map(|p| {
                                    (Code::Success as u32, Some(cached.handle(p).clone()))
                                }),
                            );
                        }
                        rows
                    })
                    .push(result);
            }
            if let Some(slots) = capture.filter(|v| v.len() == batch.len()) {
                if let Some(policy) = state.eviction.get_mut().unwrap().as_ref() {
                    policy.remember(batch, slots.iter().map(|s| s.recency));
                }
                let _ = batch.slots.set(slots);
            }
            output
        })
    }

    fn complete_write(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        handles: Vec<Option<PyRef<'_, MemoryHandle>>>,
        tag: &str,
        admit: bool,
    ) -> PyResult<Vec<u32>> {
        let handles = owned_handles(batch, handles)?;
        Ok(self.complete_grants(py, batch, &handles, tag, admit, vec![]))
    }

    fn complete_grants(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        handles: &[Option<MemoryHandle>],
        tag: &str,
        admit: bool,
        identities: Vec<Py<PyAny>>,
    ) -> Vec<u32> {
        let mut identities = identities.into_iter();
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let results = if self.external
                && admit
                && tag.is_empty()
                && state.publish_default(batch, handles, now, &mut identities)
            {
                vec![Code::Success as u32; batch.len()]
            } else {
                batch
                    .keys()
                    .zip(handles)
                    .map(|(key, handle)| {
                        state.finish_write(key, handle.as_ref(), tag, now, admit, identities.next())
                            as u32
                    })
                    .collect()
            };
            if let Some(policy) = state.eviction.get_mut().unwrap().as_mut().filter(|_| admit) {
                if results.iter().all(|&code| code == Code::Success as u32)
                    && policy.refresh_tail(batch)
                {
                    return results;
                }
                policy.record(
                    "created",
                    batch.keys().zip(&results).filter_map(|(key, result)| {
                        (*result == Code::Success as u32).then_some(key)
                    }),
                );
            }
            results
        })
    }
}

fn owned_handles(
    batch: &ObjectKeyBatch,
    handles: Vec<Option<PyRef<'_, MemoryHandle>>>,
) -> PyResult<Vec<Option<MemoryHandle>>> {
    if batch.keys().len() != handles.len() {
        return Err(PyValueError::new_err("one handle per key required"));
    }
    Ok(handles.into_iter().map(|h| h.as_deref().cloned()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_blocks_across_fragmented_runs() {
        let arena = Arc::new(Mutex::new(Arena {
            bytes: None,
            capacity: 32,
            segment: 16,
            free: BTreeMap::from([(0, 16), (16, 16)]),
            used: 0,
        }));
        let mut batch = Arena::allocate_batch(&arena, 2, 7, 8, None).unwrap();
        let last = batch.pop().unwrap();
        drop(batch);
        assert!(Arena::allocate_batch(&arena, 4, 8, 8, None).is_none());
        assert_eq!(arena.lock().unwrap().used, 8);
        let more = Arena::allocate_batch(&arena, 3, 8, 8, None).unwrap();
        assert_eq!(
            more.iter().map(|b| b.offset).collect::<Vec<_>>(),
            [0, 16, 24]
        );
        drop(more);
        drop(last);
        assert_eq!(
            arena.lock().unwrap().free,
            BTreeMap::from([(0, 16), (16, 16)])
        );
    }

    #[test]
    fn allocation_and_coalescing_respect_registration_boundaries() {
        let arena = Arc::new(Mutex::new(Arena {
            bytes: None,
            capacity: 24,
            segment: 16,
            free: BTreeMap::from([(0, 16), (16, 8)]),
            used: 0,
        }));
        let first = Arena::allocate(&arena, 16, 8, None).unwrap();
        let second = Arena::allocate(&arena, 8, 8, None).unwrap();
        assert_eq!(first.offset, 0);
        assert_eq!(second.offset, 16);
        drop(first);
        drop(second);
        assert!(Arena::allocate(&arena, 24, 8, None).is_none());
    }

    #[test]
    fn returned_blocks_coalesce_in_both_directions() {
        let arena = Arc::new(Mutex::new(Arena {
            bytes: Some(vec![0; 24]),
            capacity: 24,
            segment: 24,
            free: BTreeMap::from([(0, 24)]),
            used: 0,
        }));
        let left = Arena::allocate(&arena, 4, 8, None).unwrap();
        let middle = Arena::allocate(&arena, 4, 8, None).unwrap();
        let right = Arena::allocate(&arena, 4, 8, None).unwrap();
        assert!(Arena::allocate(&arena, 1, 8, None).is_none());
        drop((left, right, middle));
        let full = Arena::allocate(&arena, 24, 8, None).unwrap();
        assert_eq!((full.offset, full.size), (0, 24));
    }
}
