// SPDX-License-Identifier: Apache-2.0

use crate::eviction::{EvictionState, PolicyEvent, PolicyRelease};
use crate::object_key_batch::ObjectKeyBatch;
use crate::object_key_identity::{ObjectKeyData, ObjectKeyIdentity, ObjectKeyRef};
use crate::read_lease::{LeaseLayout, ReadLease};
use crate::MemoryHandle;
use foldhash::fast::RandomState;
use hashbrown::{hash_map::RawEntryMut as StagingEntry, HashMap as NativeIndex, HashTable};
use indexmap::{
    map::{raw_entry_v1::RawEntryMut, RawEntryApiV1},
    IndexMap,
};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyType, PyWeakrefReference};
use std::borrow::Borrow;
use std::collections::{BTreeMap, HashMap};
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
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

type Outcome<T = DramLease> = (u32, Option<T>);
#[derive(IntoPyObject)]
enum Reader {
    Native(MemoryHandle),
    External(DramLease),
}

// The in-process owner exposes only Step 2's immutable handle. External
// pools keep their offset lease and never allocate a second payload.
fn readers(rows: Vec<Outcome>) -> Vec<Outcome<Reader>> {
    rows.into_iter()
        .map(|(code, lease)| {
            (
                code,
                lease.map(|lease| {
                    let Some(payload) = &lease.block.payload else {
                        return Reader::External(lease);
                    };
                    let allocation = payload.lock().unwrap().clone();
                    let mut handle =
                        MemoryHandle::new(allocation, lease.block.offset, lease.block.size)
                            .expect("validated allocation bounds");
                    handle.grant = Some(lease);
                    Reader::Native(handle)
                }),
            )
        })
        .collect()
}
type PublicReleases<'py> = (Bound<'py, PyBytes>, Vec<(usize, usize)>);
type ObjectLeases<T = ReadLease> = (Vec<u32>, Vec<Option<Py<T>>>);
type ReleasedReads = (Vec<u32>, Vec<(usize, usize)>);

fn outcome(code: Code) -> Outcome {
    (code as u32, None)
}

struct Arena {
    capacity: usize,
    segment: usize,
    free: BTreeMap<usize, usize>,
    used: usize,
}

impl Arena {
    // Plan first-fit runs under one lock, without combining registered
    // segments. No free-list edits are visible on a fragmented OOM.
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
        let mut allocator = arena.lock().unwrap();
        if total > allocator.capacity - allocator.used {
            return None;
        }
        let mut remaining = count;
        let mut runs = Vec::new();
        for (&start, &available) in &allocator.free {
            let n = remaining.min(available / extent);
            if n != 0 {
                runs.push((start, available, n));
                remaining -= n;
                if remaining == 0 {
                    break;
                }
            }
        }
        if remaining != 0 {
            return None;
        }
        for &(start, available, n) in &runs {
            allocator.free.remove(&start);
            let taken = n * extent;
            if available > taken {
                allocator.free.insert(start + taken, available - taken);
            }
        }
        allocator.used += total;
        drop(allocator);

        // Block::drop acquires the arena lock. Keep independent leases even
        // for adjacent slots so one retained view cannot pin the whole run.
        let mut blocks = Vec::with_capacity(count);
        for (start, _, n) in runs {
            for index in 0..n {
                blocks.push(Arc::new(Block {
                    arena: Arc::clone(arena),
                    offset: start + index * extent,
                    size,
                    extent,
                    payload: layout
                        .is_none()
                        .then(|| Box::new(Mutex::new(Arc::default()))),
                    layout: layout.clone(),
                    used_size: AtomicUsize::new(size),
                }));
            }
        }
        Some(blocks)
    }

    #[cfg(test)]
    fn allocate(
        arena: &Arc<Mutex<Self>>,
        size: usize,
        alignment: usize,
        layout: Option<Arc<Py<PyAny>>>,
    ) -> Option<Arc<Block>> {
        Self::allocate_batch(arena, 1, size, alignment, layout)?.pop()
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
    payload: Option<Box<Mutex<Arc<[u8]>>>>,
    used_size: AtomicUsize,
}

impl Block {
    /// Retire at most one contiguous run at a time. A retained lease
    /// prevents extraction, leaving its allocation completely untouched.
    /// Only the final owner can transfer a physical extent into this run.
    fn retire(block: Arc<Self>, pending: &mut Option<Self>, segment: usize) {
        let Some(mut block) = Arc::into_inner(block) else {
            return;
        };
        if let Some(run) = pending {
            if Arc::ptr_eq(&run.arena, &block.arena)
                && run.offset / segment == block.offset / segment
                && (run.offset + run.extent == block.offset
                    || block.offset + block.extent == run.offset)
            {
                run.offset = run.offset.min(block.offset);
                run.extent += std::mem::take(&mut block.extent);
                return;
            }
        }
        // Dropping the previous run returns its extent under one arena lock.
        *pending = Some(block);
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        if self.extent != 0 {
            self.arena.lock().unwrap().release(self.offset, self.extent);
        }
    }
}

struct WriteState {
    active: bool,
    initialized: bool,
}

struct WriteGrant {
    hash: u64,
    serial: u64,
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
#[pyclass(from_py_object, frozen, module = "lmcache.v1.distributed._rust_core")]
#[derive(Clone)]
pub(super) struct DramLease {
    block: Arc<Block>,
    access: Access,
}

type HostRegion = (usize, usize, usize);

#[pyfunction]
pub(super) fn _host_regions(
    handles: Vec<Option<PyRef<'_, DramLease>>>,
    base: usize,
) -> PyResult<Vec<Option<HostRegion>>> {
    handles
        .into_iter()
        .map(|handle| handle.map(|h| h.host_region(base)).transpose())
        .collect()
}

impl DramLease {
    pub(super) fn is_external_reader(&self) -> bool {
        matches!(self.access, Access::ExternalRead)
    }

    pub(super) fn shares_layout(&self, other: &Self) -> bool {
        matches!((&self.block.layout, &other.block.layout),
            (Some(a), Some(b)) if Arc::ptr_eq(a, b))
    }

    fn host_region(&self, base: usize) -> PyResult<HostRegion> {
        let offset = self.offset();
        let ptr = base
            .checked_add(offset)
            .ok_or_else(|| PyValueError::new_err("invalid pool address"))?;
        Ok((ptr, offset, self.used_size()))
    }
}

/// The exact generations issued by one full reservation. The manager
/// discards this snapshot on the first partial completion or replacement.
#[pyclass(module = "lmcache.v1.distributed._rust_core")]
#[derive(Default)]
pub(super) struct WriterBatch(Vec<Option<DramLease>>);

#[pymethods]
impl WriterBatch {
    /// Check the actual live grants without creating a Python handle or
    /// a compatibility view for every retry. Same active bit as the scalar
    /// check. Expiration and revocation belong to the registry operations.
    #[staticmethod]
    fn _all_active(leases: &Bound<'_, PyList>) -> PyResult<bool> {
        for lease in leases.iter() {
            if !crate::read_result::handle(&lease)?.writer_is_active() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[staticmethod]
    fn _writer_rows<'py>(
        keys: &Bound<'py, PyList>,
        objects: &Bound<'py, PyList>,
        success: &Bound<'py, PyAny>,
        ty: &Bound<'py, PyType>,
    ) -> PyResult<Option<crate::result_rows::WriterRows<'py>>> {
        crate::result_rows::Rows::writers(keys, objects, success, ty)
    }

    #[new]
    fn new() -> Self {
        Self::default()
    }
}

/// This vector retains every block across a packed transfer. Compatibility
/// callers can request individual handles without re-running the lookup.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct PackedReads(Vec<DramLease>);

#[pymethods]
impl PackedReads {
    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn handles(&self) -> Vec<DramLease> {
        self.0.clone()
    }

    fn host_regions(&self, base: usize) -> PyResult<Vec<HostRegion>> {
        self.0
            .iter()
            .map(|handle| handle.host_region(base))
            .collect()
    }
}

#[pymethods]
impl DramLease {
    #[getter]
    pub(super) fn offset(&self) -> usize {
        self.block.offset
    }

    #[getter]
    pub(super) fn extent(&self) -> usize {
        self.block.extent
    }

    #[getter]
    fn layout(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let Some(layout) = &self.block.layout else {
            return Ok(None);
        };
        if let Ok(snapshot) = layout.bind(py).cast::<LeaseLayout>() {
            return snapshot.get().materialize(py).map(Some);
        }
        Ok(Some(layout.clone_ref(py)))
    }

    #[getter]
    pub(super) fn used_size(&self) -> usize {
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
            let payload = self.block.payload.as_ref().ok_or_else(|| {
                PyRuntimeError::new_err("external buffers are accessed through their owner")
            })?;
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(self.block.extent)
                .map_err(|_| PyMemoryError::new_err("cannot allocate payload"))?;
            bytes.extend_from_slice(data);
            bytes.resize(self.block.extent, 0);
            *payload.lock().unwrap() = bytes.into();
            state.initialized = true;
            Ok(())
        })
    }
}

struct Staged {
    // The shard and hash seed belong to the same registry until publication.
    location: (usize, u64),
    block: Arc<Block>,
    grant: Arc<WriteGrant>,
    temporary: bool,
}

/// Most keys have one writer. Keep that grant inline and allocate a
/// second table only for writers racing under different tags.
#[derive(Default)]
struct Writers {
    first: Option<(Arc<str>, Staged)>,
    others: HashMap<Arc<str>, Staged>,
}

impl Writers {
    fn get(&self, tag: &str) -> Option<&Staged> {
        match &self.first {
            Some((name, staged)) if name.as_ref() == tag => Some(staged),
            _ => self.others.get(tag),
        }
    }

    fn insert(&mut self, tag: Arc<str>, staged: Staged) {
        debug_assert!(self.get(&tag).is_none());
        if self.first.is_none() {
            self.first = Some((tag, staged));
        } else {
            self.others.insert(tag, staged);
        }
    }

    fn remove(&mut self, tag: &str) -> Option<Staged> {
        if self
            .first
            .as_ref()
            .is_some_and(|(name, _)| name.as_ref() == tag)
        {
            self.first.take().map(|(_, staged)| staged)
        } else {
            self.others.remove(tag)
        }
    }

    fn values(&self) -> impl Iterator<Item = &Staged> {
        self.first
            .iter()
            .map(|(_, staged)| staged)
            .chain(self.others.values())
    }

    fn is_empty(&self) -> bool {
        self.first.is_none() && self.others.is_empty()
    }

    fn retain(&mut self, mut keep: impl FnMut(&Staged) -> bool) {
        if self.first.as_ref().is_some_and(|(_, staged)| !keep(staged)) {
            self.first = None;
        }
        self.others.retain(|_, staged| keep(staged));
    }
}

/// Slot hints never hold a block or a grant. An ordinal is unique across
/// managers and resets, so even a swap-removal cannot redirect a stale read.
static NEXT_RESIDENT: AtomicU64 = AtomicU64::new(1);

pub(super) struct ReadSlot {
    shard: usize,
    row: usize,
    serial: u64,
}

struct Resident {
    serial: u64,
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

    fn read_handle(&self, count: usize) -> DramLease {
        let access = if self.block.layout.is_some() {
            Access::ExternalRead
        } else {
            Access::Read(Arc::new(ReadGrant {
                epoch: self.epoch,
                remaining: Mutex::new(count),
            }))
        };
        DramLease {
            block: Arc::clone(&self.block),
            access,
        }
    }

    fn lock_read(&mut self, now: Instant, ttl: Duration, count: usize) {
        self.lock_until(now, now + ttl, count);
    }

    fn lock_until(&mut self, now: Instant, deadline: Instant, count: usize) {
        if !self.is_locked(now) {
            self.readers = 0;
            self.epoch += 1;
            self.prefetched = false;
        }
        self.readers += count;
        self.deadline = deadline;
    }

    fn finish(&mut self, handle: Option<&DramLease>, now: Instant, count: usize) -> Code {
        let Some(DramLease {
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
    // Sparse positions in entries. Repair the moved position on swap removal.
    prefetched: hashbrown::HashSet<usize, RandomState>,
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
                    prefetched: hashbrown::HashSet::with_hasher(hash),
                })
            }),
            hash,
        }
    }
}

impl ResidentIndex {
    fn locate(&self, key: ObjectKeyRef<'_>) -> (usize, u64) {
        Self::location(self.hash.hash_one(key))
    }

    fn location(hash: u64) -> (usize, u64) {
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

    /// Validate the complete batch before consuming any lock. If an entry
    /// expires during validation, the normal per-row deadline checks decide.
    /// The registry stays exclusive through both passes. No Python objects
    /// are dropped and duplicate rows see the preceding release.
    fn release_planned(&mut self, slots: &[ReadSlot], count: usize) -> Option<Vec<u8>> {
        let mut earliest = None;
        for slot in slots {
            let shard = self.shards[slot.shard].get_mut().unwrap();
            let (_, entry) = shard.entries.get_index(slot.row)?;
            if entry.serial != slot.serial || entry.temporary {
                return None;
            }
            earliest = Some(earliest.map_or(entry.deadline, |d: Instant| d.min(entry.deadline)));
        }
        if Instant::now() >= earliest? {
            return None;
        }
        Some(
            slots
                .iter()
                .map(|slot| {
                    let shard = self.shards[slot.shard].get_mut().unwrap();
                    let (_, entry) = shard.entries.get_index_mut(slot.row).unwrap();
                    if entry.readers == 0 {
                        return Code::WrongState as u8;
                    }
                    entry.readers = entry.readers.saturating_sub(count);
                    if entry.readers == 0 && !shard.prefetched.is_empty() {
                        shard.prefetched.remove(&slot.row);
                    }
                    Code::Success as u8
                })
                .collect(),
        )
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
                        });
                    }
                }
                Some(row.into_mut())
            }
            RawEntryMut::Vacant(_) => None,
        }
    }

    fn admit(
        &mut self,
        key: ObjectKeyRef<'_>,
        owned: Option<ObjectKeyData>,
        staged: Staged,
        now: Instant,
    ) -> bool {
        let (index, hash) = staged.location;
        let shard = self.shards[index].get_mut().unwrap();
        if let RawEntryMut::Vacant(entry) = shard
            .entries
            .raw_entry_mut_v1()
            .from_key_hashed_nocheck(hash, &key)
        {
            let value = Resident {
                serial: staged.grant.serial,
                block: staged.block,
                temporary: staged.temporary,
                readers: 0,
                deadline: now,
                epoch: 0,
                prefetched: false,
            };
            entry.insert_hashed_nocheck(hash, owned.unwrap_or_else(|| key.into_owned()), value);
            true
        } else {
            false
        }
    }

    fn remove_unlocked(
        &mut self,
        key: ObjectKeyRef<'_>,
        now: Instant,
        force: bool,
        location: (usize, u64),
    ) -> Result<Option<Arc<Block>>, Code> {
        let (index, hash) = location;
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
        let slot = row.index();
        let block = row.swap_remove().block;
        shard.forget_slot(slot);
        Ok(Some(block))
    }

    fn remove(&mut self, key: &ObjectKeyRef<'_>) {
        let shard = self.shard_mut(*key);
        if let Some((slot, _, _)) = shard.entries.swap_remove_full(key) {
            shard.forget_slot(slot);
        }
    }
}

impl ResidentShard {
    /// IndexMap moved its old last row to the hole. Remove both old
    /// positions before inserting the new one, even for an expired grant.
    fn forget_slot(&mut self, slot: usize) {
        if self.prefetched.is_empty() {
            return;
        }
        let last = self.entries.len();
        self.prefetched.remove(&slot);
        if last != slot && self.prefetched.remove(&last) {
            self.prefetched.insert(slot);
        }
    }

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
        let slot = row.index();
        if removed.is_some() {
            row.swap_remove();
            shard.forget_slot(slot);
        } else if unlocked && !shard.prefetched.is_empty() {
            shard.prefetched.remove(&slot);
        }

        (Code::Success as u32, removed)
    }

    fn track_prefetched(&mut self, key: ObjectKeyRef<'_>, now: Instant) {
        if let Some((slot, _, entry)) = self.entries.get_full_mut(&key) {
            entry.prefetched = entry.is_locked(now);
            if entry.prefetched {
                self.prefetched.insert(slot);
            }
        }
    }
}

#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct NativeReadDeadline(Instant);

struct Index {
    resident: ResidentIndex,
    staging: NativeIndex<ObjectKeyData, Writers, RandomState>,
    staging_bytes: usize,
    eviction: Mutex<Option<EvictionState>>,
}

impl Default for Index {
    fn default() -> Self {
        let resident = ResidentIndex::default();
        Self {
            staging: NativeIndex::with_hasher(resident.hash),
            resident,
            staging_bytes: 0,
            eviction: Mutex::default(),
        }
    }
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
            || self
                .staging
                .get(&key)
                .is_some_and(|writers| writers.values().any(|entry| !entry.grant.is_live(now)))
    }

    fn evict(&mut self, key: ObjectKeyRef<'_>, now: Instant) -> Option<PolicyRelease> {
        let staged_before = self.staging_bytes;
        let (code, size) = self.delete(key, now, false, false);
        let removed = matches!(code, Code::Success);
        // A live reader or writer can keep the key while expired writers are reclaimed.
        (removed || staged_before != self.staging_bytes).then(|| {
            (
                ObjectKeyIdentity::from_data(key.into_owned()),
                removed,
                size.filter(|_| removed),
            )
        })
    }

    fn discard_expired_writer(&mut self, key: ObjectKeyRef<'_>, tag: &str, now: Instant) -> bool {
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
                self.staging.remove(&key);
                self.forget_absent_key(key);
            }
        }
        true
    }

    fn finish_write(
        &mut self,
        key: ObjectKeyRef<'_>,
        handle: Option<&DramLease>,
        tag: &str,
        now: Instant,
        admit: bool,
    ) -> (Code, bool) {
        // Keep the entry through validation so the last writer can transfer
        // its owned key without a second staging lookup. Other tags remain live.
        // The resident and staging tables share a seed within this index.
        // A grant from a different manager or before reset can have another
        // seed. Retry by key on a miss so wrong-state errors are preserved.
        let hint = handle.and_then(|h| match &h.access {
            Access::Write(grant) => Some(grant.hash),
            _ => None,
        });
        let mut entry = match hint.and_then(|hash| {
            match self
                .staging
                .raw_entry_mut()
                .from_key_hashed_nocheck(hash, &key)
            {
                StagingEntry::Occupied(entry) => Some(entry),
                _ => None,
            }
        }) {
            Some(entry) => entry,
            None => match self.staging.raw_entry_mut().from_key(&key) {
                StagingEntry::Occupied(entry) => entry,
                _ => return (Code::Missing, false),
            },
        };
        let writers = entry.get_mut();
        let Some(staged) = writers.get(tag) else {
            return (Code::Missing, false);
        };
        let Some(DramLease {
            access: Access::Write(grant),
            ..
        }) = handle
        else {
            return (Code::WrongState, false);
        };
        if !Arc::ptr_eq(grant, &staged.grant) {
            return (Code::WrongState, false);
        }
        {
            let mut writer = grant.state.lock().unwrap();
            if !writer.active || now >= grant.deadline || (admit && !writer.initialized) {
                return (Code::WrongState, false);
            }
            writer.active = false;
        }
        let staged = writers.remove(tag).unwrap();
        self.staging_bytes -= staged.block.size;
        // Move the key only when no other tag still needs the staging row.
        let owned = if writers.is_empty() {
            Some(entry.remove_entry().0)
        } else {
            None
        };
        let inserted = if admit {
            self.resident.admit(key, owned, staged, now)
        } else {
            self.forget_absent_key(key);
            false
        };
        (Code::Success, inserted)
    }

    fn delete(
        &mut self,
        key: ObjectKeyRef<'_>,
        now: Instant,
        force: bool,
        clear: bool,
    ) -> (Code, Option<usize>) {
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
                self.staging.remove(&key);
            } else if !clear {
                return (Code::Locked, None);
            }
        }
        let size = match self
            .resident
            .remove_unlocked(key, now, force, self.resident.locate(key))
        {
            Ok(block) => block.map(|b| b.used_size.load(Ordering::Relaxed)),
            Err(code) => return (code, None),
        };
        if removed || size.is_some() {
            // A successful removal leaves no resident to check again.
            if !self.staging.contains_key(&key) {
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
        let mut state = Index::default();
        let eviction = match eviction {
            "python" => None,
            "rust" => Some(EvictionState::new(false, state.resident.hash)),
            "queued" => Some(EvictionState::new(true, state.resident.hash)),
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
        state.eviction = Mutex::new(eviction);
        Ok(Self {
            state: RwLock::new(state),
            arena: Arc::new(Mutex::new(Arena {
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
            let mut seen = HashTable::with_capacity(temporary.len());
            let mut results = vec![outcome(Code::NotWritable); temporary.len()];
            for (position, key) in batch.keys().enumerate() {
                let location = state.resident.locate(key);
                let hash = location.1;
                if (!allow_resident && state.resident.contains_at(&key, location))
                    || seen.find(hash, |other| *other == key).is_some()
                    || !state.discard_expired_writer(key, tag, now)
                {
                    continue;
                }
                // Pre-sized for the full batch, even when every key is unique.
                seen.insert_unique(hash, key, |other| state.resident.locate(*other).1);
                eligible.push((position, key, location));
            }
            let blocks =
                Arena::allocate_batch(&self.arena, eligible.len(), size, self.alignment, layout);
            if let Some(blocks) = blocks {
                state.staging_bytes += blocks.len() * size;
                let deadline = Instant::now() + self.write_ttl;
                let tag: Arc<str> = tag.into();
                // Acquire one globally unique range per reservation. Only
                // admitted rows become visible to read slot validation.
                let first = NEXT_RESIDENT
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                        n.checked_add(eligible.len() as u64)
                    })
                    .expect("resident ID exhausted");
                for (ordinal, ((position, key, location), block)) in
                    eligible.into_iter().zip(blocks).enumerate()
                {
                    let hash = location.1;
                    let writers = match state
                        .staging
                        .raw_entry_mut()
                        .from_key_hashed_nocheck(hash, &key)
                    {
                        StagingEntry::Occupied(entry) => entry.into_mut(),
                        StagingEntry::Vacant(entry) => {
                            entry
                                .insert_hashed_nocheck(hash, key.into_owned(), Writers::default())
                                .1
                        }
                    };
                    let grant = Arc::new(WriteGrant {
                        hash,
                        serial: first + ordinal as u64,
                        deadline,
                        state: Mutex::new(WriteState {
                            active: true,
                            initialized: self.external,
                        }),
                    });
                    writers.insert(
                        Arc::clone(&tag),
                        Staged {
                            location,
                            block: Arc::clone(&block),
                            grant: Arc::clone(&grant),
                            temporary: temporary[position],
                        },
                    );
                    results[position] = (
                        Code::Success as u32,
                        Some(DramLease {
                            block,
                            access: Access::Write(grant),
                        }),
                    );
                }
            } else {
                for (position, _, _) in eligible {
                    results[position] = outcome(Code::OutOfMemory);
                }
            }
            if let Some(policy) = state.eviction.get_mut().unwrap().as_mut() {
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

    /// Keep per-key outcome tuples inside Rust for the manager bridge.
    #[pyo3(signature = (batch, size, temporary, tag, allow_resident, layout))]
    #[allow(clippy::too_many_arguments)]
    fn reserve_writer_arrays(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        size: usize,
        temporary: Vec<bool>,
        tag: &str,
        allow_resident: bool,
        layout: Py<PyAny>,
    ) -> PyResult<(Vec<u32>, Vec<Option<DramLease>>)> {
        Ok(self
            .reserve_write(
                py,
                batch,
                size,
                temporary,
                tag,
                allow_resident,
                Some(layout),
            )?
            .into_iter()
            .unzip())
    }

    /// Keep the exact writer grant inside the returned object. The Python
    /// compatibility view is needed only for tensor/metadata access.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (batch, size, temporary, tag, allow_resident, layout, pool, base, snapshot=None))]
    fn reserve_writer_leases(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        size: usize,
        temporary: Vec<bool>,
        tag: &str,
        allow_resident: bool,
        layout: Py<PyAny>,
        pool: &Bound<'_, PyAny>,
        base: usize,
        snapshot: Option<PyRefMut<'_, WriterBatch>>,
    ) -> PyResult<ObjectLeases<PyAny>> {
        // Resident rejection precedes expiry and staged-writer cleanup
        // in reserve_write. Only shortcut this side-effect-free case. A
        // partial match, contention or invalid input takes the normal path.
        if !allow_resident
            && self.external
            && size > 0
            && temporary.len() == batch.len()
            && (1..=2048).contains(&batch.len())
            && self.state.try_write().is_ok_and(|mut state| {
                batch
                    .keys()
                    .all(|key| state.resident.get_mut(&key).is_some())
            })
        {
            return Ok((vec![Code::NotWritable as u32], Vec::new()));
        }
        let outcomes = self.reserve_write(
            py,
            batch,
            size,
            temporary,
            tag,
            allow_resident,
            Some(layout),
        )?;
        // No grants or admission callbacks on a uniform rejection. Keep
        // the full positional arrays for every mixed or successful batch.
        if let Some((code, None)) = outcomes.first() {
            if outcomes.iter().all(|(c, _)| c == code) {
                return Ok((vec![*code], Vec::new()));
            }
        }
        let (codes, handles): (Vec<_>, Vec<_>) = outcomes.into_iter().unzip();
        let mut leases = Vec::with_capacity(handles.len());
        for handle in &handles {
            let lease = handle
                .as_ref()
                .map(|h| crate::read_result::lease(py, h.clone(), pool, base).map(Bound::unbind));
            match lease.transpose() {
                Ok(value) => leases.push(value),
                Err(error) => {
                    // Roll back only the generations this call acquired.
                    self.complete_write(py, batch, handles, tag, false)?;
                    return Err(error);
                }
            }
        }
        if let Some(mut snapshot) = snapshot {
            snapshot.0 = handles;
        }
        Ok((codes, leases))
    }

    fn _publish_batch(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        snapshot: &mut WriterBatch,
        tag: &str,
    ) -> PyResult<(Vec<u32>, Vec<usize>)> {
        if snapshot.0.len() != batch.len() {
            return Err(PyValueError::new_err("one writer per key required"));
        }
        self.complete_write(py, batch, std::mem::take(&mut snapshot.0), tag, true)
    }

    /// Return the positions where another writer already won admission.
    fn publish_writers(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        handles: Vec<Option<PyRef<'_, DramLease>>>,
        tag: &str,
    ) -> PyResult<(Vec<u32>, Vec<usize>)> {
        self.complete_write(py, batch, owned_handles(batch, handles)?, tag, true)
    }

    /// Return the positions where another writer already won admission.
    fn publish_writer_leases(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        leases: Vec<Option<Py<PyAny>>>,
        tag: &str,
    ) -> PyResult<(Vec<u32>, Vec<usize>)> {
        if leases.len() != batch.keys().len() {
            return Err(PyValueError::new_err("one lease per key required"));
        }
        let handles = leases
            .iter()
            .map(|lease| {
                lease
                    .as_ref()
                    .map(|l| crate::read_result::handle(l.bind(py)))
                    .transpose()
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.complete_write(py, batch, handles, tag, true)
    }

    /// Commit the supplied writer generations. A racing resident keeps its bytes.
    #[pyo3(signature = (batch, handles, tag=""))]
    fn finish_write(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        handles: Vec<Option<PyRef<'_, DramLease>>>,
        tag: &str,
    ) -> PyResult<Vec<u32>> {
        self.complete_write(py, batch, owned_handles(batch, handles)?, tag, true)
            .map(|(codes, _)| codes)
    }

    /// Commit this batch and lock the winning resident in the same transaction.
    #[pyo3(signature = (batch, handles, read_locks=1, tag=""))]
    fn finish_write_and_reserve_read(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        handles: Vec<Option<PyRef<'_, DramLease>>>,
        read_locks: usize,
        tag: &str,
    ) -> PyResult<Vec<Outcome<Reader>>> {
        let handles = owned_handles(batch, handles)?;
        let count = read_locks.clamp(1, 128);
        Ok(readers(py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let results: Vec<_> = batch
                .keys()
                .zip(&handles)
                .map(|(key, handle)| {
                    let (code, _) = state.finish_write(key, handle.as_ref(), tag, now, true);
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
        })))
    }

    /// Abort these reservations. Any held handle continues to protect its block.
    #[pyo3(signature = (batch, handles, tag=""))]
    fn finish_write_and_delete(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        handles: Vec<Option<PyRef<'_, DramLease>>>,
        tag: &str,
    ) -> PyResult<Vec<u32>> {
        self.complete_write(py, batch, owned_handles(batch, handles)?, tag, false)
            .map(|(codes, _)| codes)
    }

    /// Take a read grant on each resident key and return its byte handle.
    #[pyo3(signature = (batch, read_locks=1))]
    fn reserve_read(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        read_locks: usize,
    ) -> Vec<Outcome<Reader>> {
        readers(self.read_outcomes(py, batch, Some(read_locks.clamp(1, 128))))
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
            // A complete lookup can also supply the ordered read plan. No
            // hints cross a slice, a covered prefix or a missing row.
            let mut plan =
                (covered == 0 && batch.len() >= RESIDENT_SHARDS && batch.slots.get().is_none())
                    .then(|| Vec::with_capacity(batch.len().min(4096)));
            for key in batch.keys().skip(covered) {
                let (index, hash) = resident.locate(key);
                let mut shard = resident.shards[index].write().unwrap();
                let RawEntryMut::Occupied(mut row) = shard
                    .entries
                    .raw_entry_mut_v1()
                    .from_key_hashed_nocheck(hash, &key)
                else {
                    break;
                };
                if let Some(slots) = &mut plan {
                    if !row.get().temporary {
                        slots.push(ReadSlot {
                            shard: index,
                            row: row.index(),
                            serial: row.get().serial,
                        });
                    }
                }
                let slot = row.index();
                let entry = row.get_mut();
                let now = Instant::now();
                entry.lock_read(now, self.read_ttl, 1);
                if !entry.prefetched && entry.is_locked(now) {
                    entry.prefetched = true;
                    shard.prefetched.insert(slot);
                }
                found += 1;
            }
            if let Some(slots) = plan {
                if slots.len() == batch.len() {
                    let _ = batch.slots.set(slots);
                }
            }
            if let Some(policy) = state.eviction.lock().unwrap().as_mut() {
                // Recency runs in reverse so earlier chunks survive longer.
                policy.record("touched", batch.keys().take(covered.saturating_add(found)));
            }
            found
        })
    }

    /// Acquire prefetch read locks and return the hit positions in input order.
    fn reserve_prefetch_hits<'py>(
        &self,
        py: Python<'py>,
        batch: &ObjectKeyBatch,
        read_locks: usize,
        notify: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let count = read_locks.clamp(1, 128);
        let grants: Vec<_> = py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            // Ordered reads may reuse these hints only after a full hit.
            // A replacement or move always falls back to the key lookup.
            let mut plan = (batch.slots.get().is_none()
                && batch.len() <= 2048
                && batch.len() >= RESIDENT_SHARDS)
                .then(|| Vec::with_capacity(batch.len()));
            let slots = batch.slots.get();
            let grants: Vec<_> = batch
                .keys()
                .enumerate()
                .filter_map(|(position, key)| {
                    let (index, hash) = state.resident.locate(key);
                    let shard = state.resident.shards[index].get_mut().unwrap();
                    if let Some(hints) = slots {
                        let hint = &hints[position];
                        if let Some((_, entry)) = shard.entries.get_index_mut(hint.row) {
                            if entry.serial == hint.serial {
                                entry.lock_read(now, self.read_ttl, count);
                                return Some((position, hash, hint.row, entry.serial, entry.epoch));
                            }
                        }
                    }
                    let RawEntryMut::Occupied(mut row) = shard
                        .entries
                        .raw_entry_mut_v1()
                        .from_key_hashed_nocheck(hash, &key)
                    else {
                        return None;
                    };
                    let slot = row.index();
                    let entry = row.get_mut();
                    if !entry.temporary {
                        if let Some(capture) = &mut plan {
                            capture.push(ReadSlot {
                                shard: index,
                                row: slot,
                                serial: entry.serial,
                            });
                        }
                    }
                    entry.lock_read(now, self.read_ttl, count);
                    Some((position, hash, slot, entry.serial, entry.epoch))
                })
                .collect();
            if let Some(slots) = plan {
                if slots.len() == batch.len() {
                    let _ = batch.slots.set(slots);
                }
            }
            grants
        });
        if grants.is_empty() {
            return Ok(PyList::empty(py));
        }
        // A listener can re-enter the manager, including replacing a key.
        // Never hold the state mutex during Python dispatch or apply the
        // original reservation to another block or another lock epoch.
        let result = PyList::new(py, grants.iter().map(|grant| grant.0)).and_then(|hits| {
            notify.call1((&hits,))?;
            Ok(hits)
        });
        let failed = result.is_err();
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            for (position, hash, slot, serial, epoch) in grants {
                // The serial identifies this allocation even after a row
                // moves. A new lock on the same allocation changes the epoch.
                let index = ResidentIndex::location(hash).0;
                let shard = state.resident.shards[index].get_mut().unwrap();
                let (slot, entry) = match shard.entries.get_index_mut(slot) {
                    Some((_, row)) if row.serial == serial => (slot, row),
                    _ => {
                        let Some(key) = batch.get_key(position) else {
                            continue;
                        };
                        let Some((moved, _, row)) = shard.entries.get_full_mut(&key) else {
                            continue;
                        };
                        (moved, row)
                    }
                };
                if entry.serial != serial || entry.epoch != epoch || !entry.is_locked(now) {
                    continue;
                }
                if failed {
                    entry.readers = entry.readers.saturating_sub(count);
                } else {
                    entry.prefetched = true;
                    shard.prefetched.insert(slot);
                }
            }
        });
        result
    }

    /// Borrow a buffer already protected by a read reservation.
    fn unsafe_read(&self, py: Python<'_>, batch: &ObjectKeyBatch) -> Vec<Outcome<Reader>> {
        readers(self.read_outcomes(py, batch, None))
    }

    /// Export read results as two arrays to avoid a Python tuple per key.
    #[pyo3(signature = (batch, read_locks=None))]
    fn read_arrays(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        read_locks: Option<usize>,
    ) -> (Vec<u32>, Vec<Option<DramLease>>) {
        let count = read_locks.map(|count| count.clamp(1, 128));
        self.read_outcomes(py, batch, count).into_iter().unzip()
    }

    /// Move the grants directly into the public read objects. No Python
    /// DramLease is created and cloned for every successful position.
    #[pyo3(signature = (batch, pool, base, read_locks=None))]
    fn read_lease_arrays(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        pool: &Bound<'_, PyAny>,
        base: usize,
        read_locks: Option<usize>,
    ) -> PyResult<ObjectLeases> {
        let count = read_locks.map(|count| count.clamp(1, 128));
        let outcomes = self.read_outcomes(py, batch, count);
        // A nonempty code array is required only for mixed or failed reads.
        let codes = if outcomes
            .iter()
            .all(|(code, _)| *code == Code::Success as u32)
        {
            Vec::new()
        } else {
            outcomes.iter().map(|(code, _)| *code).collect()
        };
        let leases = outcomes
            .into_iter()
            .map(|(_, handle)| {
                handle
                    .map(|h| ReadLease::from_handle(py, h, pool.clone().unbind(), base))
                    .transpose()
            })
            .collect::<PyResult<_>>()?;
        Ok((codes, leases))
    }

    /// Consume each grant once, directly in its public result tuple. Build
    /// Python objects only after read_outcomes has released the index lock.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (batch, keys, key_type, errors, pool, base, read_locks=None, order=None))]
    fn read_results<'py>(
        &self,
        batch: &ObjectKeyBatch,
        keys: &Bound<'py, PyList>,
        key_type: &Bound<'py, PyType>,
        errors: &Bound<'py, PyDict>,
        pool: &Bound<'py, PyAny>,
        base: usize,
        read_locks: Option<usize>,
        order: Option<&mut crate::result_rows::ReadOrder>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if keys.len() != batch.len() {
            return Err(PyValueError::new_err(
                "one result key per batch position required",
            ));
        }
        let py = keys.py();
        let error = |code| {
            errors
                .get_item(code)?
                .ok_or_else(|| PyValueError::new_err("unknown L1 status"))
        };
        let success = error(Code::Success as u32)?;
        let count = read_locks.map(|count| count.clamp(1, 128));
        // Only exact, frozen ObjectKey instances can take the shortcut.
        // Subclasses may compute their identity dynamically.
        if count.is_some()
            && batch.slots.get().is_some()
            && batch.requests.get().is_none()
            && keys
                .iter()
                .all(|key| key.get_type_ptr() == key_type.as_type_ptr())
        {
            let refs = keys
                .iter()
                .map(|k| {
                    Ok((
                        PyWeakrefReference::new(&k)?.unbind(),
                        crate::result_rows::identity_hash(&k)?,
                    ))
                })
                .collect::<PyResult<Vec<_>>>()?;
            let _ = batch.requests.set(refs);
        }
        let outcomes = self.read_outcomes(py, batch, count);
        let mut order =
            order.filter(|_| batch.requests.get().is_none() && batch.slots.get().is_some());
        let results = crate::result_rows::Rows::new(py, batch.requests.get(), keys.len())?;
        for (pos, (code, handle)) in outcomes.into_iter().enumerate() {
            if let Some(handle) = handle {
                let lease = crate::read_result::lease(py, handle, pool, base)?;
                let row = crate::result_rows::pair(&success, lease)?;
                if results.try_planned(keys, pos, &row)? {
                    continue;
                }
                let key = keys.get_item(pos)?;
                if let Some(saved) = order.as_deref_mut() {
                    if count.is_some() {
                        saved.capture(pos, &results, &key, &row, key_type)?;
                        continue;
                    }
                    if key.get_type_ptr() == key_type.as_type_ptr()
                        && saved.insert(pos, &results, &key, &row)?
                    {
                        continue;
                    }
                }
                results.insert_key(&key, &row, key_type)?;
            } else {
                results
                    .dict
                    .set_item(keys.get_item(pos)?, (error(code)?, py.None()))?;
            }
        }
        Ok(results.dict)
    }

    #[pyo3(signature = (batch, deadline=None))]
    fn packed_reads(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        deadline: Option<&NativeReadDeadline>,
    ) -> Option<PackedReads> {
        self.read_locked_leases(py, batch, deadline)
            .map(PackedReads)
    }

    /// Keep the ordered transaction identical to packed_reads. Move the
    /// validated grants into individual leases after releasing every shard.
    #[pyo3(signature = (batch, pool, base, deadline=None))]
    fn _ordered_views(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        pool: &Bound<'_, PyAny>,
        base: usize,
        deadline: Option<&NativeReadDeadline>,
    ) -> PyResult<Option<Vec<Py<ReadLease>>>> {
        self.read_locked_leases(py, batch, deadline)
            .map(|handles| {
                handles
                    .into_iter()
                    .map(|h| ReadLease::from_handle(py, h, pool.clone().unbind(), base))
                    .collect()
            })
            .transpose()
    }

    /// Export ordered leases only when the entire batch is read locked.
    #[pyo3(signature = (batch, deadline=None))]
    fn read_locked_leases(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        deadline: Option<&NativeReadDeadline>,
    ) -> Option<Vec<DramLease>> {
        let deadline = deadline.map(|deadline| deadline.0);
        py.detach(|| {
            let state = self.state.read().unwrap();
            let resident = &state.resident;
            // A batch can span every shard. Acquire shared guards once in
            // index order for long scans. Writers take at most one shard at a
            // time or hold the outer write lock. Keep small reads local.
            let guards = (batch.len() >= RESIDENT_SHARDS)
                .then(|| resident.shards.each_ref().map(|lock| lock.read().unwrap()));
            let mut expires = deadline;
            let mut handles = Vec::with_capacity(batch.len().min(4096));
            // Slots are positional hints. A moved or replaced row must
            // resolve through its key, even if the old slot is locked.
            let plan = batch.slots.get();
            for position in 0..batch.len() {
                let planned = guards.as_ref().zip(plan).and_then(|(locked, slots)| {
                    let slot = &slots[position];
                    let (_, entry) = locked[slot.shard].entries.get_index(slot.row)?;
                    (entry.serial == slot.serial).then_some(entry)
                });
                let single;
                let entry = if let Some(entry) = planned {
                    entry
                } else {
                    let key = batch.get_key(position)?;
                    let (shard, hash) = resident.locate(key);
                    let table = if let Some(locked) = &guards {
                        &locked[shard]
                    } else {
                        single = resident.shards[shard].read().unwrap();
                        &single
                    };
                    table
                        .entries
                        .raw_entry_v1()
                        .from_key_hashed_nocheck(hash, &key)?
                        .1
                };
                if entry.readers == 0 {
                    return None;
                }
                expires = Some(expires.map_or(entry.deadline, |d| d.min(entry.deadline)));
                handles.push(entry.read_handle(0));
            }
            // One deadline check covers every row and the request itself.
            // Reject the batch if a lock expired during this scan.
            if expires.is_some_and(|d| Instant::now() >= d) {
                return None;
            }
            Some(handles)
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
        if let Some(slots) = batch.slots.get() {
            let codes = self
                .state
                .try_write()
                .ok()
                .and_then(|mut state| state.resident.release_planned(slots, count));
            if let Some(codes) = codes {
                return Ok((PyBytes::new(py, &codes), Vec::new()));
            }
        }
        let (codes, removed) = py.detach(|| {
            let mut state = self.state.write().unwrap();
            let mut codes = Vec::with_capacity(batch.len());
            let mut removed = Vec::new();
            for (pos, key) in batch.keys().enumerate() {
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

    fn is_evictable(&self, py: Python<'_>, batch: &ObjectKeyBatch) -> bool {
        let check = |state: &Index| {
            let now = Instant::now();
            batch.keys().any(|key| state.is_evictable(key, now))
        };
        if batch.is_short() {
            if let Ok(state) = self.state.try_read() {
                return check(&state);
            }
        }
        py.detach(|| check(&self.state.read().unwrap()))
    }

    /// Advance recency on explicit L1 touches.
    fn touch_policy_keys(&self, py: Python<'_>, batch: &ObjectKeyBatch) {
        self.with_read_index(py, batch, |state| {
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
    #[pyo3(signature = (ratio, *, report=true))]
    fn evict_lru(&self, py: Python<'_>, ratio: f64, report: bool) -> Vec<PolicyRelease> {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let Index {
                eviction,
                resident,
                staging,
                ..
            } = &mut *state;
            let Some(policy) = eviction
                .get_mut()
                .unwrap()
                .as_mut()
                .filter(|policy| !policy.queues_events())
            else {
                return Vec::new();
            };
            if !(ratio > 0.0 && ratio <= 1.0) {
                return Vec::new();
            }
            let now = Instant::now();
            let target = ((policy.len() as f64 * ratio) as usize).max(1);
            if staging.is_empty() {
                let segment = self.arena.lock().unwrap().segment;
                let mut pending = None;
                return policy.evict_residents(target, report, |key, hash| {
                    let block = resident
                        .remove_unlocked(key, now, false, ResidentIndex::location(hash))
                        .ok()??;
                    let size = block.used_size.load(Ordering::Relaxed);
                    Block::retire(block, &mut pending, segment);
                    Some(size)
                });
            }
            // An expired or concurrent writer needs full reconciliation.
            let state = &mut *state;
            let policy = state.eviction.lock().unwrap();
            let candidates: Vec<_> = policy
                .as_ref()
                .unwrap()
                .oldest()
                .filter(|&key| state.is_evictable(key, now))
                .take(target)
                .map(ObjectKeyRef::into_owned)
                .collect();
            drop(policy);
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
                shard.prefetched.retain(|slot| {
                    if let Some((_, entry)) = shard.entries.get_index(*slot) {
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
        if handles.len() != batch.len() {
            return Err(PyValueError::new_err("one handle per key required"));
        }
        let handles: Vec<_> = handles
            .into_iter()
            .map(|h| h.and_then(|h| h.grant.clone()))
            .collect();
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
    fn memory_usage(&self, py: Python<'_>) -> (usize, usize) {
        // Drop the arena guard before reattaching. Python can release the
        // last lease and enter the allocator from a destructor.
        if let Ok(arena) = self.arena.try_lock() {
            return (arena.used, arena.capacity);
        }
        py.detach(|| {
            let arena = self.arena.lock().unwrap();
            (arena.used, arena.capacity)
        })
    }

    /// A contended check is inconclusive. Let complete_write detach and
    /// revalidate in that case, including grants owned by transfer batches.
    fn _staging_empty(&self) -> bool {
        self.state
            .try_read()
            .is_ok_and(|state| state.staging.is_empty())
    }

    fn staging_bytes(&self, py: Python<'_>) -> usize {
        if let Ok(state) = self.state.try_read() {
            return state.staging_bytes;
        }
        py.detach(|| self.state.read().unwrap().staging_bytes)
    }

    fn reset(&self, py: Python<'_>) {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let mut previous = std::mem::take(&mut *state);
            *state.eviction.get_mut().unwrap() = previous.eviction.get_mut().unwrap().take();
            let hash = state.resident.hash;
            if let Some(policy) = state.eviction.get_mut().unwrap().as_mut() {
                policy.reset(hash);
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

    /// A short, previously planned batch already runs under the manager's
    /// Python lock. Avoid handing off the GIL while other callers would just
    /// wait on that same lock. Never wait for the registry with the GIL, and
    /// never drop a Python-owned allocation in the attached fast path.
    fn with_read_index<R: Send>(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        op: impl FnOnce(&mut Index) -> R + Send,
    ) -> R {
        if batch.is_short() && batch.slots.get().is_some() {
            if let Ok(mut state) = self.state.try_write() {
                return op(&mut state);
            }
        }
        py.detach(|| op(&mut self.state.write().unwrap()))
    }

    fn read_outcomes(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        count: Option<usize>,
    ) -> Vec<Outcome> {
        self.with_read_index(py, batch, |state| {
            let now = Instant::now();
            // A public reservation uses one timestamp. Compute its deadline
            // only once and use the original per-row checks for expiration.
            let mut deadline = None;
            let slots = batch.slots.get();
            let mut capture =
                (self.external && count.is_some() && slots.is_none() && batch.len() <= 2048)
                    .then(|| Vec::with_capacity(batch.len()));
            // Avoid decoding variable-width keys on a validated slot hit.
            // A moved or replaced row always falls back to its full key.
            let results = (0..batch.len())
                .map(|pos| {
                    let entry = match slots.and_then(|s| state.resident.slot_mut(&s[pos])) {
                        Some(entry) => Some(entry),
                        None => state
                            .resident
                            .lookup(&batch.get_key(pos).unwrap(), capture.as_mut()),
                    };
                    let Some(entry) = entry else {
                        return outcome(Code::Missing);
                    };
                    if let Some(count) = count {
                        entry.lock_until(
                            now,
                            *deadline.get_or_insert_with(|| now + self.read_ttl),
                            count,
                        );
                    } else if !entry.is_locked(now) {
                        return outcome(Code::NotReadable);
                    }
                    (
                        Code::Success as u32,
                        Some(if self.external {
                            DramLease {
                                block: Arc::clone(&entry.block),
                                access: Access::ExternalRead,
                            }
                        } else {
                            entry.read_handle(count.unwrap_or(0))
                        }),
                    )
                })
                .collect();
            if let Some(slots) = capture.filter(|s| s.len() == batch.len()) {
                let _ = batch.slots.set(slots);
            }
            results
        })
    }

    fn complete_write(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        handles: Vec<Option<impl Borrow<DramLease> + Sync>>,
        tag: &str,
        admit: bool,
    ) -> PyResult<(Vec<u32>, Vec<usize>)> {
        Ok(py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let mut conflicts = Vec::new();
            let results: Vec<_> = batch
                .keys()
                .zip(&handles)
                .enumerate()
                .map(|(position, (key, handle))| {
                    let (code, inserted) = state.finish_write(
                        key,
                        handle.as_ref().map(Borrow::borrow),
                        tag,
                        now,
                        admit,
                    );
                    if admit && !inserted && matches!(code, Code::Success) {
                        conflicts.push(position);
                    }
                    code as u32
                })
                .collect();
            if let Some(policy) = state.eviction.get_mut().unwrap().as_mut().filter(|_| admit) {
                if results.iter().all(|&code| code == Code::Success as u32)
                    && policy.refresh_tail(batch)
                {
                    return (results, conflicts);
                }
                policy.record(
                    "created",
                    batch.keys().zip(&results).filter_map(|(key, result)| {
                        (*result == Code::Success as u32).then_some(key)
                    }),
                );
            }
            (results, conflicts)
        }))
    }
}

fn owned_handles(
    batch: &ObjectKeyBatch,
    handles: Vec<Option<PyRef<'_, DramLease>>>,
) -> PyResult<Vec<Option<DramLease>>> {
    if batch.keys().len() != handles.len() {
        return Err(PyValueError::new_err("one handle per key required"));
    }
    Ok(handles.into_iter().map(|h| h.as_deref().cloned()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retirement_keeps_escaped_blocks_and_segment_boundaries() {
        for reverse in [false, true] {
            let arena = Arc::new(Mutex::new(Arena {
                capacity: 64,
                segment: 32,
                free: BTreeMap::from([(0, 32), (32, 32)]),
                used: 0,
            }));
            let mut slots = Arena::allocate_batch(&arena, 8, 5, 8, None).unwrap();
            let escaped = slots[1].clone();
            if reverse {
                slots.reverse();
            }
            let mut pending = None;
            for slot in slots {
                Block::retire(slot, &mut pending, 32);
            }
            drop(pending);
            assert_eq!(arena.lock().unwrap().used, 8);
            assert_eq!(
                arena.lock().unwrap().free,
                BTreeMap::from([(0, 8), (16, 16), (32, 32)])
            );
            drop(escaped);
            assert_eq!(arena.lock().unwrap().used, 0);
            assert_eq!(
                arena.lock().unwrap().free,
                BTreeMap::from([(0, 32), (32, 32)])
            );
        }
    }

    #[test]
    fn allocation_and_coalescing_respect_registration_boundaries() {
        let arena = Arc::new(Mutex::new(Arena {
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
    fn batch_allocation_skips_holes_without_partial_reservation() {
        let arena = Arc::new(Mutex::new(Arena {
            capacity: 48,
            segment: 24,
            free: BTreeMap::from([(0, 24), (24, 24)]),
            used: 0,
        }));
        let mut slots = Arena::allocate_batch(&arena, 6, 7, 8, None).unwrap();
        slots.retain(|slot| slot.offset == 8);
        // 40 free bytes, but only the last segment has a 16-byte run.
        assert!(Arena::allocate_batch(&arena, 2, 16, 8, None).is_none());
        assert_eq!(arena.lock().unwrap().used, 8);
        let more = Arena::allocate_batch(&arena, 5, 8, 8, None).unwrap();
        assert_eq!(
            more.iter().map(|b| b.offset).collect::<Vec<_>>(),
            [0, 16, 24, 32, 40]
        );
        drop((slots, more));
        assert_eq!(
            arena.lock().unwrap().free,
            BTreeMap::from([(0, 24), (24, 24)])
        );
    }

    #[test]
    fn returned_blocks_coalesce_in_both_directions() {
        let arena = Arc::new(Mutex::new(Arena {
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
