// SPDX-License-Identifier: Apache-2.0

use crate::eviction::{EvictionState, PolicyEvent, PolicyRelease};
use crate::object_key_batch::ObjectKeyBatch;
use crate::object_key_identity::{ObjectKeyData, ObjectKeyIdentity, ObjectKeyRef};
use hashbrown::{HashMap as NativeIndex, HashTable};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::cmp::Reverse;
use std::collections::{hash_map::RandomState, BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque};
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

type Outcome = (u32, Option<MemoryHandle>);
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
    block: Arc<Block>,
    grant: Arc<WriteGrant>,
    temporary: bool,
}

struct Resident {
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

struct ResidentSlot {
    hash: u64,
    key: ObjectKeyData,
    value: Resident,
    tick: u64,
}

#[derive(Default)]
struct ResidentShard {
    table: HashTable<u32>,
    slots: Vec<Option<ResidentSlot>>,
    vacant: Vec<u32>,
    prefetched: HashSet<u32>,
    recency: VecDeque<(u64, u32)>,
}

impl ResidentShard {
    fn find(&self, key: ObjectKeyRef<'_>, hash: u64) -> Option<u32> {
        self.table
            .find(hash, |&id| self.slot(id).key.as_key() == key)
            .copied()
    }

    fn slot(&self, id: u32) -> &ResidentSlot {
        self.slots[id as usize].as_ref().unwrap()
    }

    fn slot_mut(&mut self, id: u32) -> &mut ResidentSlot {
        self.slots[id as usize].as_mut().unwrap()
    }

    fn insert(&mut self, key: ObjectKeyRef<'_>, hash: u64, value: Resident) {
        if self.find(key, hash).is_some() {
            return;
        }
        let slot = Some(ResidentSlot {
            hash,
            key: key.into_owned(),
            value,
            tick: 0,
        });
        let id = if let Some(id) = self.vacant.pop() {
            self.slots[id as usize] = slot;
            id
        } else {
            let id = u32::try_from(self.slots.len()).expect("DRAM shard slot limit");
            self.slots.push(slot);
            id
        };
        let slots = &self.slots;
        self.table
            .insert_unique(hash, id, |&id| slots[id as usize].as_ref().unwrap().hash);
    }

    fn remove(&mut self, id: u32) -> ResidentSlot {
        let hash = self.slot(id).hash;
        self.table
            .find_entry(hash, |&found| found == id)
            .unwrap()
            .remove();
        self.prefetched.remove(&id);
        self.vacant.push(id);
        self.slots[id as usize].take().unwrap()
    }

    fn mark_prefetched(&mut self, id: u32, now: Instant) {
        let entry = &mut self.slot_mut(id).value;
        if entry.is_locked(now) {
            entry.prefetched = true;
            self.prefetched.insert(id);
        }
    }

    fn record(&mut self, id: u32, tick: u64) {
        let slot = self.slot_mut(id);
        if slot.tick >= tick {
            return;
        }
        slot.tick = tick;
        if self.recency.back().is_some_and(|&(last, _)| last > tick) {
            let position = self
                .recency
                .make_contiguous()
                .partition_point(|&(time, _)| time < tick);
            self.recency.insert(position, (tick, id));
        } else {
            self.recency.push_back((tick, id));
        }
    }

    fn prune_recency_front(&mut self) {
        while self.recency.front().is_some_and(|&(tick, id)| {
            self.slots[id as usize]
                .as_ref()
                .is_none_or(|slot| slot.tick != tick)
        }) {
            self.recency.pop_front();
        }
    }

    fn compact_recency(&mut self) {
        if self.recency.len() > self.table.len().saturating_mul(2).max(256) {
            let slots = &self.slots;
            self.recency.retain(|&(tick, id)| {
                slots[id as usize]
                    .as_ref()
                    .is_some_and(|slot| slot.tick == tick)
            });
        }
    }
}

#[derive(Clone, Copy)]
struct Probe<'a> {
    position: usize,
    shard: usize,
    key: ObjectKeyRef<'a>,
    hash: u64,
}

struct ShardPlan<'a> {
    probes: Vec<Probe<'a>>,
    order: Vec<usize>,
    offsets: [usize; RESIDENT_SHARDS + 1],
    occupied: u64,
}

impl<'a> ShardPlan<'a> {
    fn active_shards(&self) -> impl Iterator<Item = usize> {
        let mut occupied = self.occupied;
        std::iter::from_fn(move || {
            if occupied == 0 {
                return None;
            }
            let index = occupied.trailing_zeros() as usize;
            occupied &= occupied - 1;
            Some(index)
        })
    }

    fn group(&self, shard: usize) -> impl DoubleEndedIterator<Item = Probe<'a>> + '_ {
        self.order[self.offsets[shard]..self.offsets[shard + 1]]
            .iter()
            .map(|&i| self.probes[i])
    }
}

struct ResidentIndex {
    hash: RandomState,
    shards: [RwLock<ResidentShard>; RESIDENT_SHARDS],
}

impl Default for ResidentIndex {
    fn default() -> Self {
        let hash = RandomState::new();
        Self {
            shards: std::array::from_fn(|_| RwLock::new(ResidentShard::default())),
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

    fn plan<'a>(&self, keys: impl ExactSizeIterator<Item = ObjectKeyRef<'a>>) -> ShardPlan<'a> {
        let mut counts = [0; RESIDENT_SHARDS];
        let mut occupied = 0;
        let probes: Vec<_> = keys
            .enumerate()
            .map(|(position, key)| {
                let (shard, hash) = self.locate(key);
                counts[shard] += 1;
                occupied |= 1u64 << shard;
                Probe {
                    position,
                    shard,
                    key,
                    hash,
                }
            })
            .collect();
        let mut offsets = [0; RESIDENT_SHARDS + 1];
        for (shard, count) in counts.into_iter().enumerate() {
            offsets[shard + 1] = offsets[shard] + count;
        }
        let mut next = offsets;
        let mut order = vec![0; probes.len()];
        for probe in &probes {
            order[next[probe.shard]] = probe.position;
            next[probe.shard] += 1;
        }
        ShardPlan {
            probes,
            order,
            offsets,
            occupied,
        }
    }

    fn shards_mut(&mut self) -> impl Iterator<Item = &mut ResidentShard> {
        self.shards.iter_mut().map(|shard| shard.get_mut().unwrap())
    }

    fn contains_key(&self, key: &ObjectKeyRef<'_>) -> bool {
        let (shard, hash) = self.locate(*key);
        self.shards[shard]
            .read()
            .unwrap()
            .find(*key, hash)
            .is_some()
    }

    fn contains_exclusive(&mut self, key: &ObjectKeyRef<'_>) -> bool {
        let (index, hash) = self.locate(*key);
        self.shards[index]
            .get_mut()
            .unwrap()
            .find(*key, hash)
            .is_some()
    }

    fn get_mut(&mut self, key: &ObjectKeyRef<'_>) -> Option<&mut Resident> {
        let (index, hash) = self.locate(*key);
        let shard = self.shards[index].get_mut().unwrap();
        let id = shard.find(*key, hash)?;
        Some(&mut shard.slot_mut(id).value)
    }

    fn insert(&mut self, key: ObjectKeyRef<'_>, value: Resident) {
        let (index, hash) = self.locate(key);
        self.shards[index]
            .get_mut()
            .unwrap()
            .insert(key, hash, value);
    }

    fn remove_unlocked(
        &mut self,
        key: ObjectKeyRef<'_>,
        now: Instant,
        force: bool,
    ) -> Result<Option<usize>, Code> {
        let (index, hash) = self.locate(key);
        let shard = self.shards[index].get_mut().unwrap();
        let Some(id) = shard.find(key, hash) else {
            return Ok(None);
        };
        if !force && shard.slot(id).value.is_locked(now) {
            return Err(Code::Locked);
        }
        Ok(Some(
            shard
                .remove(id)
                .value
                .block
                .used_size
                .load(Ordering::Relaxed),
        ))
    }
}

#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct NativeReadDeadline(Instant);

// Most keys have a single in-flight writer. Keep that writer inline and
// allocate a tag table only when multiple generations overlap.
#[derive(Default)]
struct StagedWriters {
    first: Option<(Arc<str>, Staged)>,
    additional: HashMap<Arc<str>, Staged>,
    tick: AtomicU64,
}

impl StagedWriters {
    fn values(&self) -> impl Iterator<Item = &Staged> {
        self.first
            .iter()
            .map(|(_, value)| value)
            .chain(self.additional.values())
    }

    fn get(&self, tag: &str) -> Option<&Staged> {
        if let Some((first, staged)) = &self.first {
            if first.as_ref() == tag {
                return Some(staged);
            }
        }
        self.additional.get(tag)
    }

    fn remove(&mut self, tag: &str) -> Option<Staged> {
        if self
            .first
            .as_ref()
            .is_some_and(|(first, _)| first.as_ref() == tag)
        {
            return self.first.take().map(|(_, staged)| staged);
        }
        self.additional.remove(tag)
    }

    fn insert(&mut self, tag: Arc<str>, value: Staged) {
        if self.first.is_none() {
            self.first = Some((tag, value));
        } else {
            self.additional.insert(tag, value);
        }
    }

    fn retain(&mut self, mut keep: impl FnMut(&Staged) -> bool) {
        if self.first.as_ref().is_some_and(|(_, staged)| !keep(staged)) {
            self.first = None;
        }
        self.additional.retain(|_, staged| keep(staged));
    }

    fn is_empty(&self) -> bool {
        self.first.is_none() && self.additional.is_empty()
    }
}

enum EvictionCandidate {
    Resident { shard: usize, id: u32 },
    Staged(ObjectKeyData),
}

#[derive(Default)]
struct Index {
    resident: ResidentIndex,
    staging: NativeIndex<ObjectKeyData, StagedWriters, RandomState>,
    staging_bytes: usize,
    eviction: Mutex<Option<EvictionState>>,
    native_lru: bool,
    ticks: AtomicU64,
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
    fn ticks_for_batch(&self, len: usize) -> u64 {
        self.ticks.fetch_add(len as u64, Ordering::Relaxed) + 1
    }

    fn record_policy<'a>(
        &mut self,
        kind: &'static str,
        keys: impl DoubleEndedIterator<Item = ObjectKeyRef<'a>>,
    ) {
        if !self.native_lru {
            if let Some(policy) = self.eviction.get_mut().unwrap().as_mut() {
                policy.record(kind, keys);
            }
            return;
        }

        // Exclusive registry ownership makes these batches atomic with respect
        // to other mutations. Retain the earliest chunks within each request.
        let mut tick = *self.ticks.get_mut();
        for key in keys.rev() {
            tick += 1;
            let (index, hash) = self.resident.locate(key);
            let shard = self.resident.shards[index].get_mut().unwrap();
            if let Some(id) = shard.find(key, hash) {
                shard.record(id, tick);
                shard.compact_recency();
            } else if let Some(writers) = self.staging.get_mut(&key) {
                *writers.tick.get_mut() = tick;
            }
        }
        *self.ticks.get_mut() = tick;
    }

    fn native_eviction_candidates(&mut self, ratio: f64, now: Instant) -> Vec<EvictionCandidate> {
        // Staging-only entries lack a resident slot and retain their own tick.
        let mut staged_count = 0;
        let mut staged_candidates: Vec<_> = self
            .staging
            .iter()
            .filter_map(|(key, writers)| {
                let tick = writers.tick.load(Ordering::Relaxed);
                if tick == 0 {
                    return None;
                }
                staged_count += 1;
                writers
                    .values()
                    .any(|entry| !entry.grant.is_live(now))
                    .then_some((tick, key))
            })
            .collect();
        staged_candidates.sort_unstable_by_key(|&(tick, _)| tick);
        let mut staged_candidates = staged_candidates.into_iter().peekable();
        let mut streams = self.resident.shards.each_mut().map(|lock| {
            let shard = lock.get_mut().unwrap();
            shard.compact_recency();
            shard.prune_recency_front();
            shard
        });
        let count = staged_count + streams.iter().map(|shard| shard.table.len()).sum::<usize>();
        let target = ((count as f64 * ratio) as usize).max(1);
        let mut heap = BinaryHeap::new();
        let mut offsets = [0; RESIDENT_SHARDS];
        let advance = |shard: &mut ResidentShard, offset: &mut usize| {
            while let Some(&(tick, id)) = shard.recency.get(*offset) {
                *offset += 1;
                if shard.slots[id as usize].as_ref().is_some_and(|slot| {
                    slot.tick == tick
                        && (!slot.value.is_locked(now)
                            || self.staging.get(&slot.key.as_key()).is_some_and(|writers| {
                                writers.values().any(|entry| !entry.grant.is_live(now))
                            }))
                }) {
                    return Some((tick, id));
                }
            }
            None
        };
        for (index, shard) in streams.iter_mut().enumerate() {
            if let Some((tick, id)) = advance(shard, &mut offsets[index]) {
                heap.push(Reverse((tick, index, id)));
            }
        }
        let mut selected = Vec::new();
        while selected.len() < target {
            if let Some(&(staged_tick, _)) = staged_candidates.peek() {
                if heap
                    .peek()
                    .is_none_or(|&Reverse((tick, _, _))| staged_tick < tick)
                {
                    selected.push(EvictionCandidate::Staged(
                        staged_candidates.next().unwrap().1.as_key().into_owned(),
                    ));
                    continue;
                }
            }
            let Some(Reverse((_, index, id))) = heap.pop() else {
                break;
            };
            let shard = &mut streams[index];
            selected.push(EvictionCandidate::Resident { shard: index, id });
            if let Some((tick, id)) = advance(shard, &mut offsets[index]) {
                heap.push(Reverse((tick, index, id)));
            }
        }
        selected
    }

    fn evict_candidate(
        &mut self,
        candidate: EvictionCandidate,
        now: Instant,
    ) -> Option<PolicyRelease> {
        match candidate {
            EvictionCandidate::Staged(key) => self.evict(key.as_key(), now),
            EvictionCandidate::Resident { shard, id } => {
                let resident = self.resident.shards[shard].get_mut().unwrap();
                if !self.staging.is_empty()
                    && self.staging.contains_key(&resident.slot(id).key.as_key())
                {
                    let key = resident.slot(id).key.as_key().into_owned();
                    return self.evict(key.as_key(), now);
                }
                let slot = resident.remove(id);
                let size = slot.value.block.used_size.load(Ordering::Relaxed);
                Some((ObjectKeyIdentity::from_data(slot.key), true, Some(size)))
            }
        }
    }

    fn lookup_grouped(
        &self,
        batch: &ObjectKeyBatch,
        covered: usize,
        ttl: Duration,
    ) -> Option<usize> {
        let plan = self.resident.plan(batch.keys());
        let mut slots = vec![None; plan.probes.len()];
        let mut end = slots.len();
        // A permanent slot cannot disappear while the shared registry guard is
        // held. Temporary slots use the ordered path because a concurrent FREE
        // can remove them without taking the registry exclusively.
        for index in plan.active_shards() {
            let shard = self.resident.shards[index].read().unwrap();
            for probe in plan.group(index) {
                if probe.position >= end {
                    break;
                }
                if let Some(id) = shard.find(probe.key, probe.hash) {
                    if shard.slot(id).value.temporary {
                        return None;
                    }
                    slots[probe.position] = Some(id);
                } else if probe.position >= covered {
                    end = probe.position;
                } else {
                    return None;
                }
            }
        }
        let first_tick = self.ticks_for_batch(end);
        for index in plan.active_shards() {
            if plan.group(index).next().unwrap().position >= end {
                continue;
            }
            let mut shard = self.resident.shards[index].write().unwrap();
            let now = Instant::now();
            for probe in plan
                .group(index)
                .rev()
                .skip_while(|probe| probe.position >= end)
            {
                let id = slots[probe.position].unwrap();
                if probe.position >= covered {
                    let entry = &mut shard.slot_mut(id).value;
                    entry.lock_read(now, ttl, 1);
                    if !entry.prefetched {
                        shard.mark_prefetched(id, now);
                    }
                }
                shard.record(id, first_tick + (end - probe.position - 1) as u64);
            }
            shard.compact_recency();
        }
        Some(end.saturating_sub(covered))
    }

    fn touch_resident(&self, batch: &ObjectKeyBatch, end: usize) {
        let first_tick = self.ticks_for_batch(end);
        let plan = self.resident.plan(batch.keys().take(end));
        for index in plan.active_shards() {
            let mut shard = self.resident.shards[index].write().unwrap();
            for probe in plan.group(index).rev() {
                let tick = first_tick + (end - probe.position - 1) as u64;
                if let Some(id) = shard.find(probe.key, probe.hash) {
                    shard.record(id, tick);
                } else if let Some(writers) = self.staging.get(&probe.key) {
                    writers.tick.fetch_max(tick, Ordering::Relaxed);
                }
            }
            shard.compact_recency();
        }
    }

    fn forget_absent_key(&mut self, key: ObjectKeyRef<'_>) {
        if !self.staging.contains_key(&key) {
            if let Some(policy) = self.eviction.get_mut().unwrap().as_mut() {
                if !self.resident.contains_exclusive(&key) {
                    policy.remove(key);
                }
            }
        }
    }

    fn is_evictable(&self, key: ObjectKeyRef<'_>, now: Instant) -> bool {
        let (shard, hash) = self.resident.locate(key);
        let resident = self.resident.shards[shard].read().unwrap();
        resident
            .find(key, hash)
            .is_some_and(|id| !resident.slot(id).value.is_locked(now))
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
        handle: Option<&MemoryHandle>,
        tag: &str,
        now: Instant,
        admit: bool,
    ) -> Code {
        let Some(writers) = self.staging.get_mut(&key) else {
            return Code::Missing;
        };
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
        if writers.is_empty() {
            self.staging.remove(&key);
        } else if admit {
            *writers.tick.get_mut() = 0;
        }
        if admit {
            self.resident.insert(
                key,
                Resident {
                    block: staged.block,
                    temporary: staged.temporary,
                    readers: 0,
                    deadline: now,
                    epoch: 0,
                    prefetched: false,
                },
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
        let size = match self.resident.remove_unlocked(key, now, force) {
            Ok(size) => size,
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
        let native_lru = eviction == "rust";
        let eviction = match eviction {
            "python" => None,
            "rust" => None,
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
        state.native_lru = native_lru;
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
            let mut seen = HashSet::with_capacity(temporary.len());
            let mut results = vec![outcome(Code::NotWritable); temporary.len()];
            for (position, key) in batch.keys().enumerate() {
                if !seen.insert(key)
                    || (!allow_resident && state.resident.contains_key(&key))
                    || !state.discard_expired_writer(key, tag, now)
                {
                    continue;
                }
                eligible.push((position, key));
            }
            let blocks: Option<Vec<_>> = eligible
                .iter()
                .map(|_| Arena::allocate(&self.arena, size, self.alignment, layout.clone()))
                .collect();
            if let Some(blocks) = blocks {
                state.staging_bytes += blocks.len() * size;
                let deadline = Instant::now() + self.write_ttl;
                let writer_tag: Arc<str> = Arc::from(tag);
                for ((position, key), block) in eligible.into_iter().zip(blocks) {
                    let writers = state.staging.entry(key.into_owned()).or_default();
                    let grant = Arc::new(WriteGrant {
                        deadline,
                        state: Mutex::new(WriteState {
                            active: true,
                            initialized: self.external,
                        }),
                    });
                    writers.insert(
                        Arc::clone(&writer_tag),
                        Staged {
                            block: Arc::clone(&block),
                            grant: Arc::clone(&grant),
                            temporary: temporary[position],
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
                for (position, _) in eligible {
                    results[position] = outcome(Code::OutOfMemory);
                }
            }
            state.record_policy(
                "reserved",
                batch
                    .keys()
                    .zip(&results)
                    .filter_map(|(key, result)| (result.0 == Code::Success as u32).then_some(key)),
            );
            results
        }))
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
                    let code = state.finish_write(key, handle.as_ref(), tag, now, true);
                    if !matches!(code, Code::Success) {
                        return outcome(code);
                    }
                    // Successful admission leaves this key resident under the same guard.
                    let resident = state.resident.get_mut(&key).expect("committed resident");
                    resident.lock_read(now, self.read_ttl, count);
                    (Code::Success as u32, Some(resident.read_handle(count)))
                })
                .collect();
            state.record_policy(
                "created",
                batch
                    .keys()
                    .zip(&results)
                    .filter_map(|(key, result)| (result.0 == Code::Success as u32).then_some(key)),
            );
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
            if state.native_lru && batch.keys().len() >= 32 {
                if let Some(found) = state.lookup_grouped(batch, covered, self.read_ttl) {
                    return found;
                }
            }
            let resident = &state.resident;
            let mut found = 0;
            for key in batch.keys().skip(covered) {
                let (shard, hash) = resident.locate(key);
                let mut shard = resident.shards[shard].write().unwrap();
                let Some(id) = shard.find(key, hash) else {
                    break;
                };
                let now = Instant::now();
                let entry = &mut shard.slot_mut(id).value;
                entry.lock_read(now, self.read_ttl, 1);
                if !entry.prefetched {
                    shard.mark_prefetched(id, now);
                }
                found += 1;
            }
            let end = batch.keys().len().min(covered.saturating_add(found));
            if state.native_lru {
                state.touch_resident(batch, end);
            } else if let Some(policy) = state.eviction.lock().unwrap().as_mut() {
                policy.record("touched", batch.keys().take(end));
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
            let plan = resident.plan(batch.keys());
            let mut result: Vec<_> = (0..plan.probes.len()).map(|_| None).collect();
            for index in plan.active_shards() {
                let shard = resident.shards[index].read().unwrap();
                let now = Instant::now();
                if deadline.is_some_and(|deadline| now >= deadline) {
                    return None;
                }
                for probe in plan.group(index) {
                    let id = shard.find(probe.key, probe.hash)?;
                    let entry = &shard.slot(id).value;
                    if !entry.is_locked(now) {
                        return None;
                    }
                    result[probe.position] = Some(entry.read_handle(0));
                }
            }
            result.into_iter().collect()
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
                .flat_map(|shard| shard.slots.iter().flatten().map(|slot| &slot.key))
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
            let state = self.state.read().unwrap();
            if state.native_lru {
                state.touch_resident(batch, batch.keys().len());
            } else if let Some(policy) = state.eviction.lock().unwrap().as_mut() {
                policy.record("touched", batch.keys());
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
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            if !state.native_lru || !(ratio > 0.0 && ratio <= 1.0) {
                return Vec::new();
            }
            let now = Instant::now();
            let candidates = state.native_eviction_candidates(ratio, now);
            candidates
                .into_iter()
                .filter_map(|candidate| state.evict_candidate(candidate, now))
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
                let (index, hash) = state.resident.locate(key);
                let shard = state.resident.shards[index].get_mut().unwrap();
                if let Some(id) = shard.find(key, hash) {
                    shard.mark_prefetched(id, now);
                }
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
                let slots = &mut shard.slots;
                shard.prefetched.retain(|&id| {
                    let entry = &mut slots[id as usize].as_mut().unwrap().value;
                    if entry.is_locked(now) {
                        bytes += entry.block.used_size.load(Ordering::Relaxed);
                        true
                    } else {
                        entry.prefetched = false;
                        false
                    }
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
                resident_count += shard.table.len();
                for entry in shard.slots.iter().flatten().map(|slot| &slot.value) {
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
                        let (index, hash) = state.resident.locate(key);
                        let shard = state.resident.shards[index].get_mut().unwrap();
                        let slot = shard.remove(shard.find(key, hash).unwrap());
                        if let Some(writers) = state.staging.get_mut(&key) {
                            *writers.tick.get_mut() = slot.tick;
                        }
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
            state.native_lru = previous.native_lru;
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
            let plan = resident.plan(batch.keys());
            let mut result = vec![(Code::WrongState as u32, None); plan.probes.len()];
            let mut removed_keys = Vec::new();
            for index in plan.active_shards() {
                let mut shard = resident.shards[index].write().unwrap();
                let now = Instant::now();
                if deadline.is_some_and(|deadline| now >= deadline) {
                    continue;
                }
                for probe in plan.group(index) {
                    let Some(id) = shard.find(probe.key, probe.hash) else {
                        result[probe.position].0 = Code::Missing as u32;
                        continue;
                    };
                    let entry = &mut shard.slot_mut(id).value;
                    if !entry.is_locked(now) {
                        continue;
                    }
                    entry.readers = entry.readers.saturating_sub(count);
                    let unlocked = entry.readers == 0;
                    let removed = (unlocked && entry.temporary)
                        .then(|| entry.block.used_size.load(Ordering::Relaxed));
                    if removed.is_some() {
                        let slot = shard.remove(id);
                        if let Some(writers) = state.staging.get(&probe.key) {
                            writers.tick.fetch_max(slot.tick, Ordering::Relaxed);
                        } else {
                            removed_keys.push(probe.key);
                        }
                    } else if unlocked && entry.prefetched {
                        entry.prefetched = false;
                        shard.prefetched.remove(&id);
                    }
                    result[probe.position] = (Code::Success as u32, removed);
                }
            }
            if !removed_keys.is_empty() {
                if let Some(policy) = state.eviction.lock().unwrap().as_mut() {
                    for key in removed_keys {
                        policy.remove(key);
                    }
                }
            }
            result
        }))
    }

    fn read_outcomes(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        count: Option<usize>,
    ) -> Vec<Outcome> {
        py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            batch
                .keys()
                .map(|key| {
                    let Some(entry) = state.resident.get_mut(&key) else {
                        return outcome(Code::Missing);
                    };
                    if let Some(count) = count {
                        entry.lock_read(now, self.read_ttl, count);
                    } else if !entry.is_locked(now) {
                        return outcome(Code::NotReadable);
                    }
                    (
                        Code::Success as u32,
                        Some(entry.read_handle(count.unwrap_or(0))),
                    )
                })
                .collect()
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
        Ok(py.detach(|| {
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let results: Vec<_> = batch
                .keys()
                .zip(&handles)
                .map(|(key, handle)| {
                    state.finish_write(key, handle.as_ref(), tag, now, admit) as u32
                })
                .collect();
            if admit {
                state.record_policy(
                    "created",
                    batch.keys().zip(&results).filter_map(|(key, result)| {
                        (*result == Code::Success as u32).then_some(key)
                    }),
                );
            }
            results
        }))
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
