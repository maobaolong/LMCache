// SPDX-License-Identifier: Apache-2.0

use crate::eviction::{EvictionState, PolicyEvent, PolicyRelease};
use crate::object_key_batch::ObjectKeyBatch;
use crate::object_key_identity::{ObjectKeyData, ObjectKeyIdentity, ObjectKeyRef};
use hashbrown::HashTable;
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::cmp::Reverse;
use std::collections::{hash_map::RandomState, BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque};
use std::hash::BuildHasher;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};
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
type HostRegionColumns = (Py<PyBytes>, Py<PyBytes>, Py<PyBytes>);
type ReleasedReads = (Vec<u32>, Vec<(usize, usize)>);
type PackedReadResults = (Vec<u8>, Vec<(usize, usize)>);
type ReadStatusBytes = (Py<PyBytes>, Vec<(usize, usize)>);

fn outcome(code: Code) -> Outcome {
    (code as u32, None)
}

const BLOCK_REUSE_LIMIT: usize = 2048;

struct Arena {
    bytes: Option<Vec<u8>>,
    capacity: usize,
    segment: usize,
    free: BTreeMap<usize, usize>,
    used: usize,
    recycled: Vec<Arc<Block>>,
}

impl Arena {
    fn allocate_batch(
        arena: &Arc<Mutex<Self>>,
        size: usize,
        alignment: usize,
        layout: Option<&Arc<Py<PyAny>>>,
        count: usize,
    ) -> Option<Vec<Arc<Block>>> {
        let extent = size.checked_add(alignment - 1)? & !(alignment - 1);
        let mut allocator = arena.lock().unwrap();
        let mut remaining = count;
        let mut ranges = Vec::new();
        while remaining != 0 {
            let Some((&offset, &available)) =
                allocator.free.iter().find(|(_, len)| **len >= extent)
            else {
                for (offset, cells) in ranges {
                    allocator.release(offset, cells * extent);
                }
                return None;
            };
            let cells = remaining.min(available / extent);
            let used = extent * cells;
            allocator.free.remove(&offset);
            if available > used {
                allocator.free.insert(offset + used, available - used);
            }
            allocator.used += used;
            ranges.push((offset, cells));
            remaining -= cells;
        }
        let split = allocator.recycled.len().saturating_sub(count);
        let mut recycled = allocator.recycled.split_off(split);
        drop(allocator);
        Some(
            ranges
                .into_iter()
                .flat_map(|(offset, cells)| {
                    (0..cells).map(move |position| offset + position * extent)
                })
                .map(|offset| {
                    let block = Block {
                        arena: Some(Arc::clone(arena)),
                        offset,
                        size,
                        extent,
                        layout: layout.cloned(),
                        used_size: AtomicUsize::new(size),
                    };
                    if let Some(mut recycled) = recycled.pop() {
                        *Arc::get_mut(&mut recycled).unwrap() = block;
                        recycled
                    } else {
                        Arc::new(block)
                    }
                })
                .collect(),
        )
    }

    #[cfg(test)]
    fn allocate(
        arena: &Arc<Mutex<Self>>,
        size: usize,
        alignment: usize,
        layout: Option<Arc<Py<PyAny>>>,
    ) -> Option<Arc<Block>> {
        Self::allocate_batch(arena, size, alignment, layout.as_ref(), 1)?.pop()
    }

    fn release_batch(blocks: Vec<Arc<Block>>) {
        let Some(first) = blocks.first() else {
            return;
        };
        let arena = Arc::clone(first.arena());
        // A pinned reader may retain a buffer after the key leaves the index.
        // Recycle only the allocations for which eviction owns the last ref.
        let mut regions = Vec::with_capacity(blocks.len());
        let mut recycled = Vec::new();
        for mut block in blocks {
            if let Some(metadata) = Arc::get_mut(&mut block) {
                regions.push((metadata.offset, std::mem::take(&mut metadata.extent)));
                // Idle metadata cannot retain the arena that stores it.
                metadata.arena = None;
                metadata.layout = None;
                recycled.push(block);
            }
        }
        if regions.is_empty() {
            return;
        }
        regions.sort_unstable_by_key(|&(offset, _)| offset);
        let mut arena = arena.lock().unwrap();
        let available = BLOCK_REUSE_LIMIT - arena.recycled.len();
        arena.recycled.extend(recycled.into_iter().take(available));
        let mut regions = regions.into_iter().peekable();
        while let Some((offset, mut extent)) = regions.next() {
            while let Some(&(next, size)) = regions.peek() {
                if next != offset + extent || next / arena.segment != offset / arena.segment {
                    break;
                }
                extent += size;
                regions.next();
            }
            arena.release(offset, extent);
        }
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
    arena: Option<Arc<Mutex<Arena>>>,
    offset: usize,
    size: usize,
    extent: usize,
    layout: Option<Arc<Py<PyAny>>>,
    used_size: AtomicUsize,
}

impl Block {
    fn arena(&self) -> &Arc<Mutex<Arena>> {
        self.arena.as_ref().unwrap()
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        if self.extent != 0 {
            self.arena()
                .lock()
                .unwrap()
                .release(self.offset, self.extent);
        }
    }
}

const WRITE_ACTIVE: u8 = 1;
const WRITE_INITIALIZED: u8 = 2;
const WRITE_MUTATING: u8 = 4;

struct WriteState {
    flags: AtomicU8,
    mutation: Mutex<()>,
}

struct WriteMutation<'a> {
    state: &'a WriteState,
    _lock: MutexGuard<'a, ()>,
}

impl WriteState {
    fn new(initialized: bool) -> Self {
        Self {
            flags: AtomicU8::new(WRITE_ACTIVE | if initialized { WRITE_INITIALIZED } else { 0 }),
            mutation: Mutex::new(()),
        }
    }

    fn is_active(&self) -> bool {
        self.flags.load(Ordering::Acquire) & WRITE_ACTIVE != 0
    }

    fn mutate(&self, deadline: Instant) -> Option<WriteMutation<'_>> {
        let guard = WriteMutation {
            state: self,
            _lock: self.mutation.lock().unwrap(),
        };
        // Mark the guarded operation before checking activity, so a racing
        // completion either disables it or waits until the bytes are ready.
        let old = self.flags.fetch_or(WRITE_MUTATING, Ordering::AcqRel);
        (old & WRITE_ACTIVE != 0 && Instant::now() < deadline).then_some(guard)
    }

    fn close(&self, require_initialized: bool) -> bool {
        let ready = WRITE_ACTIVE | WRITE_INITIALIZED;
        // External DMA writers start initialized. The event callback normally
        // closes them without competing with a host mutation.
        match self.flags.compare_exchange(
            ready,
            WRITE_INITIALIZED,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(bits) if bits & WRITE_ACTIVE == 0 => return false,
            Err(_) => {}
        }

        let _guard = self.mutation.lock().unwrap();
        let mut flags = self.flags.load(Ordering::Acquire);
        while flags & WRITE_ACTIVE != 0 && (!require_initialized || flags & WRITE_INITIALIZED != 0)
        {
            match self.flags.compare_exchange_weak(
                flags,
                flags & !WRITE_ACTIVE,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(changed) => flags = changed,
            }
        }
        false
    }
}

impl WriteMutation<'_> {
    fn initialize(&self) {
        self.state
            .flags
            .fetch_or(WRITE_INITIALIZED, Ordering::Relaxed);
    }
}

impl Drop for WriteMutation<'_> {
    fn drop(&mut self) {
        self.state
            .flags
            .fetch_and(!WRITE_MUTATING, Ordering::Release);
    }
}

// A compatibility handle can outlive its batch. It retains its own buffer
// and a bounded page of generation metadata, without pinning other buffers.
const WRITE_GRANTS_PER_PAGE: usize = 32;

struct WriteGrantPage {
    tag: Arc<str>,
    deadline: Instant,
    states: [WriteState; WRITE_GRANTS_PER_PAGE],
}

struct WriteGrantPages<'a> {
    tag: &'a Arc<str>,
    deadline: Instant,
    initialized: bool,
    current: Option<Arc<WriteGrantPage>>,
    next: usize,
}

impl<'a> WriteGrantPages<'a> {
    fn new(tag: &'a Arc<str>, deadline: Instant, initialized: bool) -> Self {
        Self {
            tag,
            deadline,
            initialized,
            current: None,
            next: WRITE_GRANTS_PER_PAGE,
        }
    }

    fn issue(&mut self, slot: u32) -> WriteGrantRef {
        if self.next == WRITE_GRANTS_PER_PAGE {
            self.current = Some(Arc::new(WriteGrantPage {
                tag: Arc::clone(self.tag),
                deadline: self.deadline,
                states: std::array::from_fn(|_| WriteState::new(self.initialized)),
            }));
            self.next = 0;
        }
        let offset = self.next as u32;
        self.next += 1;
        WriteGrantRef {
            page: Arc::clone(self.current.as_ref().unwrap()),
            slot,
            offset,
        }
    }
}

#[derive(Clone)]
struct WriteGrantRef {
    page: Arc<WriteGrantPage>,
    slot: u32,
    offset: u32,
}

impl WriteGrantRef {
    fn state(&self) -> &WriteState {
        &self.page.states[self.offset as usize]
    }

    fn deadline(&self) -> Instant {
        self.page.deadline
    }

    fn tag(&self) -> &Arc<str> {
        &self.page.tag
    }

    fn same_generation(&self, other: &Self) -> bool {
        self.offset == other.offset && Arc::ptr_eq(&self.page, &other.page)
    }

    fn is_live(&self, now: Instant) -> bool {
        now < self.deadline() && self.state().is_active()
    }

    fn revoke(&self) {
        self.state().close(false);
    }
}

struct ReadGrant {
    epoch: u64,
    remaining: Mutex<usize>,
}

#[derive(Clone)]
enum Access {
    Write(WriteGrantRef),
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
        let _mutation = grant
            .state()
            .mutate(grant.deadline())
            .ok_or_else(|| PyRuntimeError::new_err("no live write reservation"))?;
        self.block.used_size.store(size, Ordering::Relaxed);
        Ok(())
    }

    fn writer_is_active(&self) -> bool {
        matches!(&self.access, Access::Write(grant) if grant.state().is_active())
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
            let mutation = grant
                .state()
                .mutate(grant.deadline())
                .ok_or_else(|| PyRuntimeError::new_err("no live write reservation"))?;
            let mut arena = self.block.arena().lock().unwrap();
            let start = self.block.offset;
            let bytes = arena.bytes.as_mut().ok_or_else(|| {
                PyRuntimeError::new_err("external buffers are accessed through their owner")
            })?;
            bytes[start..start + self.block.size].copy_from_slice(data);
            mutation.initialize();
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
                let arena = self.block.arena().lock().unwrap();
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

/// One Python owner for a packed read. Materialize individual leases only
/// when compatibility callers need MemoryObj views.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ReadLeaseBatch(Vec<MemoryHandle>);

#[pymethods]
impl ReadLeaseBatch {
    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn handles(&self) -> Vec<MemoryHandle> {
        self.0.clone()
    }

    fn host_regions(&self, base: usize) -> PyResult<Vec<(usize, usize, usize)>> {
        self.0
            .iter()
            .map(|lease| {
                let offset = lease.offset();
                let address = base
                    .checked_add(offset)
                    .ok_or_else(|| PyValueError::new_err("host address overflow"))?;
                Ok((address, offset, lease.used_size()))
            })
            .collect()
    }

    /// Three parallel native-endian u64 columns: address, offset, byte count.
    /// The Python owner continues to retain every underlying allocation.
    fn host_region_columns(&self, py: Python<'_>, base: usize) -> PyResult<HostRegionColumns> {
        let mut address = Vec::with_capacity(self.0.len() * 8);
        let mut offset = Vec::with_capacity(self.0.len() * 8);
        let mut size = Vec::with_capacity(self.0.len() * 8);
        for lease in &self.0 {
            let relative = lease.offset();
            let absolute = base
                .checked_add(relative)
                .ok_or_else(|| PyValueError::new_err("host address overflow"))?;
            address.extend_from_slice(&(absolute as u64).to_ne_bytes());
            offset.extend_from_slice(&(relative as u64).to_ne_bytes());
            size.extend_from_slice(&(lease.used_size() as u64).to_ne_bytes());
        }
        Ok((
            PyBytes::new(py, &address).unbind(),
            PyBytes::new(py, &offset).unbind(),
            PyBytes::new(py, &size).unbind(),
        ))
    }

    fn total_used_size(&self) -> usize {
        self.0.iter().map(MemoryHandle::used_size).sum()
    }
}

/// Own the exact staged generations until a packed transfer completes.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct WriteLeaseBatch {
    batch: ObjectKeyBatch,
    handles: Vec<Option<MemoryHandle>>,
}

#[pymethods]
impl WriteLeaseBatch {
    fn __len__(&self) -> usize {
        self.handles.len()
    }

    fn handles(&self) -> Vec<Option<MemoryHandle>> {
        self.handles.clone()
    }

    fn used_sizes(&self) -> Vec<Option<usize>> {
        self.handles
            .iter()
            .map(|lease| lease.as_ref().map(MemoryHandle::used_size))
            .collect()
    }
}

struct Staged {
    block: Arc<Block>,
    grant: WriteGrantRef,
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
    value: SlotValue,
    tick: u64,
    staged_position: Option<NonZeroU32>,
}

enum SlotValue {
    Empty,
    Writer(Staged),
    Resident(Resident),
    Shared(Box<SharedSlot>),
}

struct SharedSlot {
    resident: Option<Resident>,
    writers: HashMap<Arc<str>, Staged>,
}

impl SlotValue {
    fn resident(&self) -> Option<&Resident> {
        match self {
            Self::Resident(value) => Some(value),
            Self::Shared(value) => value.resident.as_ref(),
            _ => None,
        }
    }

    fn resident_mut(&mut self) -> Option<&mut Resident> {
        match self {
            Self::Resident(value) => Some(value),
            Self::Shared(value) => value.resident.as_mut(),
            _ => None,
        }
    }

    fn writer(&self, tag: &str) -> Option<&Staged> {
        match self {
            Self::Writer(writer) if writer.grant.tag().as_ref() == tag => Some(writer),
            Self::Shared(value) => value.writers.get(tag),
            _ => None,
        }
    }

    fn writers(&self) -> impl Iterator<Item = &Staged> {
        let single = match self {
            Self::Writer(writer) => Some(writer),
            _ => None,
        };
        let shared = match self {
            Self::Shared(value) => Some(value.writers.values()),
            _ => None,
        };
        single.into_iter().chain(shared.into_iter().flatten())
    }

    fn stage(&mut self, writer: Staged) {
        if matches!(self, Self::Empty) {
            *self = Self::Writer(writer);
            return;
        }
        let tag = Arc::clone(writer.grant.tag());
        if let Self::Shared(value) = self {
            value.writers.insert(tag, writer);
            return;
        }
        *self = match std::mem::replace(self, Self::Empty) {
            Self::Writer(existing) => Self::Shared(Box::new(SharedSlot {
                resident: None,
                writers: HashMap::from([
                    (Arc::clone(existing.grant.tag()), existing),
                    (tag, writer),
                ]),
            })),
            Self::Resident(value) => Self::Shared(Box::new(SharedSlot {
                resident: Some(value),
                writers: HashMap::from([(tag, writer)]),
            })),
            Self::Empty | Self::Shared(_) => unreachable!(),
        };
    }

    fn has_writers(&self) -> bool {
        matches!(self, Self::Writer(..))
            || matches!(self, Self::Shared(shared) if !shared.writers.is_empty())
    }

    fn normalize(&mut self) {
        if let Self::Shared(shared) = self {
            if shared.writers.is_empty() {
                *self = shared.resident.take().map_or(Self::Empty, Self::Resident);
            }
        }
    }

    fn retain_writers(&mut self, mut keep: impl FnMut(&Staged) -> bool) {
        match self {
            Self::Writer(writer) if !keep(writer) => *self = Self::Empty,
            Self::Shared(shared) => shared.writers.retain(|_, writer| keep(writer)),
            _ => {}
        }
        self.normalize();
    }

    fn take_writer(&mut self, tag: &str) -> Staged {
        match self {
            Self::Writer(..) => {
                let Self::Writer(writer) = std::mem::replace(self, Self::Empty) else {
                    unreachable!();
                };
                writer
            }
            Self::Shared(shared) => shared.writers.remove(tag).unwrap(),
            _ => unreachable!(),
        }
    }

    fn publish(&mut self, writer: Staged, now: Instant) {
        let resident = Resident {
            block: writer.block,
            temporary: writer.temporary,
            readers: 0,
            deadline: now,
            epoch: 0,
            prefetched: false,
        };
        match self {
            Self::Empty => *self = Self::Resident(resident),
            Self::Shared(shared) => {
                // The first successful writer owns the resident bytes.
                shared.resident.get_or_insert(resident);
                self.normalize();
            }
            _ => unreachable!(),
        }
    }
}

// Keep busy shard locks from sharing a cache line on x86 and Apple Silicon.
#[repr(align(128))]
#[derive(Default)]
struct ResidentShard {
    table: HashTable<u32>,
    slots: Vec<Option<ResidentSlot>>,
    vacant: Vec<u32>,
    // Back-pointers in the slots let expiry visit only active writers.
    staged_ids: Vec<u32>,
    prefetched: HashSet<u32>,
    recency: VecDeque<(u64, u32)>,
    staging_bytes: usize,
}

impl ResidentShard {
    fn find_slot(&self, key: ObjectKeyRef<'_>, hash: u64) -> Option<u32> {
        self.table
            .find(hash, |&id| self.slot(id).key.as_key() == key)
            .copied()
    }

    fn find_hinted(&self, key: ObjectKeyRef<'_>, hash: u64, hint: Option<u32>) -> Option<u32> {
        // Eviction, replacement and arena reset do not make a cached slot
        // authoritative. Verify the full key before using the hint.
        if let Some(id) = hint {
            if self
                .slots
                .get(id as usize)
                .and_then(Option::as_ref)
                .is_some_and(|slot| slot.hash == hash && slot.key.as_key() == key)
            {
                return Some(id);
            }
        }
        self.find_slot(key, hash)
    }

    fn find(&self, key: ObjectKeyRef<'_>, hash: u64) -> Option<u32> {
        self.find_slot(key, hash)
            .filter(|&id| self.slot(id).value.resident().is_some())
    }

    fn slot(&self, id: u32) -> &ResidentSlot {
        self.slots[id as usize].as_ref().unwrap()
    }

    fn slot_mut(&mut self, id: u32) -> &mut ResidentSlot {
        self.slots[id as usize].as_mut().unwrap()
    }

    fn resident(&self, id: u32) -> &Resident {
        self.slot(id).value.resident().unwrap()
    }

    fn resident_mut(&mut self, id: u32) -> &mut Resident {
        self.slot_mut(id).value.resident_mut().unwrap()
    }

    fn insert_slot(&mut self, key: ObjectKeyData, hash: u64, value: SlotValue) -> u32 {
        let slot = Some(ResidentSlot {
            hash,
            key,
            value,
            tick: 0,
            staged_position: None,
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
        id
    }

    fn remove_slot(&mut self, id: u32) -> ResidentSlot {
        let hash = self.slot(id).hash;
        self.table
            .find_entry(hash, |&found| found == id)
            .unwrap()
            .remove();
        self.prefetched.remove(&id);
        self.vacant.push(id);
        self.slots[id as usize].take().unwrap()
    }

    fn remove_resident(&mut self, id: u32, keep_tick: bool) -> Resident {
        self.prefetched.remove(&id);
        let slot = self.slot_mut(id);
        if let SlotValue::Shared(shared) = &mut slot.value {
            if !keep_tick {
                slot.tick = 0;
            }
            return shared.resident.take().unwrap();
        }
        let SlotValue::Resident(value) = self.remove_slot(id).value else {
            unreachable!();
        };
        value
    }

    fn staged_slots(&self) -> impl Iterator<Item = &ResidentSlot> {
        self.staged_ids.iter().map(|&id| self.slot(id))
    }

    fn resident_count(&self) -> usize {
        self.table.len()
            - self
                .staged_slots()
                .filter(|slot| slot.value.resident().is_none())
                .count()
    }

    fn track_staged(&mut self, id: u32) {
        let position = NonZeroU32::new(u32::try_from(self.staged_ids.len() + 1).unwrap());
        self.staged_ids.push(id);
        self.slot_mut(id).staged_position = position;
    }

    fn untrack_staged(&mut self, id: u32) {
        let position = self.slot_mut(id).staged_position.take().unwrap();
        self.remove_staged_position(position);
    }

    fn remove_staged_position(&mut self, position: NonZeroU32) {
        let index = position.get() as usize - 1;
        self.staged_ids.swap_remove(index);
        if let Some(&moved) = self.staged_ids.get(index) {
            self.slot_mut(moved).staged_position = Some(position);
        }
    }

    fn prune_staged_slot(&mut self, id: u32) {
        if !self.slot(id).value.has_writers() {
            self.untrack_staged(id);
            if self.slot(id).value.resident().is_none() {
                self.remove_slot(id);
            }
        }
    }

    fn mark_prefetched(&mut self, id: u32, now: Instant) {
        let entry = self.resident_mut(id);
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
                .is_none_or(|slot| slot.tick != tick || slot.value.resident().is_none())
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
                    .is_some_and(|slot| slot.tick == tick && slot.value.resident().is_some())
            });
        }
    }
}

#[derive(Clone, Copy)]
struct Probe<'a> {
    position: usize,
    key: ObjectKeyRef<'a>,
    hash: u64,
}

pub(super) struct ShardPlanData {
    hashes: Vec<u64>,
    order: Vec<usize>,
    offsets: [usize; RESIDENT_SHARDS + 1],
    occupied: u64,
    read_slots: OnceLock<Vec<Option<u32>>>,
}

struct ShardPlan<'a> {
    batch: &'a ObjectKeyBatch,
    data: Arc<ShardPlanData>,
}

impl<'a> ShardPlan<'a> {
    fn len(&self) -> usize {
        self.batch.len()
    }

    fn active_shards(&self) -> impl Iterator<Item = usize> {
        let mut occupied = self.data.occupied;
        std::iter::from_fn(move || {
            if occupied == 0 {
                return None;
            }
            let index = occupied.trailing_zeros() as usize;
            occupied &= occupied - 1;
            Some(index)
        })
    }

    fn group_positions(&self, shard: usize) -> &[usize] {
        &self.data.order[self.data.offsets[shard]..self.data.offsets[shard + 1]]
    }

    fn probe(&self, position: usize) -> Probe<'a> {
        Probe {
            position,
            key: self.batch.get_key(position).unwrap(),
            hash: self.data.hashes[position],
        }
    }

    fn group(&self, shard: usize) -> impl DoubleEndedIterator<Item = Probe<'a>> + '_ {
        self.group_positions(shard)
            .iter()
            .map(|&position| self.probe(position))
    }
}

static NEXT_INDEX_ID: AtomicU64 = AtomicU64::new(0);

struct ResidentIndex {
    id: u64,
    hash: RandomState,
    shards: [RwLock<ResidentShard>; RESIDENT_SHARDS],
}

impl Default for ResidentIndex {
    fn default() -> Self {
        let hash = RandomState::new();
        Self {
            id: NEXT_INDEX_ID.fetch_add(1, Ordering::Relaxed),
            shards: std::array::from_fn(|_| RwLock::new(ResidentShard::default())),
            hash,
        }
    }
}

impl ResidentIndex {
    fn shard(hash: u64) -> usize {
        // Leave the low bucket bits and high SwissTable tag bits available.
        (hash >> 32) as usize & (RESIDENT_SHARDS - 1)
    }

    fn locate(&self, key: ObjectKeyRef<'_>) -> (usize, u64) {
        let hash = self.hash.hash_one(key);
        (Self::shard(hash), hash)
    }

    fn build_plan(&self, batch: &ObjectKeyBatch) -> ShardPlanData {
        let mut counts = [0; RESIDENT_SHARDS];
        let mut occupied = 0;
        let hashes: Vec<_> = batch
            .keys()
            .map(|key| {
                let (shard, hash) = self.locate(key);
                counts[shard] += 1;
                occupied |= 1u64 << shard;
                hash
            })
            .collect();
        let mut offsets = [0; RESIDENT_SHARDS + 1];
        for (shard, count) in counts.into_iter().enumerate() {
            offsets[shard + 1] = offsets[shard] + count;
        }
        let mut next = offsets;
        let mut order = vec![0; hashes.len()];
        for (i, &hash) in hashes.iter().enumerate() {
            let shard = Self::shard(hash);
            order[next[shard]] = i;
            next[shard] += 1;
        }
        ShardPlanData {
            hashes,
            order,
            offsets,
            occupied,
            read_slots: OnceLock::new(),
        }
    }

    fn plan<'a>(&self, batch: &'a ObjectKeyBatch) -> ShardPlan<'a> {
        let (owner, cached) = batch
            .shard_plan
            .get_or_init(|| (self.id, Arc::new(self.build_plan(batch))));
        let data = if *owner == self.id {
            Arc::clone(cached)
        } else {
            // Shard hashes belong to a single index, including across a reset.
            Arc::new(self.build_plan(batch))
        };
        ShardPlan { batch, data }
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
        Some(shard.resident_mut(id))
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
        if !force && shard.resident(id).is_locked(now) {
            return Err(Code::Locked);
        }
        Ok(Some(
            shard
                .remove_resident(id, false)
                .block
                .used_size
                .load(Ordering::Relaxed),
        ))
    }
}

#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct NativeReadDeadline(Instant);

impl ResidentShard {
    #[allow(clippy::too_many_arguments)]
    fn stage_write(
        &mut self,
        key: ObjectKeyRef<'_>,
        hash: u64,
        block: Arc<Block>,
        grants: &mut WriteGrantPages<'_>,
        existing: Option<u32>,
        temporary: bool,
        staging_tick: Option<u64>,
    ) -> Outcome {
        self.staging_bytes += block.size;
        let id =
            existing.unwrap_or_else(|| self.insert_slot(key.into_owned(), hash, SlotValue::Empty));
        let grant = grants.issue(id);
        self.slot_mut(id).value.stage(Staged {
            block: Arc::clone(&block),
            grant: grant.clone(),
            temporary,
        });
        if self.slot(id).staged_position.is_none() {
            self.track_staged(id);
        }
        if let Some(tick) = staging_tick {
            let slot = self.slot_mut(id);
            slot.tick = slot.tick.max(tick);
        }
        (
            Code::Success as u32,
            Some(MemoryHandle {
                block,
                access: Access::Write(grant),
            }),
        )
    }

    fn discard_expired_writer(
        &mut self,
        key: ObjectKeyRef<'_>,
        hash: u64,
        tag: &str,
        now: Instant,
    ) -> bool {
        self.eligible_slot(self.find_slot(key, hash), tag, now)
            .is_some()
    }

    // None on the outside means a live writer still owns the tag. On
    // success the inner slot is absent if expiry removed the key entirely.
    fn eligible_slot(&mut self, id: Option<u32>, tag: &str, now: Instant) -> Option<Option<u32>> {
        if let Some(id) = id {
            let value = &mut self.slot_mut(id).value;
            if let Some(writer) = value.writer(tag) {
                if writer.grant.is_live(now) {
                    return None;
                }
                writer.grant.revoke();
                let size = value.take_writer(tag).block.size;
                value.normalize();
                self.staging_bytes -= size;
                self.prune_staged_slot(id);
            }
        }
        Some(id.filter(|&id| self.slots[id as usize].is_some()))
    }

    fn finish_write(
        &mut self,
        key: ObjectKeyRef<'_>,
        hash: u64,
        handle: Option<&MemoryHandle>,
        tag: &str,
        now: Instant,
        admit: bool,
    ) -> (Code, Option<u32>) {
        let Some(id) = self.find_slot(key, hash) else {
            return (Code::Missing, None);
        };
        self.finish_slot(id, handle, tag, now, admit)
    }

    fn finish_reserved_slot(
        &mut self,
        handle: Option<&MemoryHandle>,
        tag: &str,
        now: Instant,
        admit: bool,
    ) -> Option<(Code, Option<u32>)> {
        let handle = handle?;
        let Access::Write(grant) = &handle.access else {
            return None;
        };
        let id = grant.slot;
        let slot = self.slots.get_mut(id as usize)?.as_mut()?;
        if admit {
            if let SlotValue::Writer(staged) = &slot.value {
                if grant.tag().as_ref() != tag || !grant.same_generation(&staged.grant) {
                    return None;
                }
                if now >= grant.deadline() || !grant.state().close(true) {
                    return Some((Code::WrongState, None));
                }
                let SlotValue::Writer(staged) =
                    std::mem::replace(&mut slot.value, SlotValue::Empty)
                else {
                    unreachable!();
                };
                self.staging_bytes -= staged.block.size;
                slot.value.publish(staged, now);
                slot.tick = 0;
                let position = slot.staged_position.take().unwrap();
                self.remove_staged_position(position);
                return Some((Code::Success, Some(id)));
            }
        }
        let staged = slot.value.writer(tag)?;
        // Reused slot IDs and grants from other indexes must go through the
        // normal key check, including its Missing versus WrongState result.
        if !grant.same_generation(&staged.grant) {
            return None;
        }
        Some(self.publish_generation(id, grant, tag, now, admit))
    }

    fn finish_slot(
        &mut self,
        id: u32,
        handle: Option<&MemoryHandle>,
        tag: &str,
        now: Instant,
        admit: bool,
    ) -> (Code, Option<u32>) {
        let Some(staged) = self.slot(id).value.writer(tag) else {
            return (Code::Missing, None);
        };
        let Some(MemoryHandle {
            access: Access::Write(grant),
            ..
        }) = handle
        else {
            return (Code::WrongState, None);
        };
        if !grant.same_generation(&staged.grant) {
            return (Code::WrongState, None);
        }
        self.publish_generation(id, grant, tag, now, admit)
    }

    fn publish_generation(
        &mut self,
        id: u32,
        grant: &WriteGrantRef,
        tag: &str,
        now: Instant,
        admit: bool,
    ) -> (Code, Option<u32>) {
        if now >= grant.deadline() || !grant.state().close(admit) {
            return (Code::WrongState, None);
        }
        let value = &mut self.slot_mut(id).value;
        let was_resident = value.resident().is_some();
        let staged = value.take_writer(tag);
        let size = staged.block.size;
        if admit {
            value.publish(staged, now);
            if !was_resident {
                // Discard the staging tick before recording the commit tick.
                self.slot_mut(id).tick = 0;
            }
        } else {
            value.normalize();
        }
        self.staging_bytes -= size;
        self.prune_staged_slot(id);
        (Code::Success, admit.then_some(id))
    }
}

enum EvictionCandidate {
    Resident { shard: usize, id: u32 },
    Staged(ObjectKeyData),
}

#[derive(Default)]
struct Index {
    resident: ResidentIndex,
    eviction: Mutex<Option<EvictionState>>,
    native_lru: bool,
    ticks: AtomicU64,
}

impl Drop for Index {
    fn drop(&mut self) {
        for shard in self.resident.shards_mut() {
            for staged in shard.staged_slots().flat_map(|slot| slot.value.writers()) {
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
            if let Some(id) = shard.find_slot(key, hash) {
                if shard.slot(id).value.resident().is_some() {
                    shard.record(id, tick);
                    shard.compact_recency();
                } else {
                    shard.slot_mut(id).tick = tick;
                }
            }
        }
        *self.ticks.get_mut() = tick;
    }

    fn native_eviction_candidates(
        &mut self,
        ratio: f64,
        count_override: Option<usize>,
        now: Instant,
    ) -> Vec<EvictionCandidate> {
        // Staging-only entries carry a tick but have no resident recency record.
        let mut streams = self.resident.shards.each_mut().map(|lock| {
            let shard = lock.get_mut().unwrap();
            shard.compact_recency();
            shard.prune_recency_front();
            shard
        });
        let mut staged_count = 0;
        let mut staged_candidates = Vec::new();
        for (index, shard) in streams.iter().enumerate() {
            for slot in shard.staged_slots() {
                if slot.value.resident().is_none() && slot.tick != 0 {
                    staged_count += 1;
                    if slot.value.writers().any(|entry| !entry.grant.is_live(now)) {
                        staged_candidates.push((slot.tick, index, slot.key.as_key().into_owned()));
                    }
                }
            }
        }
        staged_candidates.sort_unstable_by_key(|&(tick, _, _)| tick);
        let mut staged_candidates = staged_candidates.into_iter().peekable();
        let count = staged_count
            + streams
                .iter()
                .map(|shard| shard.resident_count())
                .sum::<usize>();
        let target = count_override.unwrap_or_else(|| ((count as f64 * ratio) as usize).max(1));
        let mut heap = BinaryHeap::new();
        let mut offsets = [0; RESIDENT_SHARDS];
        let advance = |shard: &mut ResidentShard, offset: &mut usize| {
            while let Some(&(tick, id)) = shard.recency.get(*offset) {
                *offset += 1;
                if shard.slots[id as usize].as_ref().is_some_and(|slot| {
                    slot.tick == tick
                        && slot.value.resident().is_some_and(|value| {
                            !value.is_locked(now)
                                || slot.value.writers().any(|entry| !entry.grant.is_live(now))
                        })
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
            if let Some((staged_tick, _, _)) = staged_candidates.peek() {
                if heap
                    .peek()
                    .is_none_or(|&Reverse((tick, _, _))| *staged_tick < tick)
                {
                    selected.push(EvictionCandidate::Staged(
                        staged_candidates.next().unwrap().2,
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
                if resident.slot(id).staged_position.is_some() {
                    let key = resident.slot(id).key.as_key().into_owned();
                    return self.evict(key.as_key(), now);
                }
                let slot = resident.remove_slot(id);
                let SlotValue::Resident(value) = slot.value else {
                    unreachable!()
                };
                let size = value.block.used_size.load(Ordering::Relaxed);
                Some((ObjectKeyIdentity::from_data(slot.key), true, Some(size)))
            }
        }
    }

    /// Snapshot the oldest unlocked slots and revalidate them at deletion,
    /// without stopping unrelated writers and readers across the registry.
    /// Expired staging entries take the path that also revokes writer grants.
    fn evict_grouped(
        &self,
        ratio: f64,
        count_override: Option<usize>,
    ) -> Option<Vec<PolicyRelease>> {
        let now = Instant::now();
        let mut count = 0;
        for lock in &self.resident.shards {
            let shard = lock.read().unwrap();
            count += shard.table.len();
            for slot in shard.staged_slots() {
                if slot
                    .value
                    .writers()
                    .any(|staged| now >= staged.grant.deadline())
                {
                    return None;
                }
                count -= usize::from(slot.tick == 0 && slot.value.resident().is_none());
            }
        }
        let target = count_override.unwrap_or_else(|| ((count as f64 * ratio) as usize).max(1));
        let mut evicted = Vec::new();
        let mut candidates = Vec::new();
        while evicted.len() < target {
            let want = target - evicted.len();
            let per_shard = (want.div_ceil(RESIDENT_SHARDS) * 2).clamp(1, 64).min(want);
            let mut cutoff = u64::MAX;
            candidates.clear();
            for (index, lock) in self.resident.shards.iter().enumerate() {
                let mut shard = lock.write().unwrap();
                shard.prune_recency_front();
                let mut selected = 0;
                for &(tick, id) in &shard.recency {
                    let Some(slot) = shard.slots[id as usize].as_ref() else {
                        continue;
                    };
                    if slot.tick != tick
                        || slot.staged_position.is_some()
                        || slot
                            .value
                            .resident()
                            .is_none_or(|entry| entry.is_locked(now))
                    {
                        continue;
                    }
                    if selected == per_shard {
                        cutoff = cutoff.min(tick);
                        break;
                    }
                    candidates.push((tick, index, id));
                    selected += 1;
                }
            }
            // The cutoff excludes entries that a truncated shard could
            // precede. Partition the remainder without sorting entries
            // that will not be evicted.
            candidates.retain(|&(tick, _, _)| tick < cutoff);
            let take = candidates.len().min(want);
            if take < candidates.len() {
                candidates.select_nth_unstable_by_key(take, |&(tick, _, _)| tick);
            }
            let oldest = &mut candidates[..take];
            oldest.sort_unstable_by_key(|&(tick, shard, _)| (shard, tick));
            let before = evicted.len();
            let mut blocks = Vec::with_capacity(take);
            for group in oldest.chunk_by(|left, right| left.1 == right.1) {
                let index = group[0].1;
                let mut shard = self.resident.shards[index].write().unwrap();
                let now = Instant::now();
                for &(tick, _, id) in group {
                    if shard.slots[id as usize].as_ref().is_some_and(|slot| {
                        slot.tick == tick
                            && slot.staged_position.is_none()
                            && slot
                                .value
                                .resident()
                                .is_some_and(|entry| !entry.is_locked(now))
                    }) {
                        let ResidentSlot { key, value, .. } = shard.remove_slot(id);
                        let SlotValue::Resident(value) = value else {
                            unreachable!()
                        };
                        let size = value.block.used_size.load(Ordering::Relaxed);
                        blocks.push(value.block);
                        evicted.push((tick, (ObjectKeyIdentity::from_data(key), true, Some(size))));
                    }
                }
            }
            Arena::release_batch(blocks);
            if before == evicted.len() {
                break;
            }
        }
        evicted.sort_unstable_by_key(|(tick, _)| *tick);
        Some(evicted.into_iter().map(|(_, release)| release).collect())
    }

    fn lookup_grouped(
        &self,
        batch: &ObjectKeyBatch,
        covered: usize,
        ttl: Duration,
    ) -> Option<usize> {
        let plan = self.resident.plan(batch);
        let hints = plan.data.read_slots.get();
        let mut slots = vec![None; plan.len()];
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
                let resident = shard
                    .find_hinted(
                        probe.key,
                        probe.hash,
                        hints.and_then(|slots| slots[probe.position]),
                    )
                    .and_then(|id| shard.slot(id).value.resident().map(|entry| (id, entry)));
                if let Some((id, entry)) = resident {
                    if entry.temporary {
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
            let positions = plan.group_positions(index);
            let hits = positions.partition_point(|&position| position < end);
            if hits == 0 {
                continue;
            }
            let mut shard = self.resident.shards[index].write().unwrap();
            let now = Instant::now();
            for &position in positions[..hits].iter().rev() {
                let id = slots[position].unwrap();
                if position >= covered {
                    let entry = shard.resident_mut(id);
                    entry.lock_read(now, ttl, 1);
                    if !entry.prefetched && entry.is_locked(now) {
                        entry.prefetched = true;
                        shard.prefetched.insert(id);
                    }
                }
                shard.record(id, first_tick + (end - position - 1) as u64);
            }
            shard.compact_recency();
        }
        if end == plan.len() && hints.is_none() {
            let _ = plan.data.read_slots.set(slots);
        }
        Some(end.saturating_sub(covered))
    }

    fn touch_resident(&self, batch: &ObjectKeyBatch, end: usize) {
        let first_tick = self.ticks_for_batch(end);
        let plan = self.resident.plan(batch);
        for index in plan.active_shards() {
            let mut shard = self.resident.shards[index].write().unwrap();
            for probe in plan
                .group(index)
                .rev()
                .skip_while(|probe| probe.position >= end)
            {
                let tick = first_tick + (end - probe.position - 1) as u64;
                if let Some(id) = shard.find_slot(probe.key, probe.hash) {
                    if shard.slot(id).value.resident().is_some() {
                        shard.record(id, tick);
                    } else {
                        let slot = shard.slot_mut(id);
                        slot.tick = slot.tick.max(tick);
                    }
                }
            }
            shard.compact_recency();
        }
    }

    fn forget_absent_key(&mut self, key: ObjectKeyRef<'_>) {
        let (index, hash) = self.resident.locate(key);
        let shard = self.resident.shards[index].get_mut().unwrap();
        if shard.find_slot(key, hash).is_none() {
            if let Some(policy) = self.eviction.get_mut().unwrap().as_mut() {
                policy.remove(key);
            }
        }
    }

    fn is_evictable(&self, key: ObjectKeyRef<'_>, now: Instant) -> bool {
        let (shard, hash) = self.resident.locate(key);
        let resident = self.resident.shards[shard].read().unwrap();
        resident.find_slot(key, hash).is_some_and(|id| {
            let value = &resident.slot(id).value;
            value.resident().is_some_and(|entry| !entry.is_locked(now))
                || value.writers().any(|entry| !entry.grant.is_live(now))
        })
    }

    fn evict(&mut self, key: ObjectKeyRef<'_>, now: Instant) -> Option<PolicyRelease> {
        let (index, _) = self.resident.locate(key);
        let staged_before = self.resident.shards[index].get_mut().unwrap().staging_bytes;
        let (code, size) = self.delete(key, now, false, false);
        let removed = matches!(code, Code::Success);
        // A live reader or writer can keep the key while expired writers are reclaimed.
        (removed || staged_before != self.resident.shards[index].get_mut().unwrap().staging_bytes)
            .then(|| {
                (
                    ObjectKeyIdentity::from_data(key.into_owned()),
                    removed,
                    size.filter(|_| removed),
                )
            })
    }

    fn discard_expired_writer(&mut self, key: ObjectKeyRef<'_>, tag: &str, now: Instant) -> bool {
        let (index, hash) = self.resident.locate(key);
        let allowed = self.resident.shards[index]
            .get_mut()
            .unwrap()
            .discard_expired_writer(key, hash, tag, now);
        if allowed {
            self.forget_absent_key(key);
        }
        allowed
    }

    fn finish_write(
        &mut self,
        key: ObjectKeyRef<'_>,
        handle: Option<&MemoryHandle>,
        tag: &str,
        now: Instant,
        admit: bool,
    ) -> Code {
        let (index, hash) = self.resident.locate(key);
        let code = self.resident.shards[index]
            .get_mut()
            .unwrap()
            .finish_write(key, hash, handle, tag, now, admit)
            .0;
        if !admit && matches!(code, Code::Success) {
            self.forget_absent_key(key);
        }
        code
    }

    fn delete(
        &mut self,
        key: ObjectKeyRef<'_>,
        now: Instant,
        force: bool,
        clear: bool,
    ) -> (Code, Option<usize>) {
        let (index, hash) = self.resident.locate(key);
        let shard = self.resident.shards[index].get_mut().unwrap();
        let Some(id) = shard.find_slot(key, hash) else {
            return (Code::Missing, None);
        };
        let mut freed = 0;
        if shard.slot(id).staged_position.is_some() {
            let value = &mut shard.slot_mut(id).value;
            value.retain_writers(|staged| {
                if !force && staged.grant.is_live(now) {
                    return true;
                }
                staged.grant.revoke();
                freed += staged.block.size;
                false
            });
            let has_writers = value.has_writers();
            shard.staging_bytes -= freed;
            if has_writers && !clear {
                return (Code::Locked, None);
            }
            shard.prune_staged_slot(id);
        }
        let size = match self.resident.remove_unlocked(key, now, force) {
            Ok(size) => size,
            Err(code) => return (code, None),
        };
        if freed != 0 || size.is_some() {
            self.forget_absent_key(key);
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
    eviction_gate: RwLock<()>,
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
            eviction_gate: RwLock::new(()),
            arena: Arc::new(Mutex::new(Arena {
                bytes,
                capacity,
                segment,
                free,
                used: 0,
                recycled: Vec::new(),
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
            if let Some(results) = self.reserve_grouped(
                batch,
                size,
                &temporary,
                tag,
                allow_resident,
                layout.as_ref(),
            ) {
                return results;
            }
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let mut eligible = Vec::new();
            let mut seen = HashSet::with_capacity(temporary.len());
            let mut results = vec![outcome(Code::NotWritable); temporary.len()];
            for (position, key) in batch.keys().enumerate() {
                if !seen.insert(key)
                    || (!allow_resident && state.resident.contains_exclusive(&key))
                    || !state.discard_expired_writer(key, tag, now)
                {
                    continue;
                }
                eligible.push((position, key));
            }
            let blocks = Arena::allocate_batch(
                &self.arena,
                size,
                self.alignment,
                layout.as_ref(),
                eligible.len(),
            );
            if let Some(blocks) = blocks {
                let deadline = Instant::now() + self.write_ttl;
                let writer_tag: Arc<str> = Arc::from(tag);
                let mut grants = WriteGrantPages::new(&writer_tag, deadline, self.external);
                for ((position, key), block) in eligible.into_iter().zip(blocks) {
                    let (index, hash) = state.resident.locate(key);
                    let shard = state.resident.shards[index].get_mut().unwrap();
                    let existing = shard.find_slot(key, hash);
                    results[position] = shard.stage_write(
                        key,
                        hash,
                        block,
                        &mut grants,
                        existing,
                        temporary[position],
                        None,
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

    fn reserve_write_leases(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        size: usize,
        tag: &str,
        layout: Py<PyAny>,
    ) -> PyResult<WriteLeaseBatch> {
        self.reserve_write(
            py,
            batch,
            size,
            vec![false; batch.len()],
            tag,
            false,
            Some(layout),
        )
        .map(|outcomes| WriteLeaseBatch {
            batch: batch.clone(),
            handles: outcomes.into_iter().map(|(_, lease)| lease).collect(),
        })
    }

    /// With success_only, positions without a lease report Missing.
    #[pyo3(signature = (batch, leases, tag, admit, *, success_only=false))]
    fn finish_write_leases(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        leases: &WriteLeaseBatch,
        tag: &str,
        admit: bool,
        success_only: bool,
    ) -> PyResult<Py<PyBytes>> {
        if batch.len() != leases.handles.len() {
            return Err(PyValueError::new_err("one handle per key required"));
        }
        if success_only && leases.handles.iter().all(Option::is_none) {
            return PyBytes::new_with(py, batch.len(), |codes| {
                codes.fill(Code::Missing as u8);
                Ok(())
            })
            .map(Bound::unbind);
        }
        // A slot hint can skip key resolution only for the reserved key view.
        let codes = self.complete_write_leases(
            py,
            batch,
            &leases.handles,
            tag,
            admit,
            batch.same_view(&leases.batch),
            success_only,
        );
        Ok(PyBytes::new(py, &codes).unbind())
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
            let state = self.state.read().unwrap();
            if state.native_lru {
                let len = handles.len();
                let plan = state.resident.plan(batch);
                let base = state.ticks_for_batch(len);
                let mut results = vec![outcome(Code::Missing); len];
                let mut touches = Vec::new();
                for index in plan.active_shards() {
                    let mut shard = state.resident.shards[index].write().unwrap();
                    let now = Instant::now();
                    for probe in plan.group(index) {
                        let (code, id) = shard.finish_write(
                            probe.key,
                            probe.hash,
                            handles[probe.position].as_ref(),
                            tag,
                            now,
                            true,
                        );
                        results[probe.position] = if let Some(id) = id {
                            touches.push((id, base + (len - probe.position - 1) as u64));
                            let resident = shard.resident_mut(id);
                            resident.lock_read(now, self.read_ttl, count);
                            (code as u32, Some(resident.read_handle(count)))
                        } else {
                            outcome(code)
                        };
                    }
                    for (id, tick) in touches.drain(..).rev() {
                        shard.record(id, tick);
                    }
                    shard.compact_recency();
                }
                return results;
            }
            drop(state);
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
            // Grouped prefix discovery borrows permanent slot positions.
            let _eviction = self.eviction_gate.read().unwrap();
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
                let entry = shard.resident_mut(id);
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
            let plan = resident.plan(batch);
            let hints = plan.data.read_slots.get();
            let mut result: Vec<_> = (0..plan.len()).map(|_| None).collect();
            for index in plan.active_shards() {
                let shard = resident.shards[index].read().unwrap();
                let now = Instant::now();
                if deadline.is_some_and(|deadline| now >= deadline) {
                    return None;
                }
                for probe in plan.group(index) {
                    let id = shard.find_hinted(
                        probe.key,
                        probe.hash,
                        hints.and_then(|slots| slots[probe.position]),
                    )?;
                    let entry = shard.slot(id).value.resident()?;
                    if !entry.is_locked(now) {
                        return None;
                    }
                    result[probe.position] = Some(entry.read_handle(0));
                }
            }
            result.into_iter().collect()
        })
    }

    #[pyo3(signature = (batch, deadline=None))]
    fn read_lease_batch(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        deadline: Option<&NativeReadDeadline>,
    ) -> Option<ReadLeaseBatch> {
        self.read_locked_leases(py, batch, deadline)
            .map(ReadLeaseBatch)
    }

    /// Release aggregate locks used by the Python L1 interface.
    /// The second field is the byte length of a deleted temporary object.
    fn finish_read_by_key(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        read_locks: usize,
    ) -> PyResult<Vec<(u32, Option<usize>)>> {
        let (codes, deleted) = self.release_reads(py, batch, read_locks, None)?;
        let mut outcomes: Vec<_> = codes
            .into_iter()
            .map(|code| (u32::from(code), None))
            .collect();
        for (position, size) in deleted {
            outcomes[position].1 = Some(size);
        }
        Ok(outcomes)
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
        let (codes, deleted) =
            self.release_reads(py, batch, read_locks, deadline.map(|value| value.0))?;
        Ok((codes.into_iter().map(u32::from).collect(), deleted))
    }

    /// Return packed status bytes without creating one Python list entry per key.
    #[pyo3(signature = (batch, read_locks, deadline=None))]
    fn finish_read_bytes(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        read_locks: usize,
        deadline: Option<&NativeReadDeadline>,
    ) -> PyResult<ReadStatusBytes> {
        let (codes, deleted) =
            self.release_reads(py, batch, read_locks, deadline.map(|value| value.0))?;
        Ok((PyBytes::new(py, &codes).unbind(), deleted))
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
            state
                .resident
                .shards_mut()
                .flat_map(|shard| {
                    shard
                        .slots
                        .iter()
                        .flatten()
                        .filter(|slot| slot.value.resident().is_some())
                        .chain(shard.staged_slots())
                        .map(|slot| &slot.key)
                })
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

    /// Select and discard LRU candidates, optionally bounded by an exact count.
    #[pyo3(signature = (ratio, *, count=None))]
    fn evict_lru(&self, py: Python<'_>, ratio: f64, count: Option<usize>) -> Vec<PolicyRelease> {
        py.detach(|| {
            if count == Some(0) || (count.is_none() && !(ratio > 0.0 && ratio <= 1.0)) {
                return Vec::new();
            }
            let _eviction = self.eviction_gate.write().unwrap();
            let state = self.state.read().unwrap();
            if !state.native_lru {
                return Vec::new();
            }
            if let Some(released) = state.evict_grouped(ratio, count) {
                return released;
            }
            drop(state);
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let candidates = state.native_eviction_candidates(ratio, count, now);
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
                    let entry = slots[id as usize]
                        .as_mut()
                        .unwrap()
                        .value
                        .resident_mut()
                        .unwrap();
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
            let mut read_locked = 0;
            let mut resident_count = 0;
            let mut staging_bytes = 0;
            for shard in state.resident.shards_mut() {
                staging_bytes += shard.staging_bytes;
                for staged in shard.staged_slots().flat_map(|slot| slot.value.writers()) {
                    staging_count += 1;
                    write_locked += usize::from(staged.grant.is_live(now));
                    temporary += usize::from(staged.temporary);
                }
                resident_count += shard.resident_count();
                for entry in shard
                    .slots
                    .iter()
                    .flatten()
                    .filter_map(|slot| slot.value.resident())
                {
                    read_locked += usize::from(entry.is_locked(now));
                    temporary += usize::from(entry.temporary);
                }
            }
            HashMap::from([
                ("total_object_count", resident_count + staging_count),
                ("staging_object_count", staging_count),
                ("staging_bytes", staging_bytes),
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
                        shard.remove_resident(shard.find(key, hash).unwrap(), true);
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
        self.state
            .write()
            .unwrap()
            .resident
            .shards_mut()
            .map(|shard| shard.staging_bytes)
            .sum()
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
    /// Discover contenders without taking an exclusive registry lock. Claim
    /// the whole byte budget up front, then publish each shard independently.
    /// Under allocation pressure retry with the exclusive path so that races
    /// and duplicate positions cannot produce a false batch OOM.
    fn reserve_grouped(
        &self,
        batch: &ObjectKeyBatch,
        size: usize,
        temporary: &[bool],
        tag: &str,
        allow_resident: bool,
        layout: Option<&Arc<Py<PyAny>>>,
    ) -> Option<Vec<Outcome>> {
        let state = self.state.read().unwrap();
        if !state.native_lru || self.write_ttl.is_zero() {
            return None;
        }
        let plan = state.resident.plan(batch);
        let mut results = vec![outcome(Code::NotWritable); temporary.len()];
        let mut eligible = vec![false; temporary.len()];
        let mut seen = HashTable::with_capacity(temporary.len());
        let mut count = 0;
        for index in plan.active_shards() {
            let shard = state.resident.shards[index].read().unwrap();
            let now = Instant::now();
            for probe in plan.group(index) {
                if seen
                    .find(probe.hash, |key: &Probe<'_>| key.key == probe.key)
                    .is_some()
                    || shard.find_slot(probe.key, probe.hash).is_some_and(|id| {
                        let value = &shard.slot(id).value;
                        (!allow_resident && value.resident().is_some())
                            || value
                                .writer(tag)
                                .is_some_and(|staged| staged.grant.is_live(now))
                    })
                {
                    continue;
                }
                seen.insert_unique(probe.hash, probe, |key| key.hash);
                eligible[probe.position] = true;
                count += 1;
            }
        }
        if count == 0 {
            return Some(results);
        }
        let mut blocks = Arena::allocate_batch(&self.arena, size, self.alignment, layout, count)?;
        let writer_tag: Arc<str> = Arc::from(tag);
        let base = state.ticks_for_batch(temporary.len());
        for index in plan.active_shards() {
            let mut probes = plan
                .group(index)
                .filter(|p| eligible[p.position])
                .peekable();
            if probes.peek().is_none() {
                continue;
            }
            let mut shard = state.resident.shards[index].write().unwrap();
            let now = Instant::now();
            let mut grants = WriteGrantPages::new(&writer_tag, now + self.write_ttl, self.external);
            for probe in probes {
                let existing = shard.find_slot(probe.key, probe.hash);
                let resident = existing.filter(|&id| shard.slot(id).value.resident().is_some());
                if !allow_resident && resident.is_some() {
                    continue;
                }
                let Some(existing) = shard.eligible_slot(existing, tag, now) else {
                    continue;
                };
                let tick = base + (temporary.len() - probe.position - 1) as u64;
                results[probe.position] = shard.stage_write(
                    probe.key,
                    probe.hash,
                    blocks.pop().unwrap(),
                    &mut grants,
                    existing,
                    temporary[probe.position],
                    resident.is_none().then_some(tick),
                );
                if let Some(id) = resident {
                    shard.record(id, tick);
                }
            }
            shard.compact_recency();
        }
        Some(results)
    }

    fn release_reads(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        read_locks: usize,
        deadline: Option<Instant>,
    ) -> PyResult<PackedReadResults> {
        if !self.external {
            return Err(PyRuntimeError::new_err(
                "aggregate locks require an external arena",
            ));
        }
        let count = read_locks.clamp(1, 128);
        Ok(py.detach(|| {
            let state = self.state.read().unwrap();
            let resident = &state.resident;
            let plan = resident.plan(batch);
            let hints = plan.data.read_slots.get();
            let mut codes = vec![Code::WrongState as u8; plan.len()];
            let mut deleted = Vec::new();
            let mut removed_keys = Vec::new();
            for index in plan.active_shards() {
                let mut shard = resident.shards[index].write().unwrap();
                let now = Instant::now();
                if deadline.is_some_and(|deadline| now >= deadline) {
                    continue;
                }
                for probe in plan.group(index) {
                    let Some(id) = shard.find_hinted(
                        probe.key,
                        probe.hash,
                        hints.and_then(|slots| slots[probe.position]),
                    ) else {
                        codes[probe.position] = Code::Missing as u8;
                        continue;
                    };
                    let Some(entry) = shard.slot_mut(id).value.resident_mut() else {
                        codes[probe.position] = Code::Missing as u8;
                        continue;
                    };
                    if !entry.is_locked(now) {
                        continue;
                    }
                    entry.readers = entry.readers.saturating_sub(count);
                    let unlocked = entry.readers == 0;
                    let removed = (unlocked && entry.temporary)
                        .then(|| entry.block.used_size.load(Ordering::Relaxed));
                    if let Some(size) = removed {
                        deleted.push((probe.position, size));
                        let has_writers = shard.slot(id).staged_position.is_some();
                        shard.remove_resident(id, true);
                        if !has_writers {
                            removed_keys.push(probe.key);
                        }
                    } else if unlocked && entry.prefetched {
                        entry.prefetched = false;
                        shard.prefetched.remove(&id);
                    }
                    codes[probe.position] = Code::Success as u8;
                }
            }
            if !removed_keys.is_empty() {
                if let Some(policy) = state.eviction.lock().unwrap().as_mut() {
                    for key in removed_keys {
                        policy.remove(key);
                    }
                }
            }
            deleted.sort_unstable_by_key(|&(position, _)| position);
            (codes, deleted)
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
        Ok(self
            .complete_write_leases(py, batch, &handles, tag, admit, false, false)
            .into_iter()
            .map(u32::from)
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_write_leases(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        handles: &[Option<MemoryHandle>],
        tag: &str,
        admit: bool,
        same_view: bool,
        success_only: bool,
    ) -> Vec<u8> {
        py.detach(|| {
            let state = self.state.read().unwrap();
            if state.native_lru {
                let len = handles.len();
                let mut results = vec![Code::Missing as u8; len];
                let sparse = success_only && handles.iter().any(Option::is_none);
                let plan = state.resident.plan(batch);
                let base = state.ticks_for_batch(len);
                let mut touches = Vec::new();
                for index in plan.active_shards() {
                    let positions = plan.group_positions(index);
                    if sparse && !positions.iter().any(|&pos| handles[pos].is_some()) {
                        continue;
                    }
                    let mut shard = state.resident.shards[index].write().unwrap();
                    let now = Instant::now();
                    for &position in positions {
                        let handle = handles[position].as_ref();
                        if sparse && handle.is_none() {
                            continue;
                        }
                        let direct = if same_view {
                            shard.finish_reserved_slot(handle, tag, now, admit)
                        } else {
                            None
                        };
                        let (code, id) = direct.unwrap_or_else(|| {
                            let probe = plan.probe(position);
                            shard.finish_write(probe.key, probe.hash, handle, tag, now, admit)
                        });
                        results[position] = code as u8;
                        if let Some(id) = id {
                            touches.push((id, base + (len - position - 1) as u64));
                        }
                    }
                    // Forward completion preserves duplicate-key outcomes;
                    // record recency backwards to append in increasing tick order.
                    for (id, tick) in touches.drain(..).rev() {
                        shard.record(id, tick);
                    }
                    shard.compact_recency();
                }
                return results;
            }
            drop(state);
            let mut state = self.state.write().unwrap();
            let now = Instant::now();
            let results: Vec<_> = batch
                .keys()
                .zip(handles)
                .map(|(key, handle)| {
                    if success_only && handle.is_none() {
                        Code::Missing as u8
                    } else {
                        state.finish_write(key, handle.as_ref(), tag, now, admit) as u8
                    }
                })
                .collect();
            if admit {
                state.record_policy(
                    "created",
                    batch.keys().zip(&results).filter_map(|(key, result)| {
                        (*result == Code::Success as u8).then_some(key)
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
    fn writer_close_waits_for_in_progress_buffer_mutation() {
        let state = WriteState::new(false);
        let mutation = state
            .mutate(Instant::now() + Duration::from_secs(1))
            .unwrap();
        let (started, start_signal) = std::sync::mpsc::channel();
        let (done, done_signal) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                started.send(()).unwrap();
                done.send(state.close(true)).unwrap();
            });
            start_signal.recv().unwrap();
            assert!(done_signal.recv_timeout(Duration::from_millis(20)).is_err());
            mutation.initialize();
            drop(mutation);
            assert!(done_signal.recv_timeout(Duration::from_secs(1)).unwrap());
        });
        assert!(!state.is_active());
    }

    #[test]
    fn allocation_and_coalescing_respect_registration_boundaries() {
        let arena = Arc::new(Mutex::new(Arena {
            bytes: None,
            capacity: 24,
            segment: 16,
            free: BTreeMap::from([(0, 16), (16, 8)]),
            used: 0,
            recycled: Vec::new(),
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
    fn eviction_recycles_only_unpinned_block_metadata() {
        let arena = Arc::new(Mutex::new(Arena {
            bytes: None,
            capacity: 16,
            segment: 16,
            free: BTreeMap::from([(0, 16)]),
            used: 0,
            recycled: Vec::new(),
        }));
        let first = Arena::allocate(&arena, 8, 8, None).unwrap();
        let second = Arena::allocate(&arena, 8, 8, None).unwrap();
        let pinned = Arc::clone(&first);
        let reusable = Arc::as_ptr(&second);
        Arena::release_batch(vec![first, second]);
        assert_eq!(arena.lock().unwrap().used, 8);

        let next = Arena::allocate(&arena, 4, 8, None).unwrap();
        assert_eq!(Arc::as_ptr(&next), reusable);
        assert_eq!(next.offset, 8);
        assert_eq!(next.used_size.load(Ordering::Relaxed), 4);
        assert_eq!(pinned.offset, 0);
        drop((next, pinned));
        assert_eq!(arena.lock().unwrap().used, 0);
    }

    #[test]
    fn returned_blocks_coalesce_in_both_directions() {
        let arena = Arc::new(Mutex::new(Arena {
            bytes: Some(vec![0; 24]),
            capacity: 24,
            segment: 24,
            free: BTreeMap::from([(0, 24)]),
            used: 0,
            recycled: Vec::new(),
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
