// SPDX-License-Identifier: Apache-2.0

use crate::object_key_batch::ObjectKeyBatch;
use crate::object_key_identity::{ObjectKeyData, ObjectKeyRef};
use hashbrown::HashMap as NativeIndex;
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::{hash_map::RandomState, BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// These codes follow lmcache.v1.distributed.error.L1Error.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Code {
    Success = 1,
    Missing = 2,
    NotWritable = 4,
    WrongState = 5,
    Locked = 6,
    OutOfMemory = 7,
}

type Outcome = (u32, Option<MemoryHandle>);

fn outcome(code: Code) -> Outcome {
    (code as u32, None)
}

struct Arena {
    bytes: Vec<u8>,
    free: BTreeMap<usize, usize>,
    used: usize,
}

impl Arena {
    fn allocate(arena: &Arc<Mutex<Self>>, size: usize, alignment: usize) -> Option<Arc<Block>> {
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
        }))
    }

    fn release(&mut self, mut offset: usize, mut extent: usize) {
        self.used -= extent;
        if let Some((&previous, &size)) = self.free.range(..offset).next_back() {
            if previous + size == offset {
                self.free.remove(&previous);
                offset = previous;
                extent += size;
            }
        }
        if let Some(size) = self.free.remove(&(offset + extent)) {
            extent += size;
        }
        self.free.insert(offset, extent);
    }
}

struct Block {
    arena: Arc<Mutex<Arena>>,
    offset: usize,
    size: usize,
    extent: usize,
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
            arena.bytes[start..start + self.block.size].copy_from_slice(data);
            state.initialized = true;
            Ok(())
        })
    }

    /// Copy the bytes from a read handle while retaining its allocation.
    fn read<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        if !matches!(self.access, Access::Read(_)) {
            return Err(PyRuntimeError::new_err("a read handle is required"));
        }
        PyBytes::new_with(py, self.block.size, |output| {
            py.detach(|| {
                let arena = self.block.arena.lock().unwrap();
                let start = self.block.offset;
                output.copy_from_slice(&arena.bytes[start..start + self.block.size]);
            });
            Ok(())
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
}

impl Resident {
    fn is_locked(&self, now: Instant) -> bool {
        self.readers > 0 && now < self.deadline
    }

    fn reserve(&mut self, now: Instant, ttl: Duration, count: usize) -> MemoryHandle {
        if !self.is_locked(now) {
            self.readers = 0;
            self.epoch += 1;
        }
        self.readers += count;
        self.deadline = now + ttl;
        MemoryHandle {
            block: Arc::clone(&self.block),
            access: Access::Read(Arc::new(ReadGrant {
                epoch: self.epoch,
                remaining: Mutex::new(count),
            })),
        }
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

#[derive(Default)]
struct Index {
    resident: NativeIndex<ObjectKeyData, Resident, RandomState>,
    staging: NativeIndex<ObjectKeyData, HashMap<String, Staged>, RandomState>,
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
    fn discard_expired_writer(&mut self, key: ObjectKeyRef<'_>, tag: &str, now: Instant) -> bool {
        if let Some(writers) = self.staging.get_mut(&key) {
            if let Some(staged) = writers.get(tag) {
                if staged.grant.is_live(now) {
                    return false;
                }
                writers.remove(tag);
            }
            if writers.is_empty() {
                self.staging.remove(&key);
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
        if writers.is_empty() {
            self.staging.remove(&key);
        }
        if admit && !self.resident.contains_key(&key) {
            self.resident.insert(
                key.into_owned(),
                Resident {
                    block: staged.block,
                    temporary: staged.temporary,
                    readers: 0,
                    deadline: now,
                    epoch: 0,
                },
            );
        }
        Code::Success
    }

    fn delete(&mut self, key: ObjectKeyRef<'_>, now: Instant, force: bool) -> Code {
        let mut removed = false;
        if let Some(writers) = self.staging.get_mut(&key) {
            writers.retain(|_, staged| {
                if !force && staged.grant.is_live(now) {
                    return true;
                }
                staged.grant.revoke();
                removed = true;
                false
            });
            if !writers.is_empty() {
                return Code::Locked;
            }
            self.staging.remove(&key);
        }
        if let Some(entry) = self.resident.get(&key) {
            if !force && entry.is_locked(now) {
                return Code::Locked;
            }
            self.resident.remove(&key);
            removed = true;
        }
        if removed {
            Code::Success
        } else {
            Code::Missing
        }
    }
}

/// Native DRAM storage with batched lookup, reservations and allocation.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct RustDramL1 {
    state: Mutex<Index>,
    arena: Arc<Mutex<Arena>>,
    alignment: usize,
    write_ttl: Duration,
    read_ttl: Duration,
}

#[pymethods]
impl RustDramL1 {
    #[new]
    #[pyo3(signature = (capacity, alignment=4096, write_ttl_ms=600_000, read_ttl_ms=300_000))]
    fn new(
        capacity: usize,
        alignment: usize,
        write_ttl_ms: u32,
        read_ttl_ms: u32,
    ) -> PyResult<Self> {
        if capacity == 0 || !alignment.is_power_of_two() {
            return Err(PyValueError::new_err(
                "capacity must be positive and alignment a power of two",
            ));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(capacity)
            .map_err(|_| PyMemoryError::new_err("cannot reserve DRAM arena"))?;
        bytes.resize(capacity, 0);
        Ok(Self {
            state: Mutex::new(Index::default()),
            arena: Arc::new(Mutex::new(Arena {
                bytes,
                free: BTreeMap::from([(0, capacity)]),
                used: 0,
            })),
            alignment,
            write_ttl: Duration::from_millis(u64::from(write_ttl_ms)),
            read_ttl: Duration::from_millis(u64::from(read_ttl_ms)),
        })
    }

    /// Reserve aligned space atomically for the eligible keys in this batch.
    #[pyo3(signature = (batch, size, temporary, tag="", *, allow_resident=false))]
    fn reserve_write(
        &self,
        py: Python<'_>,
        batch: &ObjectKeyBatch,
        size: usize,
        temporary: Vec<bool>,
        tag: &str,
        allow_resident: bool,
    ) -> PyResult<Vec<Outcome>> {
        if size == 0 || temporary.len() != batch.keys().len() {
            return Err(PyValueError::new_err(
                "positive size and one temporary flag per key required",
            ));
        }
        Ok(py.detach(|| {
            let mut state = self.state.lock().unwrap();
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
                .map(|_| Arena::allocate(&self.arena, size, self.alignment))
                .collect();
            if let Some(blocks) = blocks {
                let deadline = Instant::now() + self.write_ttl;
                for ((position, key), block) in eligible.into_iter().zip(blocks) {
                    let writers = state.staging.entry(key.into_owned()).or_default();
                    let grant = Arc::new(WriteGrant {
                        deadline,
                        state: Mutex::new(WriteState {
                            active: true,
                            initialized: false,
                        }),
                    });
                    writers.insert(
                        tag.to_owned(),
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
            let mut state = self.state.lock().unwrap();
            let now = Instant::now();
            batch
                .keys()
                .zip(&handles)
                .map(|(key, handle)| {
                    let code = state.finish_write(key, handle.as_ref(), tag, now, true);
                    if !matches!(code, Code::Success) {
                        return outcome(code);
                    }
                    // Successful admission leaves this key resident under the same guard.
                    let resident = state.resident.get_mut(&key).expect("committed resident");
                    (
                        Code::Success as u32,
                        Some(resident.reserve(now, self.read_ttl, count)),
                    )
                })
                .collect()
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
        let count = read_locks.clamp(1, 128);
        py.detach(|| {
            let mut state = self.state.lock().unwrap();
            let now = Instant::now();
            batch
                .keys()
                .map(|key| {
                    if let Some(entry) = state.resident.get_mut(&key) {
                        (
                            Code::Success as u32,
                            Some(entry.reserve(now, self.read_ttl, count)),
                        )
                    } else {
                        outcome(Code::Missing)
                    }
                })
                .collect()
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
        let handles = owned_handles(batch, handles)?;
        let count = read_locks.clamp(1, 128);
        Ok(py.detach(|| {
            let mut state = self.state.lock().unwrap();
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
                    }
                    code as u32
                })
                .collect()
        }))
    }

    /// Delete resident objects and expired staging entries.
    #[pyo3(signature = (batch, force=false))]
    fn delete(&self, py: Python<'_>, batch: &ObjectKeyBatch, force: bool) -> Vec<u32> {
        py.detach(|| {
            let mut state = self.state.lock().unwrap();
            let now = Instant::now();
            batch
                .keys()
                .map(|key| state.delete(key, now, force) as u32)
                .collect()
        })
    }

    /// Report aligned bytes in use, including blocks retained by handles.
    fn memory_usage(&self) -> (usize, usize) {
        let arena = self.arena.lock().unwrap();
        (arena.used, arena.bytes.len())
    }
}

impl RustDramL1 {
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
            let mut state = self.state.lock().unwrap();
            let now = Instant::now();
            batch
                .keys()
                .zip(&handles)
                .map(|(key, handle)| {
                    state.finish_write(key, handle.as_ref(), tag, now, admit) as u32
                })
                .collect()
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
    fn returned_blocks_coalesce_in_both_directions() {
        let arena = Arc::new(Mutex::new(Arena {
            bytes: vec![0; 24],
            free: BTreeMap::from([(0, 24)]),
            used: 0,
        }));
        let left = Arena::allocate(&arena, 4, 8).unwrap();
        let middle = Arena::allocate(&arena, 4, 8).unwrap();
        let right = Arena::allocate(&arena, 4, 8).unwrap();
        assert!(Arena::allocate(&arena, 1, 8).is_none());
        drop((left, right, middle));
        let full = Arena::allocate(&arena, 24, 8).unwrap();
        assert_eq!((full.offset, full.size), (0, 24));
    }
}
