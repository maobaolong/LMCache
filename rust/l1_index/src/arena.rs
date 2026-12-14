// SPDX-License-Identifier: Apache-2.0

//! Private DRAM suballocator for the manager. The Python owner holds one real
//! LMCache allocation for the lifetime of the arena. A handle is a one-based
//! byte offset, never a Python object address. Zero still denotes a miss.
use super::{value_error, L1Index};
use crate::index::{Index, SUCCESS};
use parking_lot::Mutex;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::ops::Range;

#[derive(Default)]
struct Space {
    // Sorted and coalesced on demand when a different layout needs larger runs.
    free: Vec<Range<usize>>,
    // Physical lengths indexed by aligned page. A retired page remains owned
    // until its last external pin drains. Lengths are measured in pages.
    sizes: Vec<usize>,
    used: usize,
    live: usize,
}

impl Space {
    fn new(pages: usize) -> Self {
        let mut space = Self::default();
        space.free.push(0..pages);
        space
    }

    fn coalesce(&mut self) {
        self.free.sort_unstable_by_key(|r| r.start);
        let mut n = 0;
        for i in 0..self.free.len() {
            if n > 0 && self.free[n - 1].end == self.free[i].start {
                self.free[n - 1].end = self.free[i].end;
            } else {
                self.free.swap(n, i);
                n += 1;
            }
        }
        self.free.truncate(n);
        self.free.reverse();
    }

    fn take(&mut self, n: usize, pages: usize, align: usize) -> Option<Vec<u8>> {
        let mut handles = Vec::with_capacity(n * 8);
        for pass in 0..2 {
            let mut i = self.free.len();
            while i > 0 && handles.len() / 8 < n {
                i -= 1;
                let range = &mut self.free[i];
                let count = (n - handles.len() / 8).min(range.len() / pages);
                let end = range.start + count * pages;
                if self.sizes.len() < end {
                    self.sizes.resize(end, 0);
                }
                for pos in (range.start..end).step_by(pages) {
                    self.sizes[pos] = pages;
                    handles.extend_from_slice(&((pos * align) as u64 + 1).to_ne_bytes());
                }
                self.live += count;
                self.used += count * pages;
                range.start = end;
                if range.start == range.end {
                    self.free.swap_remove(i);
                }
            }
            if handles.len() / 8 == n {
                return Some(handles);
            }
            if pass == 0 {
                self.coalesce();
            }
        }
        for handle in handles.chunks_exact(8) {
            self.release(page(handle, align));
        }
        None
    }

    fn release(&mut self, pos: usize) {
        let count = std::mem::take(&mut self.sizes[pos]);
        debug_assert_ne!(count, 0);
        self.live -= 1;
        self.used -= count;
        if let Some(last) = self.free.last_mut() {
            if last.end == pos {
                last.end += count;
                return;
            }
        }
        self.free.push(pos..pos + count);
    }
}

fn page(handle: &[u8], align: usize) -> usize {
    (u64::from_ne_bytes(handle.try_into().unwrap()) as usize - 1) / align
}

#[pyclass(frozen, module = "lmcache_l1_index_rs")]
pub(crate) struct _Arena {
    #[pyo3(get)]
    index: Py<L1Index>,
    space: Mutex<Space>,
    eviction: Mutex<()>,
    align: usize,
    capacity: usize,
}

#[pymethods]
impl _Arena {
    #[new]
    fn new(py: Python<'_>, hash_len: i64, capacity: usize, align: usize) -> PyResult<Self> {
        if !align.is_power_of_two() || !capacity.is_multiple_of(align) {
            return Err(PyValueError::new_err("invalid arena alignment"));
        }
        Ok(Self {
            index: Py::new(py, L1Index::new(hash_len)?)?,
            space: Mutex::new(Space::new(capacity / align)),
            align,
            capacity,
            eviction: Mutex::new(()),
        })
    }

    fn fits(&self, count: usize, stride: usize) -> bool {
        if stride == 0 || !stride.is_multiple_of(self.align) {
            return false;
        }
        let mut space = self.space.lock();
        space.coalesce();
        space
            .free
            .iter()
            .map(|r| r.len() / (stride / self.align))
            .sum::<usize>()
            >= count
    }

    fn used(&self) -> usize {
        self.space.lock().used * self.align
    }

    fn allocation_count(&self) -> usize {
        self.space.lock().live
    }

    /// The caller must hold a write reservation or a read grant. This
    /// validates current bounds, but the offset itself is not a lease.
    fn extent(&self, handle: u64) -> PyResult<usize> {
        let off = handle.wrapping_sub(1);
        if off >= self.capacity as u64 || !off.is_multiple_of(self.align as u64) {
            return Err(PyValueError::new_err("invalid offset"));
        }
        let space = self.space.lock();
        let pages = space
            .sizes
            .get(off as usize / self.align)
            .copied()
            .unwrap_or(0);
        if pages == 0 || pages & RETIRED != 0 {
            return Err(PyValueError::new_err("offset is not live"));
        }
        Ok(pages * self.align)
    }

    /// All-or-nothing admission for the input allocation. Give rejects back
    /// before returning. No Python tensor or handle is created for a reject.
    fn reserve<'py>(
        &self,
        py: Python<'py>,
        prefix: u32,
        rank: i64,
        hashes: &[u8],
        stride: usize,
    ) -> PyResult<Option<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)>> {
        let ix = &self.index.get().inner;
        let n = ix.check_batch(prefix, hashes, None).map_err(value_error)?;
        if stride == 0 || !stride.is_multiple_of(self.align) {
            return Err(PyValueError::new_err("unaligned DRAM stride"));
        }
        let outcome = py.allow_threads(|| {
            if n > self.capacity / stride {
                return None;
            }
            let mut handles = self.space.lock().take(n, stride / self.align, self.align)?;
            // All inputs were validated above. Prefix IDs never expire.
            let status = ix
                .reserve_write(prefix, rank, hashes, &handles)
                .expect("valid reservation");
            if status.iter().any(|&s| s != SUCCESS) {
                let mut space = self.space.lock();
                for (&s, handle) in status.iter().zip(handles.chunks_exact_mut(8)) {
                    if s != SUCCESS {
                        space.release(page(handle, self.align));
                        handle.fill(0);
                    }
                }
            }
            Some((status, handles))
        });
        Ok(outcome.map(|(s, h)| (PyBytes::new(py, &s), PyBytes::new(py, &h))))
    }

    /// Packed users hold read grants until all accesses complete. Object
    /// users defer recycling until Python has also checked external pins.
    fn evict<'py>(&self, py: Python<'py>, count: usize, defer: bool) -> Bound<'py, PyBytes> {
        let ix: &Index = &self.index.get().inner;
        let handles = py.allow_threads(|| {
            // The index permits a short eviction when competing evictors
            // race on the same candidates. Serialize only victim selection.
            let handles = {
                let _guard = self.eviction.lock();
                ix.evict(count)
            };
            let mut space = self.space.lock();
            for h in handles.chunks_exact(8) {
                let pos = page(h, self.align);
                if defer {
                    space.sizes[pos] |= RETIRED;
                } else {
                    space.release(pos);
                }
            }
            handles
        });
        PyBytes::new(py, &handles)
    }

    fn reclaim(&self, handles: &[u8]) -> PyResult<()> {
        if !handles.len().is_multiple_of(8) {
            return Err(PyValueError::new_err("invalid handles"));
        }
        let mut space = self.space.lock();
        for h in handles.chunks_exact(8) {
            let off = u64::from_ne_bytes(h.try_into().unwrap()).wrapping_sub(1);
            if off >= self.capacity as u64 || !off.is_multiple_of(self.align as u64) {
                return Err(PyValueError::new_err("invalid offset"));
            }
            let pos = page(h, self.align);
            if space.sizes.get(pos).copied().unwrap_or(0) & RETIRED == 0 {
                return Err(PyRuntimeError::new_err("slot is not retired"));
            }
            space.sizes[pos] &= !RETIRED;
            space.release(pos);
        }
        Ok(())
    }
}

const RETIRED: usize = 1 << (usize::BITS - 1);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragmented_reuse_and_rollback() {
        let mut space = Space::new(6);
        assert_eq!(space.take(6, 1, 64).unwrap().len(), 48);
        for i in [1, 3, 2, 5] {
            space.release(i);
        }
        assert!(space.take(2, 2, 64).is_none());
        assert_eq!(space.used, 2);
        assert_eq!(space.live, 2);
        let h = space.take(1, 3, 64).unwrap();
        assert_eq!(page(&h, 64), 1);
        assert_eq!(space.used, 5);
        assert_eq!(space.live, 3);
    }
}
