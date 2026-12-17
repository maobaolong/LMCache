// SPDX-License-Identifier: Apache-2.0

use self::BatchData::{Grid, Keys};
use super::object_key_identity::{
    KvRank, ObjectKeyContext, ObjectKeyData, ObjectKeyIdentity, ObjectKeyRef,
};
use num_bigint::BigInt;
use pyo3::exceptions::{PyIndexError, PyMemoryError, PyOverflowError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict, PyIterator, PyList, PyMapping, PySlice, PyString};
use std::collections::HashSet;
use std::sync::{Arc, LazyLock, OnceLock};

struct BatchIndex(isize);

impl<'py> FromPyObject<'_, 'py> for BatchIndex {
    type Error = PyErr;

    fn extract(item: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        // SAFETY: item is bound to Python. A null exception clips oversized
        // integers to isize limits, both out of bounds even for negative indexing.
        let index = unsafe { ffi::PyNumber_AsSsize_t(item.as_ptr(), std::ptr::null_mut()) };
        if index == -1 {
            if let Some(err) = PyErr::take(item.py()) {
                return Err(err);
            }
        }
        Ok(Self(index))
    }
}

pub(super) enum BatchData {
    Grid(Hashes, Vec<KvRank>, Arc<ObjectKeyContext>),
    Keys(Vec<ObjectKeyData>),
}

pub(super) enum Hashes {
    Variable(Vec<u8>, Vec<usize>),
    // Erase the Python owner so standalone Rust tests need no CPython linkage.
    Fixed(Box<dyn std::ops::Deref<Target = [u8]> + Send + Sync>, usize),
}

impl Hashes {
    fn is_valid(&self) -> bool {
        match self {
            Self::Fixed(bytes, width) => *width != 0 && bytes.len() % width == 0,
            Self::Variable(bytes, offsets) => {
                offsets.first() == Some(&0)
                    && offsets.last() == Some(&bytes.len())
                    && offsets.is_sorted()
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Variable(_, offsets) => offsets.len() - 1,
            Self::Fixed(bytes, width) => bytes.len() / width,
        }
    }

    fn get(&self, i: usize) -> &[u8] {
        match self {
            Self::Variable(bytes, offsets) => &bytes[offsets[i]..offsets[i + 1]],
            Self::Fixed(bytes, width) => &bytes[i * width..(i + 1) * width],
        }
    }
}

/// A view over a chunk/rank grid or an ordered list of individual identities.
// Keep the default slots so CPython leaves negative indexing to __getitem__.
#[pyclass(from_py_object, frozen, module = "lmcache.v1.distributed._rust_core")]
#[derive(Clone)]
pub(super) struct ObjectKeyBatch {
    // Hints are positional. Slices and gathered batches start with no hints.
    // Only repeated public reservations need the weak order check. A single
    // escaped view or batch must never hold any of the caller's keys alive.
    pub(super) requests: Arc<OnceLock<Vec<crate::result_rows::Request>>>,
    pub(super) recency: Arc<OnceLock<crate::eviction::TouchSlots>>,
    pub(super) slots: Arc<OnceLock<Vec<crate::dram_l1::ReadSlot>>>,
    data: Arc<BatchData>,
    selection: Option<Arc<Vec<usize>>>,
    start: isize,
    step: isize,
    len: isize,
}

impl ObjectKeyBatch {
    pub(super) fn checked_len(chunks: usize, ranks: usize) -> Option<isize> {
        isize::try_from(chunks.checked_mul(ranks)?).ok()
    }

    pub(super) fn from_data(data: BatchData) -> Option<Self> {
        let len = match &data {
            Grid(hashes, _, _) if !hashes.is_valid() => return None,
            Grid(hashes, ranks, _) => Self::checked_len(hashes.len(), ranks.len())?,
            Keys(keys) => isize::try_from(keys.len()).ok()?,
        };
        let data = if len == 0 {
            static EMPTY: LazyLock<Arc<BatchData>> = LazyLock::new(|| Arc::new(Keys(Vec::new())));
            Arc::clone(&EMPTY)
        } else {
            Arc::new(data)
        };
        Some(Self {
            requests: Default::default(),
            recency: Default::default(),
            slots: Default::default(),
            data,
            selection: None,
            start: 0,
            step: 1,
            len,
        })
    }

    fn build(data: BatchData) -> PyResult<Self> {
        Self::from_data(data).ok_or_else(|| PyOverflowError::new_err("too many keys in batch"))
    }

    pub(super) fn keys(
        &self,
    ) -> impl ExactSizeIterator<Item = ObjectKeyRef<'_>> + DoubleEndedIterator {
        (0..self.len()).map(|index| self.key_at(index))
    }

    /// Borrow a key without cloning its rank, hash bytes, or context.
    pub(super) fn get_key(&self, index: usize) -> Option<ObjectKeyRef<'_>> {
        (index < self.len()).then(|| self.key_at(index))
    }

    fn key_at(&self, index: usize) -> ObjectKeyRef<'_> {
        let position = self.position(index);
        match self.data.as_ref() {
            Grid(hashes, ranks, context) => ObjectKeyRef {
                chunk_hash: hashes.get(position / ranks.len()),
                kv_rank: &ranks[position % ranks.len()],
                context,
            },
            Keys(keys) => keys[position].as_key(),
        }
    }

    fn position(&self, index: usize) -> usize {
        let position = (self.start + index as isize * self.step) as usize;
        self.selection
            .as_ref()
            .map_or(position, |indices| indices[position])
    }

    // A thread handoff costs more than scanning a short request. Only scan
    // immutable Rust data here, including bytes pinned by the packed owner.
    pub(super) fn is_short(&self) -> bool {
        self.len() < 128
    }

    fn scan<T: Send>(&self, py: Python<'_>, f: impl FnOnce() -> T + Send) -> T {
        if self.is_short() {
            f()
        } else {
            py.detach(f)
        }
    }

    fn contains_duplicates(&self) -> PyResult<bool> {
        fn repeated<T: Eq + std::hash::Hash>(items: impl Iterator<Item = T>) -> PyResult<bool> {
            // Reserve a bounded first page. A grid can describe far more
            // identities than its backing bytes, and may repeat immediately.
            let mut seen = HashSet::with_hasher(foldhash::fast::RandomState::default());
            seen.try_reserve(items.size_hint().0.min(4096))
                .map_err(|_| PyMemoryError::new_err("cannot allocate duplicate check"))?;
            for item in items {
                seen.try_reserve(1)
                    .map_err(|_| PyMemoryError::new_err("cannot allocate duplicate check"))?;
                if !seen.insert(item) {
                    return Ok(true);
                }
            }
            Ok(false)
        }

        match (self.data.as_ref(), &self.selection) {
            _ if self.len() < 2 => Ok(false),
            // A complete grid repeats a key exactly when either axis repeats.
            (Grid(hashes, ranks, _), None) if self.len() == hashes.len() * ranks.len() => {
                let chunks = (0..hashes.len()).map(|i| hashes.get(i));
                Ok(repeated(ranks.iter())? || repeated(chunks)?)
            }
            _ => repeated(self.keys()),
        }
    }

    fn slice(&self, start: isize, step: isize, len: isize) -> PyResult<Self> {
        if len == 0 {
            return Self::build(Keys(vec![]));
        }
        Ok(Self {
            requests: Default::default(),
            recency: Default::default(),
            slots: Default::default(),
            data: Arc::clone(&self.data),
            selection: self.selection.clone(),
            start: self.start + start * self.step,
            // A singleton has no stride. Multiplying large slice steps can overflow.
            step: if len == 1 { 1 } else { self.step * step },
            len,
        })
    }
}

#[pymethods]
impl ObjectKeyBatch {
    #[pyo3(signature = (keys, value, key_type=None))]
    fn _success_rows<'py>(
        &self,
        keys: &Bound<'py, PyList>,
        value: &Bound<'py, PyAny>,
        key_type: Option<&Bound<'py, pyo3::types::PyType>>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        if self.requests.get().is_none() {
            return match key_type {
                Some(ty) => crate::result_rows::Rows::success(keys, value, ty),
                None => Ok(None),
            };
        }
        let rows = crate::result_rows::Rows::new(keys.py(), self.requests.get(), keys.len())?;
        for pos in 0..keys.len() {
            if !rows.try_planned(keys, pos, value)? {
                rows.dict.set_item(keys.get_item(pos)?, value)?;
            }
        }
        Ok(Some(rows.dict))
    }

    // Compare snapshots by identity. Equal values can belong to distinct
    // requests and identity comparison never invokes user-defined __eq__.
    #[staticmethod]
    #[pyo3(signature=(previous,current,exact=None))]
    fn _same_identities(
        previous: &Bound<'_, PyList>,
        current: &Bound<'_, PyList>,
        exact: Option<&Bound<'_, pyo3::types::PyType>>,
    ) -> bool {
        let len = previous.len();
        if len != current.len() {
            return false;
        }
        #[cfg(not(Py_GIL_DISABLED))]
        {
            // SAFETY: Both lists stay alive under the GIL. The indices are
            // in bounds, and no Python callback can mutate either list here.
            // Only compare the borrowed pointers, never retain them.
            (0..len as isize).all(|i| unsafe {
                let key = pyo3::ffi::PyList_GetItem(previous.as_ptr(), i);
                key == pyo3::ffi::PyList_GetItem(current.as_ptr(), i)
                    && exact.is_none_or(|ty| pyo3::ffi::Py_TYPE(key) == ty.as_type_ptr())
            })
        }
        #[cfg(Py_GIL_DISABLED)]
        {
            previous
                .iter()
                .zip(current.iter())
                .all(|(a, b)| a.is(&b) && exact.is_none_or(|ty| a.get_type().is(ty)))
        }
    }

    /// Build uniform status rows while comparing the live request keys.
    /// A mismatch discards the dictionary before any lock is released.
    fn _matched_success<'py>(
        &self,
        keys: &Bound<'py, PyList>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(requests) = self.requests.get().filter(|plan| plan.len() == keys.len()) else {
            return Ok(None);
        };
        crate::result_rows::Rows::matched(keys, requests, value)
    }

    fn _has_read_plan(&self) -> bool {
        self.requests.get().is_some()
    }

    fn _matches_read_keys(&self, keys: &Bound<'_, PyList>) -> bool {
        let Some(requests) = self.requests.get() else {
            return false;
        };
        crate::result_rows::matches(requests, keys)
    }

    /// Snapshot mixed Python and native identities, preserving order and duplicates.
    #[staticmethod]
    fn from_identities(identities: Vec<Bound<'_, PyAny>>) -> PyResult<Self> {
        let keys = identities.iter().map(ObjectKeyIdentity::snapshot);
        Self::build(Keys(keys.collect::<PyResult<_>>()?))
    }

    /// Compare the ordered identities of the two current views.
    fn matches(&self, py: Python<'_>, other: &Self) -> bool {
        self.len() == other.len() && self.scan(py, || self.keys().eq(other.keys()))
    }

    /// Check for repeated identities in the current view.
    fn has_duplicates(&self, py: Python<'_>) -> PyResult<bool> {
        self.scan(py, || self.contains_duplicates())
    }

    /// Snapshot the hashes, ranks and one group's common identity fields.
    #[new]
    #[pyo3(signature = (chunk_hashes, kv_ranks, model_name, object_group_id=BigInt::ZERO, cache_salt=None, tags=None))]
    fn new(
        chunk_hashes: Vec<Bound<'_, PyBytes>>,
        kv_ranks: Vec<BigInt>,
        model_name: &Bound<'_, PyString>,
        object_group_id: BigInt,
        cache_salt: Option<&Bound<'_, PyString>>,
        tags: Option<&Bound<'_, PyMapping>>,
    ) -> PyResult<Self> {
        let context = ObjectKeyContext::from_python(model_name, object_group_id, cache_salt, tags)?;
        if chunk_hashes.is_empty() || kv_ranks.is_empty() {
            return Self::build(Keys(vec![]));
        }
        let allocation = || PyMemoryError::new_err("cannot allocate batch hashes");
        let size = chunk_hashes
            .iter()
            .try_fold(0usize, |n, h| n.checked_add(h.as_bytes().len()))
            .ok_or_else(allocation)?;
        let (mut bytes, mut offsets) = (Vec::new(), Vec::new());
        bytes.try_reserve(size).map_err(|_| allocation())?;
        offsets
            .try_reserve(chunk_hashes.len() + 1)
            .map_err(|_| allocation())?;
        offsets.push(0);
        for hash in chunk_hashes {
            bytes.extend_from_slice(hash.as_bytes());
            offsets.push(bytes.len());
        }
        let hashes = Hashes::Variable(bytes, offsets);
        let ranks = kv_ranks.into_iter().map(KvRank::from).collect();
        Self::build(Grid(hashes, ranks, context))
    }

    /// Build a batch from fixed-width hashes in the chunk range [start, end).
    /// Ranks expand inside each chunk. Invalid widths or ranges raise ValueError.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn from_packed(
        hashes: &Bound<'_, PyBytes>,
        width: BigInt,
        start: BigInt,
        end: BigInt,
        kv_ranks: Vec<BigInt>,
        model_name: &Bound<'_, PyString>,
        object_group_id: BigInt,
        cache_salt: &Bound<'_, PyString>,
        tags: &Bound<'_, PyMapping>,
    ) -> PyResult<Self> {
        let invalid = || PyValueError::new_err("invalid packed chunk hash range");
        let to_usize = |value: BigInt| usize::try_from(value).map_err(|_| invalid());
        let (width, start, end) = (to_usize(width)?, to_usize(start)?, to_usize(end)?);
        let bytes = hashes.as_bytes();
        if width == 0 || bytes.len() % width != 0 || start > end || end > bytes.len() / width {
            return Err(invalid());
        }
        let (salt, tags) = (Some(cache_salt), Some(tags));
        let context = ObjectKeyContext::from_python(model_name, object_group_id, salt, tags)?;
        if start == end || kv_ranks.is_empty() {
            return Self::build(Keys(vec![]));
        }
        // Only retain an entire immutable buffer. Copy subranges to avoid
        // pinning unused chunks, and subclasses to avoid cycles via attributes.
        let range = start * width..end * width;
        let packed = if range == (0..bytes.len()) && hashes.is_exact_instance_of::<PyBytes>() {
            Hashes::Fixed(Box::new(PyBackedBytes::from(hashes.clone())), width)
        } else {
            Hashes::Fixed(Box::new(bytes[range].to_vec()), width)
        };
        let ranks = kv_ranks.into_iter().map(KvRank::from).collect();
        Self::build(Grid(packed, ranks, context))
    }

    /// Gather nonnegative positions in this view, preserving order and duplicates.
    /// A position beyond the last key raises IndexError.
    fn select(&self, positions: Vec<BatchIndex>) -> PyResult<Self> {
        if positions.is_empty() {
            return Self::build(Keys(vec![]));
        }
        let mut selection = Vec::with_capacity(positions.len());
        // Flatten nested selections so lookup never walks a chain of views.
        for BatchIndex(pos) in positions {
            if pos >= self.len {
                return Err(PyIndexError::new_err("object key batch index out of range"));
            }
            let pos = usize::try_from(pos)
                .map_err(|_| PyOverflowError::new_err("can't convert negative int to unsigned"))?;
            selection.push(self.position(pos));
        }
        Ok(Self {
            requests: Default::default(),
            recency: Default::default(),
            slots: Default::default(),
            data: Arc::clone(&self.data),
            len: selection.len() as isize,
            selection: Some(Arc::new(selection)),
            start: 0,
            step: 1,
        })
    }

    #[pyo3(name = "__len__")]
    pub(super) fn len(&self) -> usize {
        self.len as usize
    }

    fn __reversed__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        let view = self.slice(self.len - 1, -1, self.len)?;
        Py::new(py, view)?.bind(py).as_any().try_iter()
    }

    fn __getitem__(&self, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = item.py();
        if let Ok(slice) = item.cast::<PySlice>() {
            let s = slice.indices(self.len)?;
            let view = self.slice(s.start, s.step, s.slicelength as isize)?;
            return Ok(Py::new(py, view)?.into_any());
        }

        let BatchIndex(index) = item.extract()?;
        let index = if index < 0 { index + self.len } else { index };
        let key = self
            .get_key(index as usize)
            .ok_or_else(|| PyIndexError::new_err("object key batch index out of range"))?;
        Ok(Py::new(py, ObjectKeyIdentity::from_data(key.into_owned()))?.into_any())
    }
}
