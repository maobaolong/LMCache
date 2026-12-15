// SPDX-License-Identifier: Apache-2.0

use super::object_key_identity::{
    KvRank, ObjectKeyContext, ObjectKeyData, ObjectKeyIdentity, ObjectKeyRef,
};
use num_bigint::BigInt;
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict, PyList, PyMapping, PySlice, PyString};
use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

enum ObjectKeyBatchData {
    Grid {
        hashes: HashBytes,
        hash_ranges: HashRanges,
        kv_ranks: Vec<KvRank>,
        context: Arc<ObjectKeyContext>,
    },
    Keys(Vec<ObjectKeyData>),
}

enum HashBytes {
    Owned(Vec<u8>),
    Packed(PyBackedBytes),
}

impl AsRef<[u8]> for HashBytes {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Packed(bytes) => bytes,
        }
    }
}

enum HashRanges {
    Offsets(Vec<usize>),
    Fixed(usize),
}

impl HashRanges {
    fn range(&self, position: usize) -> std::ops::Range<usize> {
        match self {
            Self::Offsets(offsets) => offsets[position]..offsets[position + 1],
            Self::Fixed(width) => position * width..(position + 1) * width,
        }
    }
}

/// A batch for one group, ordered by chunk hash then by KV rank.
// PyO3 provides sequence indexing by default. With the sequence flag, CPython
// adjusts negative indices before our __getitem__ normalizes them again.
#[pyclass(from_py_object, frozen, module = "lmcache.v1.distributed._rust_core")]
#[derive(Clone)]
pub(super) struct ObjectKeyBatch {
    // Hints are positional. Slices and gathered batches start with no hints.
    // Only repeated public reservations need the weak order check. A single
    // escaped view or batch must never hold any of the caller's keys alive.
    pub(super) requests: Arc<OnceLock<Vec<crate::result_rows::Request>>>,
    pub(super) recency: Arc<OnceLock<crate::eviction::TouchSlots>>,
    pub(super) slots: Arc<OnceLock<Vec<crate::dram_l1::ReadSlot>>>,
    data: Arc<ObjectKeyBatchData>,
    selection: Option<Arc<Vec<usize>>>,
    start: isize,
    step: isize,
    len: isize,
}

impl ObjectKeyBatch {
    pub(super) fn from_parts<'a>(
        chunk_hashes: impl ExactSizeIterator<Item = &'a [u8]>,
        kv_ranks: Vec<BigInt>,
        context: Arc<ObjectKeyContext>,
    ) -> Option<Self> {
        let len = chunk_hashes.len().checked_mul(kv_ranks.len())?;
        let len = isize::try_from(len).ok()?;
        let mut hashes = Vec::new();
        let mut hash_offsets = Vec::with_capacity(chunk_hashes.len() + 1);
        hash_offsets.push(0);
        for hash in chunk_hashes {
            hashes.extend_from_slice(hash);
            hash_offsets.push(hashes.len());
        }
        Some(Self {
            requests: Default::default(),
            recency: Default::default(),
            slots: Default::default(),
            data: Arc::new(ObjectKeyBatchData::Grid {
                hashes: HashBytes::Owned(hashes),
                hash_ranges: HashRanges::Offsets(hash_offsets),
                kv_ranks: kv_ranks.into_iter().map(KvRank::from).collect(),
                context,
            }),
            selection: None,
            start: 0,
            step: 1,
            len,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.len as usize
    }

    pub(super) fn keys(
        &self,
    ) -> impl ExactSizeIterator<Item = ObjectKeyRef<'_>> + DoubleEndedIterator {
        (0..self.len()).map(|index| self.key_at(index))
    }

    /// Borrow a key without cloning its rank, hash bytes, or context.
    pub(super) fn get_key(&self, index: usize) -> Option<ObjectKeyRef<'_>> {
        if index >= self.len() {
            return None;
        }
        Some(self.key_at(index))
    }

    fn key_at(&self, index: usize) -> ObjectKeyRef<'_> {
        let position = self.position(index);
        match self.data.as_ref() {
            ObjectKeyBatchData::Grid {
                hashes,
                hash_ranges,
                kv_ranks,
                context,
            } => {
                let chunk = position / kv_ranks.len();
                let rank = position % kv_ranks.len();
                ObjectKeyRef {
                    chunk_hash: &hashes.as_ref()[hash_ranges.range(chunk)],
                    kv_rank: &kv_ranks[rank],
                    context,
                }
            }
            ObjectKeyBatchData::Keys(keys) => keys[position].as_key(),
        }
    }

    fn position(&self, index: usize) -> usize {
        let position = (self.start + index as isize * self.step) as usize;
        self.selection
            .as_ref()
            .map_or(position, |indices| indices[position])
    }

    fn slice(&self, slice: &Bound<'_, PySlice>) -> PyResult<Self> {
        let indices = slice.indices(self.len)?;
        let len = indices.slicelength as isize;
        // Empty views never dereference their start. The stride is immaterial
        // for a singleton and need not multiply potentially huge slice steps.
        let start = if len == 0 {
            0
        } else {
            self.start + indices.start * self.step
        };
        let step = if len < 2 { 1 } else { self.step * indices.step };
        Ok(Self {
            requests: Default::default(),
            recency: Default::default(),
            slots: Default::default(),
            data: Arc::clone(&self.data),
            selection: self.selection.clone(),
            start,
            step,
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

    /// Snapshot heterogeneous Python ObjectKeyIdentity values in input order.
    #[staticmethod]
    fn from_identities(identities: Vec<Bound<'_, PyAny>>) -> PyResult<Self> {
        let len = isize::try_from(identities.len())
            .map_err(|_| PyOverflowError::new_err("too many keys in batch"))?;
        let keys = identities
            .into_iter()
            .map(|identity| {
                let model_name = identity.getattr("model_name")?;
                let salt = identity.getattr("cache_salt")?;
                let tags = identity.getattr("tags")?;
                let context = ObjectKeyContext::new(
                    model_name.cast()?,
                    identity.getattr("object_group_id")?.extract()?,
                    Some(salt.cast()?),
                    Some(tags.cast()?),
                )?
                .shared();
                let hash = identity.getattr("chunk_hash")?;
                let rank = KvRank::from(identity.getattr("kv_rank")?.extract::<BigInt>()?);
                Ok(ObjectKeyRef {
                    chunk_hash: hash.cast::<PyBytes>()?.as_bytes(),
                    kv_rank: &rank,
                    context: &context,
                }
                .into_owned())
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            requests: Default::default(),
            recency: Default::default(),
            slots: Default::default(),
            data: Arc::new(ObjectKeyBatchData::Keys(keys)),
            selection: None,
            start: 0,
            step: 1,
            len,
        })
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
        let context = ObjectKeyContext::new(model_name, object_group_id, cache_salt, tags)?;
        Self::from_parts(
            chunk_hashes.iter().map(|hash| hash.as_bytes()),
            kv_ranks,
            context.shared(),
        )
        .ok_or_else(|| PyOverflowError::new_err("too many keys in batch"))
    }

    /// Decode a contiguous run of fixed-width wire hashes into one native grid.
    #[staticmethod]
    #[pyo3(signature = (hashes, width, start, end, kv_ranks, model_name, object_group_id, cache_salt, tags))]
    #[allow(clippy::too_many_arguments)]
    fn from_packed(
        hashes: &Bound<'_, PyBytes>,
        width: usize,
        start: usize,
        end: usize,
        kv_ranks: Vec<BigInt>,
        model_name: &Bound<'_, PyString>,
        object_group_id: BigInt,
        cache_salt: &Bound<'_, PyString>,
        tags: &Bound<'_, PyMapping>,
    ) -> PyResult<Self> {
        let bytes = hashes.as_bytes();
        if width == 0 || bytes.len() % width != 0 || start > end || end > bytes.len() / width {
            return Err(PyValueError::new_err("invalid packed chunk hash range"));
        }
        let len = (end - start)
            .checked_mul(kv_ranks.len())
            .and_then(|len| isize::try_from(len).ok())
            .ok_or_else(|| PyOverflowError::new_err("too many keys in batch"))?;
        let context =
            ObjectKeyContext::new(model_name, object_group_id, Some(cache_salt), Some(tags))?;
        Ok(Self {
            requests: Default::default(),
            recency: Default::default(),
            slots: Default::default(),
            data: Arc::new(ObjectKeyBatchData::Grid {
                // A view must keep immutable storage alive across detached reads.
                // Copy subranges to avoid pinning an entire request, and subclasses
                // to avoid reference cycles through Python attributes.
                hashes: if start == 0
                    && end * width == bytes.len()
                    && hashes.is_exact_instance_of::<PyBytes>()
                {
                    HashBytes::Packed(hashes.clone().into())
                } else {
                    HashBytes::Owned(bytes[start * width..end * width].to_vec())
                },
                hash_ranges: HashRanges::Fixed(width),
                kv_ranks: kv_ranks.into_iter().map(KvRank::from).collect(),
                context: context.shared(),
            }),
            selection: None,
            start: 0,
            step: 1,
            len,
        })
    }

    /// Gather a compact view without constructing individual key identities.
    fn select(&self, positions: Vec<usize>) -> PyResult<Self> {
        if positions.iter().any(|&pos| pos >= self.len()) {
            return Err(PyIndexError::new_err("object key batch index out of range"));
        }
        let len = isize::try_from(positions.len())
            .map_err(|_| PyOverflowError::new_err("too many keys in batch"))?;
        let indices = positions
            .into_iter()
            .map(|pos| self.position(pos))
            .collect();
        Ok(Self {
            requests: Default::default(),
            recency: Default::default(),
            slots: Default::default(),
            data: Arc::clone(&self.data),
            selection: Some(Arc::new(indices)),
            start: 0,
            step: 1,
            len,
        })
    }

    /// Compare a reconstructed worker batch with the captured lookup view.
    fn matches(&self, other: &Self) -> bool {
        self.len() == other.len() && self.keys().eq(other.keys())
    }

    fn has_duplicates(&self) -> bool {
        let mut seen = HashSet::with_capacity(self.len());
        self.keys().any(|key| !seen.insert(key))
    }

    fn __len__(&self) -> usize {
        self.len()
    }

    fn __getitem__(&self, item: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = item.py();
        if let Ok(slice) = item.cast::<PySlice>() {
            return Ok(Py::new(py, self.slice(slice)?)?.into_any());
        }

        let index = item.extract::<isize>().map_err(|err| {
            if err.is_instance_of::<PyOverflowError>(py) {
                PyIndexError::new_err("object key batch index out of range")
            } else {
                err
            }
        })?;
        let index = if index < 0 { index + self.len } else { index };
        let key = usize::try_from(index)
            .ok()
            .and_then(|index| self.get_key(index))
            .ok_or_else(|| PyIndexError::new_err("object key batch index out of range"))?;
        Ok(Py::new(py, ObjectKeyIdentity::from_data(key.into_owned()))?.into_any())
    }
}
