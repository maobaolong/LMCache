// SPDX-License-Identifier: Apache-2.0

use super::dram_l1::ShardPlanData;
use super::object_key_identity::{
    KvRank, ObjectKeyContext, ObjectKeyData, ObjectKeyIdentity, ObjectKeyRef,
};
use num_bigint::BigInt;
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyMapping, PySlice, PyString};
use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

enum ObjectKeyBatchData {
    Grid {
        hashes: Vec<u8>,
        hash_ranges: HashRanges,
        kv_ranks: Vec<KvRank>,
        context: Arc<ObjectKeyContext>,
    },
    Keys(Vec<ObjectKeyData>),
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
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
#[derive(Clone)]
pub(super) struct ObjectKeyBatch {
    data: Arc<ObjectKeyBatchData>,
    selection: Option<Arc<Vec<usize>>>,
    start: isize,
    step: isize,
    len: isize,
    pub(super) shard_plan: OnceLock<(u64, Arc<ShardPlanData>)>,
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
            data: Arc::new(ObjectKeyBatchData::Grid {
                hashes,
                hash_ranges: HashRanges::Offsets(hash_offsets),
                kv_ranks: kv_ranks.into_iter().map(KvRank::from).collect(),
                context,
            }),
            selection: None,
            start: 0,
            step: 1,
            len,
            shard_plan: OnceLock::new(),
        })
    }

    pub(super) fn len(&self) -> usize {
        self.len as usize
    }

    pub(super) fn same_view(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
            && self.start == other.start
            && self.step == other.step
            && self.len == other.len
            && match (&self.selection, &other.selection) {
                (None, None) => true,
                (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                _ => false,
            }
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
                    chunk_hash: &hashes[hash_ranges.range(chunk)],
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
            data: Arc::clone(&self.data),
            selection: self.selection.clone(),
            start,
            step,
            len,
            shard_plan: OnceLock::new(),
        })
    }
}

#[pymethods]
impl ObjectKeyBatch {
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
                let context = Arc::new(ObjectKeyContext::new(
                    model_name.cast()?,
                    identity.getattr("object_group_id")?.extract()?,
                    Some(salt.cast()?),
                    Some(tags.cast()?),
                )?);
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
            data: Arc::new(ObjectKeyBatchData::Keys(keys)),
            selection: None,
            start: 0,
            step: 1,
            len,
            shard_plan: OnceLock::new(),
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
            Arc::new(context),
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
        let hashes = hashes.as_bytes();
        if width == 0 || hashes.len() % width != 0 || start > end || end > hashes.len() / width {
            return Err(PyValueError::new_err("invalid packed chunk hash range"));
        }
        let len = (end - start)
            .checked_mul(kv_ranks.len())
            .and_then(|len| isize::try_from(len).ok())
            .ok_or_else(|| PyOverflowError::new_err("too many keys in batch"))?;
        let context =
            ObjectKeyContext::new(model_name, object_group_id, Some(cache_salt), Some(tags))?;
        Ok(Self {
            data: Arc::new(ObjectKeyBatchData::Grid {
                hashes: hashes[start * width..end * width].to_vec(),
                hash_ranges: HashRanges::Fixed(width),
                kv_ranks: kv_ranks.into_iter().map(KvRank::from).collect(),
                context: Arc::new(context),
            }),
            selection: None,
            start: 0,
            step: 1,
            len,
            shard_plan: OnceLock::new(),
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
            data: Arc::clone(&self.data),
            selection: Some(Arc::new(indices)),
            start: 0,
            step: 1,
            len,
            shard_plan: OnceLock::new(),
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
