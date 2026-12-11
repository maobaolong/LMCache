// SPDX-License-Identifier: Apache-2.0

use num_bigint::{BigInt, Sign};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyMapping, PyString, PyTuple, PyType};
use std::collections::{hash_map::DefaultHasher, BTreeMap};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

#[derive(PartialEq, Eq, Hash)]
pub(super) struct ObjectKeyContext {
    model_name: Vec<u8>,
    object_group_id: BigInt,
    cache_salt: Vec<u8>,
    tags: BTreeMap<Vec<u8>, Vec<u8>>,
}

/// Keep common hash sizes inline for stored keys. Packed and Python-visible
/// identities still support arbitrary byte strings.
#[derive(PartialEq, Eq)]
enum OwnedChunkHash {
    Inline { bytes: [u8; 32], len: u8 },
    Long(Box<[u8]>),
}

impl OwnedChunkHash {
    fn inline(hash: &[u8]) -> Option<Self> {
        if hash.len() > 32 {
            return None;
        }
        let mut bytes = [0; 32];
        bytes[..hash.len()].copy_from_slice(hash);
        Some(Self::Inline {
            bytes,
            len: hash.len() as u8,
        })
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { bytes, len } => &bytes[..usize::from(*len)],
            Self::Long(bytes) => bytes,
        }
    }
}

/// Keep ordinary ranks inline, preserving arbitrary Python integers on the
/// compatibility path. Both constructors canonicalize the representation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum KvRank {
    Inline(i64),
    Wide(Arc<BigInt>),
}

impl From<BigInt> for KvRank {
    fn from(rank: BigInt) -> Self {
        match i64::try_from(&rank) {
            Ok(rank) => Self::Inline(rank),
            Err(_) => Self::Wide(Arc::new(rank)),
        }
    }
}

impl KvRank {
    fn as_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Self::Inline(rank) => Ok(rank.into_pyobject(py)?.into_any()),
            Self::Wide(rank) => Ok(rank.as_ref().into_pyobject(py)?.into_any()),
        }
    }
}

#[derive(PartialEq, Eq)]
pub(super) struct ObjectKeyData {
    chunk_hash: OwnedChunkHash,
    kv_rank: KvRank,
    context: Arc<ObjectKeyContext>,
}

/// Borrowed identity used for lookups while the batch or owned key is live.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ObjectKeyRef<'a> {
    pub(super) chunk_hash: &'a [u8],
    pub(super) kv_rank: &'a KvRank,
    pub(super) context: &'a Arc<ObjectKeyContext>,
}

impl ObjectKeyRef<'_> {
    pub(super) fn into_owned(self) -> ObjectKeyData {
        ObjectKeyData {
            chunk_hash: OwnedChunkHash::inline(self.chunk_hash)
                .unwrap_or_else(|| OwnedChunkHash::Long(self.chunk_hash.into())),
            kv_rank: self.kv_rank.clone(),
            context: Arc::clone(self.context),
        }
    }
}

impl hashbrown::Equivalent<ObjectKeyData> for ObjectKeyRef<'_> {
    fn equivalent(&self, key: &ObjectKeyData) -> bool {
        *self == key.as_key()
    }
}

impl ObjectKeyData {
    pub(super) fn as_key(&self) -> ObjectKeyRef<'_> {
        ObjectKeyRef {
            chunk_hash: self.chunk_hash.as_slice(),
            kv_rank: &self.kv_rank,
            context: &self.context,
        }
    }
}

impl Hash for ObjectKeyData {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_key().hash(state);
    }
}

#[pyclass(frozen, eq, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ObjectKeyIdentity {
    data: ObjectKeyData,
    cached_hash: OnceLock<u64>,
}

impl PartialEq for ObjectKeyIdentity {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
    }
}

impl ObjectKeyIdentity {
    pub(super) fn from_parts(
        chunk_hash: Vec<u8>,
        kv_rank: BigInt,
        context: Arc<ObjectKeyContext>,
    ) -> Self {
        Self::from_data(ObjectKeyData {
            chunk_hash: OwnedChunkHash::inline(&chunk_hash)
                .unwrap_or_else(|| OwnedChunkHash::Long(chunk_hash.into_boxed_slice())),
            kv_rank: kv_rank.into(),
            context,
        })
    }

    pub(super) fn from_data(data: ObjectKeyData) -> Self {
        Self {
            data,
            cached_hash: OnceLock::new(),
        }
    }
}

// Python's identity fields can contain lone surrogates.
fn encode_string(value: &Bound<'_, PyString>) -> PyResult<Vec<u8>> {
    if let Ok(utf8) = value.to_str() {
        return Ok(utf8.as_bytes().to_vec());
    }
    value
        .py()
        .get_type::<PyString>()
        .call_method1("encode", (value, "utf-8", "surrogatepass"))?
        .extract()
}

fn decode_string<'py>(py: Python<'py>, value: &[u8]) -> PyResult<Bound<'py, PyString>> {
    if let Ok(utf8) = std::str::from_utf8(value) {
        return Ok(PyString::new(py, utf8));
    }
    PyBytes::new(py, value)
        .call_method1("decode", ("utf-8", "surrogatepass"))?
        .extract()
}

impl ObjectKeyContext {
    pub(super) fn new(
        model_name: &Bound<'_, PyString>,
        object_group_id: BigInt,
        cache_salt: Option<&Bound<'_, PyString>>,
        tags: Option<&Bound<'_, PyMapping>>,
    ) -> PyResult<Self> {
        let model_name = encode_string(model_name)?;
        if model_name.contains(&b'@') {
            return Err(PyValueError::new_err("model_name must not contain '@'"));
        }
        if object_group_id.sign() == Sign::Minus {
            return Err(PyValueError::new_err("object_group_id must be >= 0"));
        }
        let cache_salt = cache_salt
            .map(encode_string)
            .transpose()?
            .unwrap_or_default();
        if cache_salt
            .iter()
            .any(|c| matches!(c, b'@' | b'/' | b'\\' | b'\0'))
        {
            return Err(PyValueError::new_err(
                "cache_salt must not contain '@', '/', '\\' or NUL",
            ));
        }
        // UTF-8 with surrogatepass has one leading byte per Python character,
        // including for lone surrogates.
        if cache_salt
            .iter()
            .filter(|&&byte| byte & 0xc0 != 0x80)
            .count()
            > 128
        {
            return Err(PyValueError::new_err("cache_salt exceeds max length 128"));
        }

        let mut encoded_tags = BTreeMap::new();
        if let Some(tags) = tags {
            for item in tags.items()? {
                let (name, value) = item.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
                let (Ok(name), Ok(value)) = (name.cast::<PyString>(), value.cast::<PyString>())
                else {
                    return Err(PyValueError::new_err(
                        "tags require non-empty string names and string values",
                    ));
                };
                let name = encode_string(name)?;
                if name.is_empty() {
                    return Err(PyValueError::new_err(
                        "tags require non-empty string names and string values",
                    ));
                }
                if encoded_tags.insert(name, encode_string(value)?).is_some() {
                    return Err(PyValueError::new_err("duplicate encoded tag name"));
                }
            }
        }
        Ok(Self {
            model_name,
            object_group_id,
            cache_salt,
            tags: encoded_tags,
        })
    }
}

#[pymethods]
impl ObjectKeyIdentity {
    /// Build the comparison key and enforce the Python identity's field contract.
    #[new]
    #[pyo3(signature = (chunk_hash, kv_rank, model_name, object_group_id=BigInt::ZERO, cache_salt=None, tags=None))]
    fn new(
        chunk_hash: Vec<u8>,
        kv_rank: BigInt,
        model_name: &Bound<'_, PyString>,
        object_group_id: BigInt,
        cache_salt: Option<&Bound<'_, PyString>>,
        tags: Option<&Bound<'_, PyMapping>>,
    ) -> PyResult<Self> {
        let context = ObjectKeyContext::new(model_name, object_group_id, cache_salt, tags)?;
        Ok(Self::from_parts(chunk_hash, kv_rank, Arc::new(context)))
    }

    fn __hash__(&self) -> u64 {
        *self.cached_hash.get_or_init(|| {
            let mut hasher = DefaultHasher::new();
            self.data.as_key().hash(&mut hasher);
            hasher.finish()
        })
    }

    /// Reconstruct a directly pickled native identity from its constructor fields.
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        let args = (
            self.chunk_hash(py),
            self.kv_rank(py)?,
            self.model_name(py)?,
            &self.data.context.object_group_id,
            self.cache_salt(py)?,
            self.tags_dict(py)?,
        );
        Ok((py.get_type::<Self>(), args.into_pyobject(py)?))
    }

    #[getter]
    fn chunk_hash<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.data.chunk_hash.as_slice())
    }

    #[getter]
    fn kv_rank<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.data.kv_rank.as_python(py)
    }

    #[getter]
    fn object_group_id(&self) -> &BigInt {
        &self.data.context.object_group_id
    }

    #[getter]
    fn model_name<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
        decode_string(py, &self.data.context.model_name)
    }

    #[getter]
    fn cache_salt<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
        decode_string(py, &self.data.context.cache_salt)
    }

    #[getter]
    fn tags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("lmcache.v1.common.frozen_dict")?
            .getattr("FrozenDict")?
            .call1((self.tags_dict(py)?,))
    }
}

impl ObjectKeyIdentity {
    fn tags_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let tags = PyDict::new(py);
        for (name, value) in &self.data.context.tags {
            tags.set_item(decode_string(py, name)?, decode_string(py, value)?)?;
        }
        Ok(tags)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_borrows_keys_and_hashes_them_like_owned_identities() {
        use crate::object_key_batch::ObjectKeyBatch;
        use std::hash::{BuildHasher, RandomState};

        let context = || {
            Arc::new(ObjectKeyContext {
                model_name: b"model".to_vec(),
                object_group_id: 2.into(),
                cache_salt: b"tenant".to_vec(),
                tags: BTreeMap::new(),
            })
        };
        let first_context = context();
        let batch = ObjectKeyBatch::from_parts(
            [b"first".as_slice(), b"last".as_slice()].into_iter(),
            vec![3.into(), 5.into()],
            Arc::clone(&first_context),
        )
        .unwrap();

        assert_eq!(batch.len(), 4);
        let first = batch.get_key(0).unwrap();
        let same_chunk = batch.get_key(1).unwrap();
        let last = batch.get_key(3).unwrap();
        assert!(std::ptr::eq(first.chunk_hash, same_chunk.chunk_hash));
        assert!(std::ptr::eq(
            first.kv_rank,
            batch.get_key(2).unwrap().kv_rank
        ));
        assert!(Arc::ptr_eq(first.context, &first_context));
        assert_eq!(first.chunk_hash, b"first");
        assert_eq!(last.chunk_hash, b"last");
        assert_eq!(last.kv_rank, &KvRank::Inline(5));
        assert!(batch.get_key(4).is_none());

        let owned = first.into_owned();
        assert!(owned.as_key() == first);
        let build_hasher = RandomState::new();
        assert_eq!(build_hasher.hash_one(&owned), build_hasher.hash_one(first));

        let other_batch = ObjectKeyBatch::from_parts(
            [b"first".as_slice()].into_iter(),
            vec![3.into()],
            context(),
        )
        .unwrap();
        let other_key = other_batch.get_key(0).unwrap();
        assert!(!Arc::ptr_eq(first.context, other_key.context));
        assert!(first == other_key);
        assert_eq!(
            build_hasher.hash_one(first),
            build_hasher.hash_one(other_key)
        );
    }

    #[test]
    fn group_salt_and_tags_distinguish_identities() {
        let key = |object_group_id: i32, salt: &[u8], tags| {
            ObjectKeyIdentity::from_parts(
                vec![1],
                0.into(),
                Arc::new(ObjectKeyContext {
                    model_name: b"model".to_vec(),
                    object_group_id: object_group_id.into(),
                    cache_salt: salt.to_vec(),
                    tags,
                }),
            )
        };
        let original = key(0, b"", BTreeMap::new());
        assert!(original != key(1, b"", BTreeMap::new()));
        assert!(original != key(0, b"tenant", BTreeMap::new()));
        assert!(
            original
                != key(
                    0,
                    b"",
                    BTreeMap::from([(b"tenant".to_vec(), b"a".to_vec())])
                )
        );
    }
}
