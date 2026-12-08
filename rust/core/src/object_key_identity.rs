// SPDX-License-Identifier: Apache-2.0

use num_bigint::BigInt;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use std::collections::BTreeMap;

#[derive(PartialEq, Eq, Hash)]
#[pyclass(frozen, eq, hash, module = "lmcache.v1.common._rust_core")]
pub(super) struct ObjectKeyIdentity {
    chunk_hash: Vec<u8>,
    kv_rank: BigInt,
    model_name: Vec<u8>,
    object_group_id: BigInt,
    cache_salt: Vec<u8>,
    tags: BTreeMap<Vec<u8>, Vec<u8>>,
}

// Python's identity fields can contain lone surrogates.
fn encode_string(value: &Bound<'_, PyString>) -> PyResult<Vec<u8>> {
    if let Ok(utf8) = value.to_str() {
        return Ok(utf8.as_bytes().to_vec());
    }
    value
        .call_method1("encode", ("utf-8", "surrogatepass"))?
        .extract()
}

#[pymethods]
impl ObjectKeyIdentity {
    /// Build the comparison key from fields validated by the Python dataclass.
    #[new]
    #[pyo3(signature = (chunk_hash, kv_rank, model_name, object_group_id=BigInt::ZERO, cache_salt=None, tags=None))]
    fn new(
        chunk_hash: Vec<u8>,
        kv_rank: BigInt,
        model_name: &Bound<'_, PyString>,
        object_group_id: BigInt,
        cache_salt: Option<&Bound<'_, PyString>>,
        tags: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut encoded_tags = BTreeMap::new();
        if let Some(tags) = tags {
            for (name, value) in tags {
                encoded_tags.insert(
                    encode_string(&name.extract()?)?,
                    encode_string(&value.extract()?)?,
                );
            }
        }
        Ok(Self {
            chunk_hash,
            kv_rank,
            model_name: encode_string(model_name)?,
            object_group_id,
            cache_salt: cache_salt
                .map(encode_string)
                .transpose()?
                .unwrap_or_default(),
            tags: encoded_tags,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_salt_and_tags_distinguish_identities() {
        let key = || ObjectKeyIdentity {
            chunk_hash: vec![1],
            kv_rank: 0.into(),
            model_name: b"model".to_vec(),
            object_group_id: 0.into(),
            cache_salt: Vec::new(),
            tags: BTreeMap::new(),
        };
        let original = key();
        let mut variant = key();
        variant.object_group_id = 1.into();
        assert!(variant != original);
        variant.object_group_id = 0.into();
        variant.cache_salt = b"tenant".to_vec();
        assert!(variant != original);
        variant.cache_salt.clear();
        variant.tags.insert(b"tenant".to_vec(), b"a".to_vec());
        assert!(variant != original);
    }
}
