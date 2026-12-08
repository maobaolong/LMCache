// SPDX-License-Identifier: Apache-2.0

/// A key for a chunk scoped to a model and KV rank.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct ObjectKey {
    chunk_hash: Vec<u8>,
    model_name: String,
    kv_rank: i64,
}

impl ObjectKey {
    /// Creates a key with the given chunk hash, model name, and KV rank.
    pub fn new(chunk_hash: Vec<u8>, model_name: String, kv_rank: i64) -> Self {
        Self {
            chunk_hash,
            model_name,
            kv_rank,
        }
    }
}
