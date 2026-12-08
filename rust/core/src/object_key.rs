// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

/// The identity of a cached object. All fields contribute to equality and hashing.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct ObjectKey {
    /// Hash of the chunk represented by the object.
    pub chunk_hash: Vec<u8>,
    /// Model that generated the cached data.
    pub model_name: String,
    /// KV rank that owns the cached data.
    pub kv_rank: i64,
    /// Group of cached data within the chunk.
    pub object_group_id: u64,
    /// Cache namespace salt. An empty string means no salt.
    pub cache_salt: String,
    /// Identity tags. Sorted keys make hashing independent of insertion order.
    pub tags: BTreeMap<String, String>,
}
