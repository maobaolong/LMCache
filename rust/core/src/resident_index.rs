// SPDX-License-Identifier: Apache-2.0

//! The prototype's prehashed shard tables and ordered batch lookups, adapted
//! to the DRAM manager's resident objects. The manager serializes operations
//! together with its allocator, lock state and listeners.

use hashbrown::HashTable;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3::{PyTraverseError, PyVisit};
use std::array;

const SHARDS: usize = 64;

struct Entry {
    hash: u64,
    order: u64,
    key: Py<PyAny>,
    state: Py<PyAny>,
}

fn shard(hash: u64) -> usize {
    ((hash >> 32) as usize) & (SHARDS - 1)
}

/// Use the same hash and equality as the existing Python dictionary.
/// Hash collisions can only select a candidate, never match a key.
fn lookup<'a>(
    table: &'a HashTable<Entry>,
    hash: u64,
    key: &Bound<'_, PyAny>,
) -> PyResult<Option<&'a Entry>> {
    for entry in table.iter_hash(hash) {
        if entry.hash == hash {
            let stored = entry.key.bind(key.py());
            if stored.is(key) || stored.eq(key)? {
                return Ok(Some(entry));
            }
        }
    }
    Ok(None)
}

#[pyclass(module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ResidentIndex {
    tables: [HashTable<Entry>; SHARDS],
    next_order: u64,
}

#[pymethods]
impl ResidentIndex {
    #[new]
    fn new() -> Self {
        Self {
            tables: array::from_fn(|_| HashTable::new()),
            next_order: 0,
        }
    }

    fn get(&self, key: &Bound<'_, PyAny>) -> PyResult<Option<Py<PyAny>>> {
        let hash = key.hash()? as u64;
        Ok(lookup(&self.tables[shard(hash)], hash, key)?
            .map(|entry| entry.state.clone_ref(key.py())))
    }

    /// Group a row by shard and scatter its results back into input order.
    fn get_many(&self, keys: &Bound<'_, PyList>) -> PyResult<Vec<Option<Py<PyAny>>>> {
        let mut buckets: [_; SHARDS] = array::from_fn(|_| Vec::new());
        for (position, key) in keys.iter().enumerate() {
            let hash = key.hash()? as u64;
            buckets[shard(hash)].push((position, hash, key));
        }
        let mut results: Vec<_> = (0..keys.len()).map(|_| None).collect();
        for (table, bucket) in self.tables.iter().zip(buckets) {
            for (position, hash, key) in bucket {
                results[position] =
                    lookup(table, hash, &key)?.map(|entry| entry.state.clone_ref(keys.py()));
            }
        }
        Ok(results)
    }

    fn put(&mut self, key: &Bound<'_, PyAny>, state: Py<PyAny>) -> PyResult<()> {
        let hash = key.hash()? as u64;
        let table = &mut self.tables[shard(hash)];
        if let Some(order) = lookup(table, hash, key)?.map(|entry| entry.order) {
            table
                .find_mut(hash, |entry| entry.order == order)
                .expect("resident found under the same exclusive borrow")
                .state = state;
        } else {
            table.insert_unique(
                hash,
                Entry {
                    hash,
                    order: self.next_order,
                    key: key.clone().unbind(),
                    state,
                },
                |entry| entry.hash,
            );
            self.next_order += 1;
        }
        Ok(())
    }

    fn pop(&mut self, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let hash = key.hash()? as u64;
        let table = &mut self.tables[shard(hash)];
        let order = lookup(table, hash, key)?
            .map(|entry| entry.order)
            .ok_or_else(|| PyKeyError::new_err(key.clone().unbind()))?;
        let (entry, _) = table
            .find_entry(hash, |entry| entry.order == order)
            .ok()
            .expect("resident found under the same exclusive borrow")
            .remove();
        Ok(entry.state)
    }

    /// Preserve dictionary insertion order for maintenance and listeners.
    fn items(&self, py: Python<'_>) -> Vec<(Py<PyAny>, Py<PyAny>)> {
        let mut entries: Vec<_> = self.tables.iter().flat_map(HashTable::iter).collect();
        entries.sort_unstable_by_key(|entry| entry.order);
        entries
            .into_iter()
            .map(|entry| (entry.key.clone_ref(py), entry.state.clone_ref(py)))
            .collect()
    }

    fn values(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        self.tables
            .iter()
            .flat_map(HashTable::iter)
            .map(|entry| entry.state.clone_ref(py))
            .collect()
    }

    fn __len__(&self) -> usize {
        self.tables.iter().map(HashTable::len).sum()
    }

    fn clear(&mut self) {
        for table in &mut self.tables {
            table.clear();
        }
        self.next_order = 0;
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for entry in self.tables.iter().flat_map(HashTable::iter) {
            visit.call(&entry.key)?;
            visit.call(&entry.state)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.clear();
    }
}
