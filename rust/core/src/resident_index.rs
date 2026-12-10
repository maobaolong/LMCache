// SPDX-License-Identifier: Apache-2.0

use crate::object_key_identity::ObjectKeyIdentity;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use std::collections::HashMap;

struct Entry {
    identity: Py<ObjectKeyIdentity>,
    key: Py<PyAny>,
    value: Py<PyAny>,
    order: u64,
}

#[pyclass(module = "lmcache.v1.common._rust_core")]
pub(super) struct ResidentIndex {
    buckets: HashMap<isize, Vec<Entry>>,
    next_order: u64,
    len: usize,
}

impl ResidentIndex {
    fn position(
        py: Python<'_>,
        entries: &[Entry],
        identity: &Bound<'_, ObjectKeyIdentity>,
    ) -> PyResult<Option<usize>> {
        let needle = identity.get();
        for (position, entry) in entries.iter().enumerate() {
            let candidate = entry.identity.bind(py);
            if candidate.is(identity) || candidate.get().matches(py, needle)? {
                return Ok(Some(position));
            }
        }
        Ok(None)
    }

    fn find(&self, identity: &Bound<'_, ObjectKeyIdentity>) -> PyResult<Option<&Entry>> {
        let Some(entries) = self.buckets.get(&identity.get().hash_value()) else {
            return Ok(None);
        };
        Ok(Self::position(identity.py(), entries, identity)?.map(|pos| &entries[pos]))
    }
}

#[pymethods]
impl ResidentIndex {
    #[new]
    fn new() -> Self {
        Self {
            buckets: HashMap::new(),
            next_order: 0,
            len: 0,
        }
    }

    fn get(&self, identity: &Bound<'_, ObjectKeyIdentity>) -> PyResult<Option<Py<PyAny>>> {
        Ok(self
            .find(identity)?
            .map(|entry| entry.value.clone_ref(identity.py())))
    }

    fn lookup_many<'py>(
        &self,
        py: Python<'py>,
        identities: &Bound<'py, PyList>,
    ) -> PyResult<Option<Vec<Option<Py<PyAny>>>>> {
        let mut values = Vec::with_capacity(identities.len());
        for identity in identities {
            if identity.is_none() {
                return Ok(None);
            }
            let entry = self.find(identity.downcast::<ObjectKeyIdentity>()?)?;
            values.push(entry.map(|entry| entry.value.clone_ref(py)));
        }
        Ok(Some(values))
    }

    fn insert(
        &mut self,
        identity: Bound<'_, ObjectKeyIdentity>,
        key: Py<PyAny>,
        value: Py<PyAny>,
    ) -> PyResult<()> {
        let entries = self.buckets.entry(identity.get().hash_value()).or_default();
        if let Some(position) = Self::position(identity.py(), entries, &identity)? {
            entries[position].value = value;
        } else {
            entries.push(Entry {
                identity: identity.unbind(),
                key,
                value,
                order: self.next_order,
            });
            self.next_order += 1;
            self.len += 1;
        }
        Ok(())
    }

    fn remove(&mut self, identity: &Bound<'_, ObjectKeyIdentity>) -> PyResult<Py<PyAny>> {
        let hash = identity.get().hash_value();
        let entries = self
            .buckets
            .get_mut(&hash)
            .ok_or_else(|| PyKeyError::new_err("resident key not found"))?;
        let position = Self::position(identity.py(), entries, identity)?
            .ok_or_else(|| PyKeyError::new_err("resident key not found"))?;
        let entry = entries.swap_remove(position);
        if entries.is_empty() {
            self.buckets.remove(&hash);
        }
        self.len -= 1;
        Ok(entry.value)
    }

    fn items(&self, py: Python<'_>) -> Vec<(Py<PyAny>, Py<PyAny>)> {
        // Maintenance scans and listener snapshots keep Python dict insertion order.
        let mut entries: Vec<_> = self.buckets.values().flatten().collect();
        entries.sort_unstable_by_key(|entry| entry.order);
        entries
            .into_iter()
            .map(|entry| (entry.key.clone_ref(py), entry.value.clone_ref(py)))
            .collect()
    }

    fn __len__(&self) -> usize {
        self.len
    }

    fn clear(&mut self) {
        self.buckets.clear();
        self.len = 0;
        self.next_order = 0;
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        for entry in self.buckets.values().flatten() {
            visit.call(&entry.identity)?;
            visit.call(&entry.key)?;
            visit.call(&entry.value)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.clear();
    }
}
