// SPDX-License-Identifier: Apache-2.0

use crate::dram_l1::MemoryHandle;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use std::sync::Arc;

/// The pool and Python view constructor are shared, never the mutable view.
/// Each result owns just its own native block, even after its batch is dropped.
struct Factory {
    make_view: Py<PyAny>,
    pool: Py<PyAny>,
    owner: usize,
}

#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ReadView {
    handle: MemoryHandle,
    factory: Arc<Factory>,
    materialized: PyOnceLock<Py<PyAny>>,
}

impl ReadView {
    fn view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let object = self.materialized.get_or_try_init(py, || {
            self.factory.make_view.call1(
                py,
                (&self.factory.pool, self.handle.clone(), self.factory.owner),
            )
        })?;
        Ok(object.bind(py).clone())
    }
}

#[pymethods]
impl ReadView {
    fn __getattr__<'py>(
        &self,
        py: Python<'py>,
        name: &Bound<'py, PyString>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.view(py)?.getattr(name)
    }

    fn __setattr__<'py>(
        &self,
        py: Python<'py>,
        name: &Bound<'py, PyString>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        self.view(py)?.setattr(name, value)
    }

    fn __delattr__<'py>(&self, py: Python<'py>, name: &Bound<'py, PyString>) -> PyResult<()> {
        self.view(py)?.delattr(name)
    }
}

/// A private dict owns one tuple per key, each tuple owns its view. While
/// holding the CPython GIL, the only other reference allowed is the borrowed
/// item's temporary Bound. Never hand out a view still reachable by a caller
/// or one whose mutable Python state has been materialized. A failed guard
/// always falls back to independent objects from the fresh native grants.
pub(super) fn reusable(
    cached: &Bound<'_, PyDict>,
    keys: &Bound<'_, PyList>,
    outcomes: &[(u32, Option<MemoryHandle>)],
) -> bool {
    if cached.len() != outcomes.len() {
        return false;
    }
    cached
        .iter()
        .zip(keys.iter())
        .zip(outcomes)
        .all(|(((key, row), requested), (_, handle))| {
            if !key.is(&requested) || row.get_refcnt() != 2 {
                return false;
            }
            let Some(handle) = handle else {
                return false;
            };
            let Ok(tuple) = row.cast::<PyTuple>() else {
                return false;
            };
            let Ok(value) = tuple.get_item(1) else {
                return false;
            };
            if value.get_refcnt() != 2 {
                return false;
            }
            let Ok(view) = value.cast::<ReadView>() else {
                return false;
            };
            let state = view.get();
            state.materialized.get(cached.py()).is_none() && state.handle.same_storage(handle)
        })
}

pub(super) fn assemble<'py>(
    keys: &Bound<'py, PyList>,
    outcomes: Vec<(u32, Option<MemoryHandle>)>,
    errors: &Bound<'py, PyDict>,
    make_view: Py<PyAny>,
    pool: Py<PyAny>,
    owner: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let py = keys.py();
    let result = PyDict::new(py);
    let factory = Arc::new(Factory {
        make_view,
        pool,
        owner,
    });
    let success = errors
        .get_item(1)?
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing success status"))?;
    for (key, (code, handle)) in keys.iter().zip(outcomes) {
        if let Some(handle) = handle {
            let view = ReadView {
                handle,
                factory: factory.clone(),
                materialized: PyOnceLock::new(),
            };
            result.set_item(key, (&success, view))?;
        } else {
            result.set_item(key, (errors.get_item(code)?, py.None()))?;
        }
    }
    Ok(result)
}
