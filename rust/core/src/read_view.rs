// SPDX-License-Identifier: Apache-2.0

use crate::dram_l1::MemoryHandle;
use pyo3::class::gc::{PyTraverseError, PyVisit};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use std::sync::{Arc, OnceLock};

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
    materialized: OnceLock<Py<PyAny>>,
}

impl ReadView {
    fn view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(object) = self.materialized.get() {
            return Ok(object.bind(py).clone());
        }
        // The constructor can run arbitrary Python. Never hold a lock across
        // it. If a concurrent initializer won, expose only its object.
        let value = self.factory.make_view.call1(
            py,
            (&self.factory.pool, self.handle.clone(), self.factory.owner),
        )?;
        let object = self.materialized.get_or_init(|| value);
        Ok(object.bind(py).clone())
    }
}

#[pymethods]
impl ReadView {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(value) = self.materialized.get() {
            visit.call(value)?;
        }
        Ok(())
    }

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

/// A hot request owns one private dictionary and typed anchors. Never
/// recycle a row if its tuple or view has escaped. There are exactly two
/// private owners of either object (the anchor and its parent). Both counts
/// are checked after native lookup, with the GIL held. No Python code runs
/// between the guard and copying the plain dictionary.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ReadFrame {
    rows: Py<PyDict>,
    items: Vec<(Py<PyAny>, Py<PyTuple>, Py<ReadView>)>,
}

impl ReadFrame {
    pub(super) fn handle(&self, pos: usize) -> &MemoryHandle {
        &self.items[pos].2.get().handle
    }

    pub(super) fn checkout<'py>(
        &self,
        keys: &Bound<'py, PyList>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let py = keys.py();
        if self.items.len() != keys.len() {
            return Ok(None);
        }
        for ((key, row, item), requested) in self.items.iter().zip(keys.iter()) {
            if !key.is(&requested) || row.get_refcnt(py) != 2 || item.get_refcnt(py) != 2 {
                return Ok(None);
            }
            let view = item.get();
            if view.materialized.get().is_some() {
                return Ok(None);
            }
        }
        self.rows.bind(py).copy().map(Some)
    }
}

pub(super) type Results<'py> = (Bound<'py, PyDict>, Option<Py<ReadFrame>>);

pub(super) fn assemble<'py>(
    keys: &Bound<'py, PyList>,
    outcomes: Vec<(u32, Option<MemoryHandle>)>,
    errors: &Bound<'py, PyDict>,
    make_view: Py<PyAny>,
    pool: Py<PyAny>,
    owner: usize,
    capture: bool,
) -> PyResult<Results<'py>> {
    let py = keys.py();
    let result = PyDict::new(py);
    // Retain typed anchors as the rows are built. A missing handle or a
    // duplicate dictionary key makes this frame ineligible for reuse.
    let mut items = capture.then(|| Vec::with_capacity(keys.len()));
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
                materialized: OnceLock::new(),
            };
            if let Some(items) = &mut items {
                let value = Bound::new(py, view)?;
                let row = (&success, &value).into_pyobject(py)?;
                result.set_item(&key, &row)?;
                items.push((key.unbind(), row.unbind(), value.unbind()));
            } else {
                result.set_item(key, (&success, view))?;
            }
        } else {
            items = None;
            result.set_item(key, (errors.get_item(code)?, py.None()))?;
        }
    }
    if let Some(items) =
        items.filter(|items| items.len() == result.len() && items.len() == keys.len())
    {
        let rows = result.copy()?;
        let frame = ReadFrame {
            rows: result.unbind(),
            items,
        };
        return Ok((rows, Some(Py::new(py, frame)?)));
    }
    Ok((result, None))
}
