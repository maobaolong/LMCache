// SPDX-License-Identifier: Apache-2.0

use crate::dram_l1::MemoryHandle;
use pyo3::class::{PyTraverseError, PyVisit};
use pyo3::prelude::*;
use pyo3::types::PyString;
use std::sync::OnceLock;

/// Each read owns an independent allocation lease. Only a consumer of tensor
/// or mutable MemoryObj state needs a Python compatibility view.
#[pyclass(weakref, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ReadLease {
    handle: MemoryHandle,
    pool: Py<PyAny>,
    base: usize,
    view: OnceLock<Py<PyAny>>,
}

impl ReadLease {
    fn view<'py>(&self, py: Python<'py>) -> PyResult<&Bound<'py, PyAny>> {
        if let Some(view) = self.view.get() {
            return Ok(view.bind(py));
        }
        // Never call Python with the OnceLock held. Concurrent initializers
        // observe the same winner, including on free-threaded Python.
        let view = self
            .pool
            .call_method1(py, "read_view", (self.handle.clone(),))?;
        Ok(self.view.get_or_init(|| view).bind(py))
    }
}

#[pymethods]
impl ReadLease {
    #[new]
    fn new(handle: &MemoryHandle, pool: Py<PyAny>, base: usize) -> Self {
        Self {
            handle: handle.clone(),
            pool,
            base,
            view: OnceLock::new(),
        }
    }

    fn get_size(&self) -> usize {
        self.handle.used_size()
    }

    fn get_physical_size(&self) -> usize {
        self.handle.extent()
    }

    #[getter]
    fn shm_byte_length(&self) -> usize {
        self.get_size()
    }

    #[getter]
    fn shm_offset(&self) -> usize {
        self.handle.offset()
    }

    #[getter]
    fn data_ptr(&self) -> PyResult<usize> {
        self.base
            .checked_add(self.shm_offset())
            .ok_or_else(|| pyo3::exceptions::PyOverflowError::new_err("invalid pool address"))
    }

    fn __getattr__(&self, py: Python<'_>, name: &Bound<'_, PyString>) -> PyResult<Py<PyAny>> {
        self.view(py)?.getattr(name).map(Bound::unbind)
    }

    fn __setattr__(
        &self,
        py: Python<'_>,
        name: &Bound<'_, PyString>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.view(py)?.setattr(name, value)
    }

    fn __delattr__(&self, py: Python<'_>, name: &Bound<'_, PyString>) -> PyResult<()> {
        self.view(py)?.delattr(name)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.pool)?;
        if let Some(view) = self.view.get() {
            visit.call(view)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.view.take();
    }
}
