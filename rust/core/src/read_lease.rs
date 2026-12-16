// SPDX-License-Identifier: Apache-2.0

use crate::dram_l1::DramLease;
use pyo3::class::{PyTraverseError, PyVisit};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyList, PyString};
use std::sync::OnceLock;

/// Each read or write owns an independent allocation lease. Only a consumer of tensor
/// or mutable MemoryObj state needs a Python compatibility view.
// Cache only the empty allocation after PyO3 has dropped the entire lease,
// including the pool, view, native grant and weak references.
#[cfg_attr(
    not(Py_GIL_DISABLED),
    pyclass(weakref, freelist = 4096, module = "lmcache.v1.distributed._rust_core")
)]
#[cfg_attr(
    Py_GIL_DISABLED,
    pyclass(weakref, module = "lmcache.v1.distributed._rust_core")
)]
pub(super) struct ReadLease {
    pub(super) handle: DramLease,
    pool: Py<PyAny>,
    base: usize,
    view: OnceLock<Py<PyAny>>,
}

impl ReadLease {
    pub(super) fn from_handle(
        py: Python<'_>,
        handle: DramLease,
        pool: Py<PyAny>,
        base: usize,
    ) -> PyResult<Py<Self>> {
        let lease = Py::new(
            py,
            Self {
                handle,
                pool,
                base,
                view: OnceLock::new(),
            },
        )?;
        // PyO3 0.29 removes the instance from cyclic GC on destruction.
        // A fresh allocation is tracked, but a freelist hit uses PyObject_Init.
        // SAFETY: this is a fully initialized, GC-capable object owned solely
        // by this function. The GIL prevents a race before publication.
        #[cfg(not(Py_GIL_DISABLED))]
        unsafe {
            if pyo3::ffi::PyObject_GC_IsTracked(lease.as_ptr()) == 0 {
                pyo3::ffi::PyObject_GC_Track(lease.as_ptr().cast());
            }
        }
        Ok(lease)
    }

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
    fn new(py: Python<'_>, handle: &DramLease, pool: Py<PyAny>, base: usize) -> PyResult<Py<Self>> {
        Self::from_handle(py, handle.clone(), pool, base)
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

    /// Validate a homogeneous group before crossing into Python. Keep all
    /// leases alive even if another thread changes the caller's list.
    #[staticmethod]
    fn _inline_batch(py: Python<'_>, objects: &Bound<'_, PyList>) -> PyResult<Option<Py<PyAny>>> {
        let mut leases = Vec::with_capacity(objects.len());
        for obj in objects.iter() {
            let Ok(lease) = obj.cast_into::<Self>() else {
                return Ok(None);
            };
            leases.push(lease);
        }
        let Some(first) = leases.first() else {
            return Ok(None);
        };
        let first = first.borrow();
        let size = first.handle.used_size();
        let mut offsets = Vec::with_capacity(leases.len());
        for obj in &leases {
            let lease = obj.borrow();
            if lease.view.get().is_some()
                || !lease.handle.is_external_reader()
                || !first.pool.is(&lease.pool)
                || !first.handle.shares_layout(&lease.handle)
                || lease.handle.used_size() != size
                || size > lease.handle.extent()
            {
                return Ok(None);
            }
            offsets.push(lease.handle.offset());
        }
        let frames = first.pool.call_method1(
            py,
            pyo3::intern!(py, "_inline_batch"),
            (first.handle.clone(), offsets),
        )?;
        Ok(leases
            .iter()
            .all(|lease| lease.borrow().view.get().is_none())
            .then_some(frames))
    }

    /// Only fresh, externally backed reads can bypass the mutable tensor view.
    fn _inline_buffer(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if self.view.get().is_some() || !self.handle.is_external_reader() {
            return Ok(None);
        }
        let buffer = self.pool.call_method1(
            py,
            pyo3::intern!(py, "_inline_buffer"),
            (self.handle.clone(),),
        )?;
        Ok(self.view.get().is_none().then_some(buffer))
    }

    #[getter]
    fn tensor(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        // Only a pristine external read can construct a fresh view from
        // the immutable layout. A writer or an exposed compatibility
        // object must use its own mutable metadata and live byte count.
        if self.view.get().is_none() && self.handle.is_external_reader() {
            let tensor = self.pool.call_method1(
                py,
                pyo3::intern!(py, "_read_tensor"),
                (self.handle.clone(),),
            )?;
            if !tensor.is_none(py) && self.view.get().is_none() {
                return Ok(tensor);
            }
        }
        self.view(py)?
            .getattr(pyo3::intern!(py, "tensor"))
            .map(Bound::unbind)
    }

    fn __getattr__(&self, py: Python<'_>, name: &Bound<'_, PyString>) -> PyResult<Py<PyAny>> {
        // A pin or a temporary flag always goes through the private view.
        // Observers and release checks can read the defaults without
        // creating that view. Once exposed, always read its live state.
        if self.view.get().is_none()
            && (name.is(pyo3::intern!(py, "is_temporary"))
                || name.is(pyo3::intern!(py, "is_pinned")))
        {
            return Ok(false.into_pyobject(py)?.to_owned().into_any().unbind());
        }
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

/// Snapshot the public caller's two mutable lists at reservation time. Keep
/// the same immutable shape/dtype elements, but defer allocating a Python
/// descriptor and its lists until a lease actually needs tensor metadata.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct LeaseLayout {
    constructor: Py<PyAny>,
    shapes: Vec<Py<PyAny>>,
    dtypes: Vec<Py<PyAny>>,
    descriptor: PyOnceLock<Py<PyAny>>,
}

#[pymethods]
impl LeaseLayout {
    #[new]
    fn new(
        constructor: Py<PyAny>,
        shapes: Vec<Py<PyAny>>,
        dtypes: Vec<Py<PyAny>>,
    ) -> PyResult<Self> {
        if shapes.len() != dtypes.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "MemoryLayoutDesc: shapes and dtypes must have the same length",
            ));
        }
        Ok(Self {
            constructor,
            shapes,
            dtypes,
            descriptor: PyOnceLock::new(),
        })
    }
}

impl LeaseLayout {
    pub(super) fn materialize(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.descriptor
            .get_or_try_init(py, || {
                self.constructor.call1(py, (&self.shapes, &self.dtypes))
            })
            .map(|layout| layout.clone_ref(py))
    }
}
