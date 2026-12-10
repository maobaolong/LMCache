// SPDX-License-Identifier: Apache-2.0

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt, PyString, PyTuple, PyType};

/// Own the original immutable operands so mixed Python comparisons keep their semantics.
#[pyclass(frozen, module = "lmcache.v1.common._rust_core")]
pub(super) struct ObjectKeyIdentity {
    fields: Py<PyTuple>,
    hash: isize,
}

impl ObjectKeyIdentity {
    pub(super) fn hash_value(&self) -> isize {
        self.hash
    }

    pub(super) fn matches(&self, py: Python<'_>, other: &Self) -> PyResult<bool> {
        self.fields.bind(py).eq(other.fields.bind(py))
    }
}

#[pymethods]
impl ObjectKeyIdentity {
    #[new]
    #[pyo3(signature = (chunk_hash, kv_rank, model_name, object_group_id=None, cache_salt=None, tags=None))]
    fn new<'py>(
        py: Python<'py>,
        chunk_hash: &Bound<'py, PyBytes>,
        kv_rank: &Bound<'py, PyInt>,
        model_name: &Bound<'py, PyString>,
        object_group_id: Option<&Bound<'py, PyInt>>,
        cache_salt: Option<&Bound<'py, PyString>>,
        tags: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Self> {
        let empty_tags = PyDict::new(py);
        let tags = tags.unwrap_or(&empty_tags);
        for (name, value) in tags {
            if !name.is_instance_of::<PyString>()
                || !name.is_truthy()?
                || !value.is_instance_of::<PyString>()
            {
                return Err(PyValueError::new_err(
                    "tags require non-empty string names and string values",
                ));
            }
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("sort_keys", true)?;
        let frozen_tags = py
            .import("lmcache.v1.common.frozen_dict")?
            .getattr("freeze_dict")?
            .call((tags,), Some(&kwargs))?;
        let zero = 0.into_pyobject(py)?;
        let empty = PyString::new(py, "");
        let fields = (
            chunk_hash,
            kv_rank,
            model_name,
            object_group_id.unwrap_or(&zero),
            cache_salt.unwrap_or(&empty),
            frozen_tags,
        )
            .into_pyobject(py)?;
        Self::from_fields(fields)
    }

    /// The Python dataclass passes its validated, frozen operands here.
    #[staticmethod]
    fn from_fields(fields: Bound<'_, PyTuple>) -> PyResult<Self> {
        if fields.len() != 6 {
            return Err(PyValueError::new_err("expected six identity fields"));
        }
        Ok(Self {
            hash: fields.hash()?,
            fields: fields.unbind(),
        })
    }

    #[getter]
    fn fields<'py>(&self, py: Python<'py>) -> Bound<'py, PyTuple> {
        self.fields.bind(py).clone()
    }

    fn __hash__(&self) -> isize {
        self.hash_value()
    }

    fn __eq__(&self, py: Python<'_>, other: &Self) -> PyResult<bool> {
        self.matches(py, other)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> (Bound<'py, PyType>, Bound<'py, PyTuple>) {
        (py.get_type::<Self>(), self.fields(py))
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        visit.call(&self.fields)
    }

    #[getter]
    fn chunk_hash<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.fields.bind(py).get_item(0)
    }

    #[getter]
    fn kv_rank<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.fields.bind(py).get_item(1)
    }

    #[getter]
    fn model_name<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.fields.bind(py).get_item(2)
    }

    #[getter]
    fn object_group_id<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.fields.bind(py).get_item(3)
    }

    #[getter]
    fn cache_salt<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.fields.bind(py).get_item(4)
    }

    #[getter]
    fn tags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.fields.bind(py).get_item(5)
    }
}
