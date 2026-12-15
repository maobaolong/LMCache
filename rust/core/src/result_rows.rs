// SPDX-License-Identifier: Apache-2.0

//! Optional hot dictionary builder. The portable path remains available
//! even on CPython builds that do not export these interpreter symbols.
use pyo3::ffi::PyObject;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyWeakrefReference};

pub(super) type Request = (Py<PyWeakrefReference>, isize);
type Insert =
    unsafe extern "C" fn(*mut PyObject, *mut PyObject, *mut PyObject, isize) -> libc::c_int;

/// Interpreter-specific acceleration, isolated from the abi3 linkage.
/// Only use the CPython 3.12 GIL build whose headers match this signature.
#[cfg(all(
    any(target_os = "linux", target_os = "macos"),
    not(Py_GIL_DISABLED),
    not(PyPy),
    not(GraalPy)
))]
fn insert_api(py: Python<'_>) -> Option<Insert> {
    static API: std::sync::OnceLock<Option<Insert>> = std::sync::OnceLock::new();
    *API.get_or_init(|| {
        if py.version_info().minor != 12 {
            return None;
        }
        // SAFETY: the interpreter remains loaded for the life of this extension.
        // A missing private symbol always selects normal dictionary insertion.
        unsafe {
            let address = libc::dlsym(libc::RTLD_DEFAULT, c"_PyDict_SetItem_KnownHash".as_ptr());
            if address.is_null() {
                return None;
            }
            Some(std::mem::transmute::<*mut libc::c_void, Insert>(address))
        }
    })
}
#[cfg(not(all(
    any(target_os = "linux", target_os = "macos"),
    not(Py_GIL_DISABLED),
    not(PyPy),
    not(GraalPy)
)))]
fn insert_api(_: Python<'_>) -> Option<Insert> {
    None
}

pub(super) struct Rows<'py, 'a> {
    pub(super) dict: Bound<'py, PyDict>,
    plan: Option<(Insert, &'a [Request])>,
}
impl<'py, 'a> Rows<'py, 'a> {
    pub(super) fn new(py: Python<'py>, requests: Option<&'a Vec<Request>>) -> Self {
        let plan = requests.and_then(|r| insert_api(py).map(|insert| (insert, r.as_slice())));
        Self {
            dict: PyDict::new(py),
            plan,
        }
    }
    pub(super) fn add(
        &self,
        pos: usize,
        key: &Bound<'py, PyAny>,
        row: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        if let Some((insert, plan)) = self.plan {
            if let Some((saved, hash)) = plan.get(pos) {
                if saved
                    .bind(key.py())
                    .upgrade()
                    .is_some_and(|current| current.is(key))
                {
                    // SAFETY: the hash came from this exact live frozen object.
                    // All three inputs are strong references held across the call.
                    // CPython still checks equality and handles collisions normally.
                    let rc =
                        unsafe { insert(self.dict.as_ptr(), key.as_ptr(), row.as_ptr(), *hash) };
                    return if rc == 0 {
                        Ok(())
                    } else {
                        Err(PyErr::fetch(key.py()))
                    };
                }
            }
        }
        self.dict.set_item(key, row)
    }
}
