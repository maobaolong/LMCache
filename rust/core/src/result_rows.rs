// SPDX-License-Identifier: Apache-2.0

//! Optional hot dictionary builder. The portable path remains available
//! even on CPython builds that do not export these interpreter symbols.
use pyo3::ffi::PyObject;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyWeakrefReference};

pub(super) type Request = (Py<PyWeakrefReference>, isize);
type Insert =
    unsafe extern "C" fn(*mut PyObject, *mut PyObject, *mut PyObject, isize) -> libc::c_int;

type Presize = unsafe extern "C" fn(isize) -> *mut PyObject;

#[derive(Clone, Copy)]
struct Api {
    insert: Insert,
    presize: Presize,
}

/// Interpreter-specific acceleration, isolated from the abi3 linkage.
/// Only use the CPython 3.12 GIL build whose headers match this signature.
#[cfg(all(
    any(target_os = "linux", target_os = "macos"),
    not(Py_GIL_DISABLED),
    not(PyPy),
    not(GraalPy)
))]
fn insert_api(py: Python<'_>) -> Option<Api> {
    static API: std::sync::OnceLock<Option<Api>> = std::sync::OnceLock::new();
    *API.get_or_init(|| {
        if py.version_info().minor != 12 {
            return None;
        }
        // SAFETY: the interpreter remains loaded for the life of this extension.
        // A missing private symbol always selects normal dictionary insertion.
        unsafe {
            let address = libc::dlsym(libc::RTLD_DEFAULT, c"_PyDict_SetItem_KnownHash".as_ptr());
            let size = libc::dlsym(libc::RTLD_DEFAULT, c"_PyDict_NewPresized".as_ptr());
            if address.is_null() || size.is_null() {
                return None;
            }
            Some(Api {
                insert: std::mem::transmute::<*mut libc::c_void, Insert>(address),
                presize: std::mem::transmute::<*mut libc::c_void, Presize>(size),
            })
        }
    })
}
#[cfg(not(all(
    any(target_os = "linux", target_os = "macos"),
    not(Py_GIL_DISABLED),
    not(PyPy),
    not(GraalPy)
)))]
fn insert_api(_: Python<'_>) -> Option<Api> {
    None
}

/// Test identity only while both the snapshot and the GIL are held.
/// Borrowing avoids repeatedly writing to the key objects on hot batches.
pub(super) fn matches(requests: &[Request], keys: &Bound<'_, PyList>) -> bool {
    if requests.len() != keys.len() {
        return false;
    }
    #[cfg(not(Py_GIL_DISABLED))]
    if insert_api(keys.py()).is_some() {
        return requests.iter().enumerate().all(|(pos, (saved, _))| {
            // SAFETY: no Python callbacks or mutations. Both inputs are
            // type-checked. Borrowed pointers never leave the comparison.
            unsafe {
                let key = pyo3::ffi::PyList_GetItem(keys.as_ptr(), pos as isize);
                let current = pyo3::ffi::PyWeakref_GetObject(saved.as_ptr());
                current == key && current != pyo3::ffi::Py_None()
            }
        });
    }
    requests.iter().zip(keys.iter()).all(|((saved, _), key)| {
        saved
            .bind(keys.py())
            .upgrade()
            .is_some_and(|current| current.is(&key))
    })
}

pub(super) struct Rows<'py, 'a> {
    pub(super) dict: Bound<'py, PyDict>,
    plan: Option<(Insert, &'a [Request])>,
}
impl<'py, 'a> Rows<'py, 'a> {
    pub(super) fn new(
        py: Python<'py>,
        requests: Option<&'a Vec<Request>>,
        len: usize,
    ) -> PyResult<Self> {
        if let Some(api) = insert_api(py) {
            // SAFETY: len is the size of a Python list and therefore fits
            // Py_ssize_t. The result is an owned dict or a Python exception.
            let dict = unsafe {
                Bound::from_owned_ptr_or_err(py, (api.presize)(len as isize))?
                    .cast_into_unchecked::<PyDict>()
            };
            return Ok(Self {
                dict,
                plan: requests.map(|r| (api.insert, r.as_slice())),
            });
        }
        Ok(Self {
            dict: PyDict::new(py),
            plan: None,
        })
    }

    /// A one-shot read has no request plan. On release reuse the hash
    /// already memoized by ObjectKey.__hash__ rather than allocating weak
    /// references for the entire batch. Never inspect a subclass's cache.
    pub(super) fn success(
        keys: &Bound<'py, PyList>,
        value: &Bound<'py, PyAny>,
        key_type: &Bound<'py, pyo3::types::PyType>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let py = keys.py();
        let Some(api) = insert_api(py) else {
            return Ok(None);
        };
        let rows = Self::new(py, None, keys.len())?;
        let attr = pyo3::intern!(py, "_hash_value");
        for key in keys.iter() {
            if key.get_type_ptr() == key_type.as_type_ptr() {
                let cached = key.getattr(attr)?;
                if !cached.is_none() {
                    let hash = cached.extract::<isize>()?;
                    if hash != -1 {
                        rows.insert(api.insert, &key, value, hash)?;
                        continue;
                    }
                }
            }
            rows.dict.set_item(key, value)?;
        }
        Ok(Some(rows.dict))
    }

    fn insert(
        &self,
        insert: Insert,
        key: &Bound<'py, PyAny>,
        row: &Bound<'py, PyAny>,
        hash: isize,
    ) -> PyResult<()> {
        // SAFETY: this hash came from the same live frozen key. All three
        // inputs are strong references held across the call. CPython still
        // checks equality and resolves collisions normally.
        let rc = unsafe { insert(self.dict.as_ptr(), key.as_ptr(), row.as_ptr(), hash) };
        if rc == 0 {
            Ok(())
        } else {
            Err(PyErr::fetch(key.py()))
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
                // SAFETY: insert_api is available only under the CPython
                // 3.12 GIL. No borrowed pointer escapes the identity test.
                #[cfg(not(Py_GIL_DISABLED))]
                let same = unsafe {
                    pyo3::ffi::PyWeakref_GetObject(saved.as_ptr()) == key.as_ptr() && !key.is_none()
                };
                #[cfg(Py_GIL_DISABLED)]
                let same = saved
                    .bind(key.py())
                    .upgrade()
                    .is_some_and(|current| current.is(key));
                if same {
                    return self.insert(insert, key, row, *hash);
                }
            }
        }
        self.dict.set_item(key, row)
    }
}
