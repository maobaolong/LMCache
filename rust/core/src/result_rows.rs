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

pub(super) type WriterRows<'py> = (Bound<'py, PyDict>, Bound<'py, PyDict>);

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

    /// Try the snapshot for one position. Borrow only during the GIL
    /// protected comparison and dictionary insertion. This helper never
    /// calls an arbitrary hash implementation with a borrowed list item.
    #[inline(always)]
    pub(super) fn try_planned(
        &self,
        keys: &Bound<'py, PyList>,
        pos: usize,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<bool> {
        #[cfg(not(Py_GIL_DISABLED))]
        if let Some((insert, plan)) = self.plan {
            if let Some((saved, hash)) = plan.get(pos) {
                // SAFETY: the interpreter-specific API is only populated
                // on CPython 3.12 with the GIL. PyList_GetItem checks the
                // bounds. The private list owns the key and CPython's
                // known-hash insert takes its own reference before equality.
                unsafe {
                    let key = pyo3::ffi::PyList_GetItem(keys.as_ptr(), pos as isize);
                    if key.is_null() {
                        return Err(PyErr::fetch(keys.py()));
                    }
                    if pyo3::ffi::PyWeakref_GetObject(saved.as_ptr()) == key
                        && key != pyo3::ffi::Py_None()
                    {
                        if insert(self.dict.as_ptr(), key, value.as_ptr(), *hash) != 0 {
                            return Err(PyErr::fetch(keys.py()));
                        }
                        return Ok(true);
                    }
                }
            }
        }
        #[cfg(Py_GIL_DISABLED)]
        let _ = (keys, pos, value);
        Ok(false)
    }

    pub(super) fn matched(
        keys: &Bound<'py, PyList>,
        requests: &'a Vec<Request>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let rows = Self::new(keys.py(), Some(requests), requests.len())?;
        for pos in 0..requests.len() {
            if !rows.try_planned(keys, pos, value)? {
                return Ok(None);
            }
        }
        Ok(Some(rows.dict))
    }

    /// Build both private staging and public rows from deduplicated keys.
    /// Only reuse a hash within the same iteration and for exact ObjectKeys.
    pub(super) fn writers(
        keys: &Bound<'py, PyList>,
        objects: &Bound<'py, PyList>,
        success: &Bound<'py, PyAny>,
        ty: &Bound<'py, pyo3::types::PyType>,
    ) -> PyResult<Option<WriterRows<'py>>> {
        let py = keys.py();
        let Some(api) = insert_api(py) else {
            return Ok(None);
        };
        if keys.len() != objects.len() {
            return Ok(None);
        }
        let results = Self::new(py, None, keys.len())?;
        let staged = Self::new(py, None, keys.len())?;
        for pos in 0..keys.len() {
            let key = keys.get_item(pos)?;
            if key.get_type_ptr() != ty.as_type_ptr() {
                return Ok(None);
            }
            let lease = objects.get_item(pos)?;
            let hash = key.hash()?;
            staged.insert(api.insert, &key, &lease, hash)?;
            let row = pair(success, lease)?;
            results.insert(api.insert, &key, &row, hash)?;
        }
        Ok(Some((results.dict, staged.dict)))
    }
    /// A one-shot read has no request plan. On release reuse the hash
    /// already memoized by ObjectKey.__hash__ rather than allocating weak
    /// references for the entire batch. Never inspect a subclass's cache.
    pub(super) fn success(
        keys: &Bound<'py, PyList>,
        value: &Bound<'py, PyAny>,
        key_type: &Bound<'py, pyo3::types::PyType>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        ReadOrder::new(0).success(keys, key_type, value)
    }

    #[inline(always)]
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
}

/// A one-shot batch is already validated by the manager against its
/// immutable identity list. Store only the hashes of a contiguous prefix
/// of exact successful keys, up to the manager's 2048-position limit.
/// These are valid only after matching the same ObjectKeyBatch.
#[pyclass(module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ReadOrder {
    hashes: Vec<isize>,
}

#[pymethods]
impl ReadOrder {
    #[new]
    fn new(len: usize) -> Self {
        Self {
            hashes: Vec::with_capacity(len.min(2048)),
        }
    }

    fn success<'py>(
        &self,
        keys: &Bound<'py, PyList>,
        ty: &Bound<'py, pyo3::types::PyType>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let py = keys.py();
        let Some(api) = insert_api(py) else {
            return Ok(None);
        };
        let rows = Rows::new(py, None, keys.len())?;
        let attr = pyo3::intern!(py, "_hash_value");
        for pos in 0..keys.len() {
            let key = keys.get_item(pos)?;
            if key.get_type_ptr() == ty.as_type_ptr() {
                if let Some(&hash) = self.hashes.get(pos) {
                    rows.insert(api.insert, &key, value, hash)?;
                    continue;
                }
                // An ObjectKey decoded or constructed outside this manager may
                // have no cached hash yet. Let Python call its public __hash__.
                let cached = match key.getattr(attr) {
                    Ok(value) => value,
                    Err(err) if err.is_instance_of::<pyo3::exceptions::PyAttributeError>(py) => {
                        rows.dict.set_item(key, value)?;
                        continue;
                    }
                    Err(err) => return Err(err),
                };
                if !cached.is_none() {
                    // SAFETY: a live Python object and the hash-width API.
                    let hash = unsafe { pyo3::ffi::PyLong_AsSsize_t(cached.as_ptr()) };
                    if hash != -1 {
                        rows.insert(api.insert, &key, value, hash)?;
                        continue;
                    }
                    if PyErr::occurred(py) {
                        return Err(PyErr::fetch(py));
                    }
                }
            }
            rows.dict.set_item(key, value)?;
        }
        Ok(Some(rows.dict))
    }
}

impl ReadOrder {
    pub(super) fn insert<'py>(
        &self,
        pos: usize,
        rows: &Rows<'py, '_>,
        key: &Bound<'py, PyAny>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<bool> {
        // Materializing many GC-tracked pairs in a single extension call
        // can defer pending interpreter work until the entire batch is live.
        // Use the regular Python hash path once per small group. Release
        // only builds status rows and can reuse every recorded hash.
        const GROUP: usize = 16;
        if pos % GROUP == 0 {
            return Ok(false);
        }
        if let Some(&hash) = self.hashes.get(pos) {
            if let Some(api) = insert_api(key.py()) {
                rows.insert(api.insert, key, value, hash)?;
                return Ok(true);
            }
        }
        Ok(false)
    }
    pub(super) fn capture<'py>(
        &mut self,
        pos: usize,
        rows: &Rows<'py, '_>,
        key: &Bound<'py, PyAny>,
        value: &Bound<'py, PyAny>,
        ty: &Bound<'py, pyo3::types::PyType>,
    ) -> PyResult<()> {
        if pos == self.hashes.len()
            && self.hashes.len() < 2048
            && key.get_type_ptr() == ty.as_type_ptr()
        {
            if let Some(api) = insert_api(key.py()) {
                let hash = key.hash()?;
                self.hashes.push(hash);
                return rows.insert(api.insert, key, value, hash);
            }
        }
        rows.dict.set_item(key, value)
    }
}

/// Build a fresh result tuple in one stable ABI call.
#[inline(always)]
pub(super) fn pair<'py>(
    status: &Bound<'py, PyAny>,
    lease: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    // SAFETY: both arguments stay live during the call. PyTuple_Pack
    // takes its own references and returns a new tuple or a Python error.
    unsafe {
        Bound::from_owned_ptr_or_err(
            status.py(),
            pyo3::ffi::PyTuple_Pack(2, status.as_ptr(), lease.as_ptr()),
        )
    }
}
