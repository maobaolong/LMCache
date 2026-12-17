// SPDX-License-Identifier: Apache-2.0

//! Optional hot dictionary builder. The portable path remains available
//! even on CPython builds that do not export these interpreter symbols.
use pyo3::ffi::PyObject;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyWeakrefReference};

/// Exact ObjectKey only. Its Python hash is hash(identity), cached as
/// _hash_value. The original Python method also materializes __dict__.
/// Keep the same cache in the object's inline attribute storage instead.
pub(super) fn identity_hash(key: &Bound<'_, PyAny>) -> PyResult<isize> {
    let py = key.py();
    let Some(api) = insert_api(py) else {
        return key.hash();
    };
    let attr = pyo3::intern!(py, "_hash_value");
    let mut cached = std::ptr::null_mut();
    // SAFETY: both inputs are live, and a successful lookup returns a new reference.
    let status = unsafe { (api.lookup)(key.as_ptr(), attr.as_ptr(), &mut cached) };
    if status < 0 {
        return Err(PyErr::fetch(py));
    }
    if status > 0 {
        // SAFETY: _PyObject_LookupAttr returned a new reference on success.
        let value = unsafe { Bound::<PyAny>::from_owned_ptr(py, cached) };
        if !value.is_none() {
            return value.extract();
        }
    }
    let hash = key.getattr(pyo3::intern!(py, "identity"))?.hash()?;
    let value = hash.into_pyobject(py)?;
    // SAFETY: store the integer in the same private cache as ObjectKey.__hash__.
    if unsafe { pyo3::ffi::PyObject_GenericSetAttr(key.as_ptr(), attr.as_ptr(), value.as_ptr()) }
        != 0
    {
        return Err(PyErr::fetch(py));
    }
    Ok(hash)
}

// Allow pending interpreter work between small groups of tracked tuples.
// Read a warm hash through Python at each boundary without materializing
// ObjectKey.__dict__. An uncached writer enters the ordinary hash path.
const RESULT_GROUP: usize = 128;

fn cached_hash(key: &Bound<'_, PyAny>) -> PyResult<isize> {
    static HASH: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();
    let py = key.py();
    let lookup = HASH.get_or_try_init(py, || -> PyResult<_> {
        Ok(py
            .import("lmcache.v1.distributed.l1_manager.rust_views")?
            .getattr("_cached_hash")?
            .unbind())
    })?;
    lookup.bind(py).call1((key,))?.extract()
}

fn result_hash(key: &Bound<'_, PyAny>, pos: usize) -> PyResult<isize> {
    if pos % RESULT_GROUP == 0 {
        cached_hash(key)
    } else {
        identity_hash(key)
    }
}

pub(super) type Request = (Py<PyWeakrefReference>, isize);
type Insert =
    unsafe extern "C" fn(*mut PyObject, *mut PyObject, *mut PyObject, isize) -> libc::c_int;

type Known = unsafe extern "C" fn(*mut PyObject, *mut PyObject, isize) -> libc::c_int;
type Lookup = unsafe extern "C" fn(*mut PyObject, *mut PyObject, *mut *mut PyObject) -> libc::c_int;
type Presize = unsafe extern "C" fn(isize) -> *mut PyObject;

#[derive(Clone, Copy)]
struct Api {
    insert: Insert,
    presize: Presize,
    lookup: Lookup,
    contains: Known,
    delete: Known,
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
            let lookup = libc::dlsym(libc::RTLD_DEFAULT, c"_PyObject_LookupAttr".as_ptr());
            let contains = libc::dlsym(libc::RTLD_DEFAULT, c"_PyDict_Contains_KnownHash".as_ptr());
            let delete = libc::dlsym(libc::RTLD_DEFAULT, c"_PyDict_DelItem_KnownHash".as_ptr());
            if contains.is_null()
                || delete.is_null()
                || lookup.is_null()
                || address.is_null()
                || size.is_null()
            {
                return None;
            }
            Some(Api {
                contains: std::mem::transmute::<*mut libc::c_void, Known>(contains),
                delete: std::mem::transmute::<*mut libc::c_void, Known>(delete),
                lookup: std::mem::transmute::<*mut libc::c_void, Lookup>(lookup),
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

    pub(super) fn insert_key(
        &self,
        key: &Bound<'py, PyAny>,
        value: &Bound<'py, PyAny>,
        ty: &Bound<'py, pyo3::types::PyType>,
    ) -> PyResult<()> {
        if key.get_type_ptr() == ty.as_type_ptr() {
            if let Some(api) = insert_api(key.py()) {
                return self.insert(api.insert, key, value, identity_hash(key)?);
            }
        }
        self.dict.set_item(key, value)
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
        let _ = (keys, pos, value, &self.plan);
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
            let hash = result_hash(&key, pos)?;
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

/// The caller validates the ordered immutable keys before reuse. Reads
/// capture a contiguous prefix of up to 2048 successful keys. Writes store
/// one hash per distinct key and only retain a bounded staging snapshot.
#[pyclass(module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ReadOrder {
    hashes: Vec<isize>,
}

#[pymethods]
impl ReadOrder {
    /// Deduplicate flags in insertion order, retaining the last value
    /// and the first key object. Keep one hash per distinct key.
    fn _write_flags<'py>(
        &mut self,
        keys: &Bound<'py, PyList>,
        flags: &Bound<'py, PyList>,
        ty: &Bound<'py, pyo3::types::PyType>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let py = keys.py();
        let Some(api) = insert_api(py) else {
            return Ok(None);
        };
        self.hashes.clear();
        if keys.len() != flags.len() || !keys.iter().all(|k| k.get_type_ptr() == ty.as_type_ptr()) {
            return Ok(None);
        }
        let rows = Rows::new(py, None, keys.len())?;
        for pos in 0..keys.len() {
            let key = keys.get_item(pos)?;
            let hash = identity_hash(&key)?;
            let n = rows.dict.len();
            rows.insert(api.insert, &key, &flags.get_item(pos)?, hash)?;
            if n < rows.dict.len() {
                self.hashes.push(hash);
            }
        }
        Ok(Some(rows.dict))
    }

    fn _overlaps(&self, keys: &Bound<'_, PyList>, writers: &Bound<'_, PyDict>) -> PyResult<bool> {
        let api = insert_api(keys.py()).ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("known-hash API unavailable")
        })?;
        if keys.len() != self.hashes.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "invalid write order",
            ));
        }
        for (i, &hash) in self.hashes.iter().enumerate() {
            let key = keys.get_item(i)?;
            // SAFETY: private deduplicated keys in order, strong references
            // to both inputs and the original hash for this key.
            let found = unsafe { (api.contains)(writers.as_ptr(), key.as_ptr(), hash) };
            if found < 0 {
                return Err(PyErr::fetch(keys.py()));
            }
            if found != 0 {
                return Ok(true);
            }
        }
        Ok(false)
    }
    fn _retire(&self, keys: &Bound<'_, PyList>, writers: &Bound<'_, PyDict>) -> PyResult<()> {
        let api = insert_api(keys.py()).ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("known-hash API unavailable")
        })?;
        if keys.len() != self.hashes.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "invalid write order",
            ));
        }
        for (i, &hash) in self.hashes.iter().enumerate() {
            let key = keys.get_item(i)?;
            // SAFETY: only called after a full match against the saved
            // writer batch. The key is owned across the removal.
            if unsafe { (api.delete)(writers.as_ptr(), key.as_ptr(), hash) } != 0 {
                return Err(PyErr::fetch(keys.py()));
            }
        }
        Ok(())
    }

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
        for pos in 0..keys.len() {
            let key = keys.get_item(pos)?;
            if key.get_type_ptr() == ty.as_type_ptr() {
                if let Some(&hash) = self.hashes.get(pos) {
                    rows.insert(api.insert, &key, value, hash)?;
                    continue;
                }
                rows.insert(api.insert, &key, value, identity_hash(&key)?)?;
                continue;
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
        if let (Some(&saved), Some(api)) = (self.hashes.get(pos), insert_api(key.py())) {
            let hash = if pos % RESULT_GROUP == 0 {
                cached_hash(key)?
            } else {
                saved
            };
            rows.insert(api.insert, key, value, hash)?;
            return Ok(true);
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
                let hash = identity_hash(key)?;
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
