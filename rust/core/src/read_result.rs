// SPDX-License-Identifier: Apache-2.0

//! Deferred public read and write results on GIL CPython 3.12. Only a consumer of
//! an attribute needs the full ReadLease. Never retain a live allocation,
//! view, weak reference or key across requests.
use crate::dram_l1::MemoryHandle;
use crate::read_lease::ReadLease;
use pyo3::ffi::{self, PyObject, PyTypeObject};
use pyo3::prelude::*;
use pyo3::types::PyType;
use std::ffi::{c_int, c_void};
use std::ptr::{self, null_mut};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;

// SAFETY: only this module creates a Row. Its heap type cannot be instantiated
// or subclassed from Python. The GC header is managed by CPython. A live Row
// owns a pool reference, one initialized handle and optionally a view. The
// interpreter manages the weak list. No Rust borrow crosses a Python callback.
#[repr(C)]
struct Row {
    header: PyObject,
    weak: *mut PyObject,
    pool: *mut PyObject,
    view: *mut PyObject,
    handle: std::mem::ManuallyDrop<MemoryHandle>,
    base: usize,
}

static TYPE: OnceLock<Py<PyType>> = OnceLock::new();
// cp312 with the GIL serializes all operations. Pop/push never calls
// Python. Do not carry any references in these untracked allocations.
const LIMIT: usize = 4096;
static COUNT: AtomicUsize = AtomicUsize::new(0);
static EMPTY: [AtomicPtr<Row>; LIMIT] = [const { AtomicPtr::new(null_mut()) }; LIMIT];

unsafe extern "C" fn traverse(
    obj: *mut PyObject,
    visit: ffi::visitproc,
    arg: *mut c_void,
) -> c_int {
    let row = obj.cast::<Row>();
    for item in [ffi::Py_TYPE(obj).cast(), (*row).pool, (*row).view] {
        if !item.is_null() {
            let rc = visit(item, arg);
            if rc != 0 {
                return rc;
            }
        }
    }
    0
}

unsafe extern "C" fn clear(obj: *mut PyObject) -> c_int {
    let row = obj.cast::<Row>();
    let view = ptr::replace(&raw mut (*row).view, null_mut());
    ffi::Py_XDECREF(view);
    0
}

unsafe extern "C" fn destroy(obj: *mut PyObject) {
    let ty = ffi::Py_TYPE(obj);
    let row = obj.cast::<Row>();
    ffi::PyObject_GC_UnTrack(obj.cast());
    if !(*row).weak.is_null() {
        ffi::PyObject_ClearWeakRefs(obj);
    }
    clear(obj);
    ffi::Py_DECREF((*row).pool);
    std::mem::ManuallyDrop::drop(&mut (*row).handle);
    let count = COUNT.load(Relaxed);
    if count < LIMIT {
        EMPTY[count].store(row, Relaxed);
        COUNT.store(count + 1, Relaxed);
    } else {
        ffi::PyObject_GC_Del(obj.cast());
    }
    ffi::Py_DECREF(ty.cast());
}

// Do not hold references into the row across Python allocations or callbacks.
unsafe fn materialize(obj: *mut PyObject) -> *mut PyObject {
    let row = obj.cast::<Row>();
    if (*row).view.is_null() {
        Python::attach(|py| {
            let pool = Bound::from_borrowed_ptr(py, (*row).pool).unbind();
            match ReadLease::from_handle(py, (*(*row).handle).clone(), pool, (*row).base) {
                Ok(view) if (*row).view.is_null() => (*row).view = view.into_ptr(),
                Ok(_) => {}
                Err(e) => e.restore(py),
            }
        });
    }
    (*row).view
}

unsafe extern "C" fn get(obj: *mut PyObject, name: *mut PyObject) -> *mut PyObject {
    let view = materialize(obj);
    if view.is_null() {
        return null_mut();
    }
    ffi::PyObject_GetAttr(view, name)
}

unsafe extern "C" fn set(obj: *mut PyObject, name: *mut PyObject, value: *mut PyObject) -> c_int {
    let view = materialize(obj);
    if view.is_null() {
        return -1;
    }
    ffi::PyObject_SetAttr(view, name, value)
}

pub(super) fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    if module.py().version_info().minor != 12 || cfg!(any(Py_GIL_DISABLED, PyPy, GraalPy)) {
        return module.add("_ReadResult", module.getattr("ReadLease")?);
    }
    let mut members = [
        ffi::PyMemberDef {
            name: c"__weaklistoffset__".as_ptr(),
            type_code: ffi::Py_T_PYSSIZET,
            offset: std::mem::offset_of!(Row, weak) as isize,
            flags: ffi::Py_READONLY,
            doc: ptr::null(),
        },
        ffi::PyMemberDef::default(),
    ];
    let mut slots = [
        ffi::PyType_Slot {
            slot: ffi::Py_tp_members,
            pfunc: members.as_mut_ptr().cast(),
        },
        ffi::PyType_Slot {
            slot: ffi::Py_tp_dealloc,
            pfunc: destroy as *mut c_void,
        },
        ffi::PyType_Slot {
            slot: ffi::Py_tp_traverse,
            pfunc: traverse as *mut c_void,
        },
        ffi::PyType_Slot {
            slot: ffi::Py_tp_clear,
            pfunc: clear as *mut c_void,
        },
        ffi::PyType_Slot {
            slot: ffi::Py_tp_getattro,
            pfunc: get as *mut c_void,
        },
        ffi::PyType_Slot {
            slot: ffi::Py_tp_setattro,
            pfunc: set as *mut c_void,
        },
        ffi::PyType_Slot::default(),
    ];
    let mut spec = ffi::PyType_Spec {
        name: c"lmcache.v1.distributed._rust_core._ReadResult".as_ptr(),
        basicsize: std::mem::size_of::<Row>() as c_int,
        itemsize: 0,
        flags: (ffi::Py_TPFLAGS_HAVE_GC
            | ffi::Py_TPFLAGS_DISALLOW_INSTANTIATION
            | ffi::Py_TPFLAGS_IMMUTABLETYPE) as _,
        slots: slots.as_mut_ptr(),
    };
    // SAFETY: PyType_FromSpec consumes the terminated arrays synchronously
    // and copies their entries. Names and function pointers have static lifetime.
    let ty = unsafe {
        Bound::from_owned_ptr_or_err(module.py(), ffi::PyType_FromSpec(&mut spec))?
            .cast_into_unchecked::<PyType>()
    };
    let _ = TYPE.set(ty.unbind());
    module.add("_ReadResult", TYPE.get().unwrap().bind(module.py()))
}

#[inline(always)]
pub(super) fn lease<'py>(
    py: Python<'py>,
    handle: MemoryHandle,
    pool: &Bound<'py, PyAny>,
    base: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(ty) = TYPE.get() else {
        return Ok(
            ReadLease::from_handle(py, handle, pool.clone().unbind(), base)?
                .into_bound(py)
                .into_any(),
        );
    };
    // SAFETY: the GIL protects the freelist. GenericAlloc returns zeroed,
    // tracked memory. A reused slot is untracked until fully initialized.
    // Both initializers acquire a heap-type reference balanced in destroy.
    unsafe {
        let ty = ty.as_ptr().cast::<PyTypeObject>();
        let count = COUNT.load(Relaxed);
        let row;
        if count == 0 {
            row = ffi::PyType_GenericAlloc(ty, 0).cast::<Row>();
            if row.is_null() {
                return Err(PyErr::fetch(py));
            }
        } else {
            COUNT.store(count - 1, Relaxed);
            row = EMPTY[count - 1].load(Relaxed);
            ffi::PyObject_Init(row.cast(), ty);
        }
        (*row).weak = null_mut();
        (*row).pool = pool.clone().into_ptr();
        (*row).view = null_mut();
        ptr::write(&raw mut (*row).handle, std::mem::ManuallyDrop::new(handle));
        (*row).base = base;
        if count > 0 {
            ffi::PyObject_GC_Track(row.cast())
        }
        Ok(Bound::from_owned_ptr(py, row.cast()))
    }
}

/// Clone only for partial, reordered or interleaved commits. The caller
/// retains every lease while we validate the concrete native type.
pub(super) fn handle(obj: &Bound<'_, PyAny>) -> PyResult<MemoryHandle> {
    if TYPE.get().is_some_and(|ty| obj.get_type().is(ty)) {
        // SAFETY: exact non-subclassable type and a live strong reference.
        return Ok(unsafe { (*(*obj.as_ptr().cast::<Row>()).handle).clone() });
    }
    Ok(obj.extract::<PyRef<'_, ReadLease>>()?.handle.clone())
}
