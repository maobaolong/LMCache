// SPDX-License-Identifier: Apache-2.0

use super::{ObjectKeyBatch, RustDramL1};
use pyo3::gc::{PyTraverseError, PyVisit};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

type ReadPlan<'py> = (
    Bound<'py, PyList>,
    Bound<'py, ObjectKeyBatch>,
    Option<PyRefMut<'py, crate::result_rows::ReadOrder>>,
    Bound<'py, PyAny>,
);

// The final two entries are Python-only staging metadata.
type WritePlan<'py> = (
    Bound<'py, PyList>,
    Bound<'py, ObjectKeyBatch>,
    usize,
    Vec<bool>,
    Py<PyAny>,
    bool,
    Option<PyRefMut<'py, super::WriterBatch>>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

type Publication<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, ObjectKeyBatch>,
    Option<PyRefMut<'py, super::WriterBatch>>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

type Rows<'py> = PyResult<Bound<'py, PyAny>>;

/// Server-facing L1ManagerInterface. Every pool owns one native index.
#[pyclass(frozen, weakref, module = "lmcache.v1.distributed._rust_core")]
pub(crate) struct RustDramL1Manager {
    core: RustDramL1,
    views: Py<PyAny>,
    lock: Py<PyAny>,
}

// Clamp arbitrary-size Python integers before converting them to usize.
// The default already satisfies the interface contract.
fn read_count(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    value
        .py()
        .import("lmcache.v1.distributed.l1_manager.base")?
        .call_method1("validate_read_locks", (value,))?
        .extract()
}

// Snapshot the caller's list before releasing the GIL. Only operations
// that consume one writer per key collapse duplicate requests.
fn snapshot<'py>(keys: &Bound<'py, PyAny>, distinct: bool) -> PyResult<Bound<'py, PyList>> {
    let py = keys.py();
    let items = if distinct {
        py.get_type::<PyDict>()
            .call_method1(intern!(py, "fromkeys"), (keys,))?
    } else {
        keys.clone()
    };
    Ok(py.get_type::<PyList>().call1((items,))?.cast_into()?)
}

impl RustDramL1Manager {
    // Include Python view bookkeeping and notifications in the same transaction.
    // Listeners may re-enter. No native index guard survives a Python callback.
    fn locked<'py, T>(
        &self,
        py: Python<'py>,
        op: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<T>,
    ) -> PyResult<T> {
        let lock = self.lock.bind(py);
        lock.call_method0(intern!(py, "acquire"))?;
        let result = op(self.views.bind(py));
        lock.call_method0(intern!(py, "release"))?;
        result
    }

    fn read_locked<'py, T>(
        &self,
        py: Python<'py>,
        op: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<T>,
    ) -> PyResult<T> {
        let turn = self.views.bind(py).call_method0(intern!(py, "_turn"))?;
        if turn.is_none() {
            return self.locked(py, op);
        }
        turn.call_method0(intern!(py, "__enter__"))?;
        let result = self.locked(py, op);
        turn.call_method1(intern!(py, "__exit__"), (py.None(), py.None(), py.None()))?;
        result
    }

    fn read<'py>(&self, keys: &Bound<'py, PyAny>, count: Option<usize>) -> Rows<'py> {
        let py = keys.py();
        self.read_locked(py, |v| {
            let plan = v.call_method1(intern!(py, "_read_plan"), (keys, count))?;
            let (keys, batch, mut order, pool): ReadPlan<'_> = plan.extract()?;
            if pool.is_none() {
                return v.call_method1(
                    "_read_results",
                    (keys, PyList::empty(py), PyList::empty(py)),
                );
            }
            let rows = self.core.read_results(
                batch.get(),
                &keys,
                v.getattr(intern!(py, "_key_type"))?.cast()?,
                v.getattr(intern!(py, "_errors"))?.cast()?,
                &pool,
                pool.getattr(intern!(py, "ptr"))?.extract()?,
                count,
                order.as_deref_mut(),
            )?;
            drop(order);
            if count.is_some() {
                v.call_method1(intern!(py, "_read_reserved"), (&rows,))?;
            }
            Ok(rows.into_any())
        })
    }
    fn remove<'py>(
        &self,
        v: &Bound<'py, PyAny>,
        keys: &Bound<'py, PyList>,
        force: bool,
        clear: bool,
    ) -> Rows<'py> {
        let py = v.py();
        let batch = v
            .call_method1(intern!(py, "_batch"), (keys,))?
            .cast_into::<ObjectKeyBatch>()?;
        let before = self.core.residents(py, batch.get());
        let codes = self.core.delete(py, batch.get(), force, clear);
        let after = if clear {
            self.core.residents(py, batch.get())
        } else {
            vec![None; keys.len()]
        };
        v.call_method1(intern!(py, "_deleted"), (keys, before, after, codes))
    }
}

#[pymethods]
impl RustDramL1Manager {
    #[new]
    fn new(config: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = config.py();
        let memory = config.getattr("memory_config")?;
        if !config.getattr("gds_l1_config")?.is_none()
            || memory.getattr("devdax_path")?.is_truthy()?
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Rust DRAM requires a DRAM pool",
            ));
        }
        for name in ["use_lazy", "shm_name", "use_hugepages", "mlock"] {
            if memory.getattr(name)?.is_truthy()? {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Rust DRAM requires a fixed private pool",
                ));
            }
        }
        let size = memory.getattr("size_in_bytes")?.extract()?;
        let segment = py
            .import("lmcache.v1.memory_management")?
            .call_method1("pinned_pool_segment_bytes", (size,))?
            .extract()?;
        let ttl = |name: &str| -> PyResult<u64> {
            config
                .getattr(name)?
                .call_method1("__mul__", (1000,))?
                .extract()
        };
        let core = RustDramL1::new(
            size,
            memory.getattr("align_bytes")?.extract()?,
            ttl("write_ttl_seconds")?,
            ttl("read_ttl_seconds")?,
            true,
            segment,
        )?;
        let views = py
            .import("lmcache.v1.distributed.l1_manager.rust_views")?
            .getattr("DramViews")?
            .call1((config,))?;
        let lock = views.getattr("_lock")?.unbind();
        Ok(Self {
            core,
            views: views.unbind(),
            lock,
        })
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.views)?;
        visit.call(&self.lock)
    }

    #[getter]
    fn _views<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.views.bind(py).clone()
    }

    #[getter]
    fn config<'py>(&self, py: Python<'py>) -> Rows<'py> {
        self.views.bind(py).getattr("config")
    }
    #[getter]
    fn l1_manager_id<'py>(&self, py: Python<'py>) -> Rows<'py> {
        self.views.bind(py).getattr("l1_manager_id")
    }
    #[getter]
    fn backend_type<'py>(&self, py: Python<'py>) -> Rows<'py> {
        self.views.bind(py).getattr("backend_type")
    }
    fn get_memory_tags<'py>(&self, py: Python<'py>) -> Rows<'py> {
        self.views.bind(py).getattr("tags")
    }

    fn register_listener(&self, listener: &Bound<'_, PyAny>) -> PyResult<()> {
        self.locked(listener.py(), |v| {
            v.getattr("_listeners")?.cast::<PyList>()?.append(listener)
        })
    }
    fn unregister_listener(&self, listener: &Bound<'_, PyAny>) -> PyResult<()> {
        self.locked(listener.py(), |v| {
            let listeners = v.getattr("_listeners")?;
            if listeners.contains(listener)? {
                listeners.call_method1("remove", (listener,))?;
            }
            Ok(())
        })
    }

    #[pyo3(signature=(keys,read_locks=1))]
    fn reserve_read<'py>(
        &self,
        keys: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = read_count)] read_locks: usize,
    ) -> Rows<'py> {
        self.read(keys, Some(read_locks))
    }
    fn unsafe_read<'py>(&self, keys: &Bound<'py, PyAny>) -> Rows<'py> {
        self.read(keys, None)
    }
    #[pyo3(signature=(keys,read_locks=1))]
    fn finish_read<'py>(
        &self,
        keys: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = read_count)] read_locks: usize,
    ) -> Rows<'py> {
        let py = keys.py();
        let count = read_locks;

        self.read_locked(py, |v| {
            let plan = v.call_method1(intern!(py, "_release_plan"), (keys,))?;
            let (keys, batch, prepared): (
                Bound<'_, PyList>,
                Bound<'_, ObjectKeyBatch>,
                Bound<'_, PyAny>,
            ) = plan.extract()?;
            let (codes, removed) = self.core._release_public(py, batch.get(), count)?;
            v.call_method1(
                intern!(py, "_released"),
                (keys, batch, prepared, codes, removed),
            )
        })
    }

    #[pyo3(signature=(keys,is_temporary,layout_desc,tag="",*,allow_resident=false))]
    fn reserve_write<'py>(
        &self,
        keys: &Bound<'py, PyAny>,
        is_temporary: &Bound<'py, PyAny>,
        layout_desc: &Bound<'py, PyAny>,
        tag: &str,
        allow_resident: bool,
    ) -> Rows<'py> {
        let py = keys.py();
        self.locked(py, |v| {
            let plan = v.call_method1(
                intern!(py, "_write_inputs"),
                (keys, is_temporary, layout_desc, tag),
            )?;

            let (keys, batch, size, flags, layout, retry, snapshot, pool, _, _): WritePlan<'_> =
                plan.extract()?;
            if keys.is_empty() {
                return Ok(PyDict::new(py).into_any());
            }
            if retry {
                self.core.reap_expired_writers(py, batch.get(), tag);
                v.call_method1("_prune_retries", (&keys, tag))?;
            }
            let (codes, objects) = self.core.reserve_writer_leases(
                py,
                batch.get(),
                size,
                flags,
                tag,
                allow_resident,
                layout,
                &pool,
                pool.getattr(intern!(py, "ptr"))?.extract()?,
                snapshot,
            )?;
            let staged = match v.call_method1(intern!(py, "_stage"), (plan, tag, codes, &objects)) {
                Ok(result) => result,
                Err(err) => {
                    let handles = objects
                        .iter()
                        .map(|obj| {
                            obj.as_ref()
                                .map(|o| crate::read_result::handle(o.bind(py)))
                                .transpose()
                        })
                        .collect::<PyResult<Vec<_>>>()?;
                    self.core
                        .complete_write(py, batch.get(), handles, tag, false)?;
                    v.call_method1("_prune_retries", (&keys, tag))?;
                    return Err(err);
                }
            };
            v.call_method1(intern!(py, "_reserved"), (staged.get_item(1)?, tag))?;
            staged.get_item(0)
        })
    }

    #[pyo3(signature=(keys,tag=""))]
    fn finish_write<'py>(&self, keys: &Bound<'py, PyAny>, tag: &str) -> Rows<'py> {
        let py = keys.py();
        self.locked(py, |v| {
            let plan = v.call_method1(
                intern!(py, "_publication"),
                (keys, tag, self.core._staging_empty()),
            )?;
            if plan.is_instance_of::<PyDict>() {
                return Ok(plan);
            }
            let (_, batch, snapshot, leases, _, _, _): Publication<'_> = plan.extract()?;
            let (codes, conflicts) = if let Some(mut snapshot) = snapshot {
                self.core
                    ._publish_batch(py, batch.get(), &mut snapshot, tag)?
            } else {
                self.core
                    .publish_writer_leases(py, batch.get(), leases.extract()?, tag)?
            };
            v.call_method1(intern!(py, "_published"), (plan, tag, codes, conflicts))
        })
    }

    #[pyo3(signature=(keys,read_locks=1,tag=""))]
    fn finish_write_and_reserve_read<'py>(
        &self,
        keys: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = read_count)] read_locks: usize,
        tag: &str,
    ) -> Rows<'py> {
        let py = keys.py();
        let count = read_locks;
        self.locked(py, |v| {
            let keys = snapshot(keys, true)?;
            let batch = v
                .call_method1(intern!(py, "_batch"), (&keys,))?
                .cast_into::<ObjectKeyBatch>()?;
            let resident = self.core.residents(py, batch.get());
            let handles = v.call_method1("_writers", (&keys, tag))?;
            let outcomes = self.core.finish_write_and_reserve_read(
                py,
                batch.get(),
                handles.extract()?,
                count,
                tag,
            )?;
            v.call_method1("_admitted", (keys, tag, resident, outcomes))
        })
    }

    #[pyo3(signature=(keys,tag=""))]
    fn finish_write_and_delete<'py>(&self, keys: &Bound<'py, PyAny>, tag: &str) -> Rows<'py> {
        let py = keys.py();
        self.locked(py, |v| {
            let keys = snapshot(keys, true)?;
            let batch = v
                .call_method1(intern!(py, "_batch"), (&keys,))?
                .cast_into::<ObjectKeyBatch>()?;
            let resident = self.core.residents(py, batch.get());
            let handles = v.call_method1("_writers", (&keys, tag))?;
            let codes =
                self.core
                    .finish_write_and_delete(py, batch.get(), handles.extract()?, tag)?;
            v.call_method1("_aborted", (keys, tag, resident, codes))
        })
    }

    #[pyo3(signature=(keys,force=false))]
    fn delete<'py>(&self, keys: &Bound<'py, PyAny>, force: bool) -> Rows<'py> {
        self.locked(keys.py(), |v| {
            self.remove(v, &snapshot(keys, true)?, force, false)
        })
    }

    #[pyo3(signature=(force=false))]
    fn clear(&self, py: Python<'_>, force: bool) -> PyResult<()> {
        self.locked(py, |v| {
            let keys = v.call_method1("_policy_keys", (self.core.keys(py),))?;
            self.remove(v, keys.cast()?, force, true)?;
            Ok(())
        })
    }

    fn touch_keys<'py>(&self, keys: &Bound<'py, PyAny>) -> Rows<'py> {
        self.read_locked(keys.py(), |v| v.call_method1("_touched", (keys,)))
    }
    fn is_key_evictable(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        let py = key.py();
        let batch = self
            .views
            .bind(py)
            .call_method1(intern!(py, "_batch"), (PyList::new(py, [key])?,))?;
        Ok(self
            .core
            .is_evictable(batch.cast::<ObjectKeyBatch>()?.get()))
    }
    fn track_prefetch_locked(&self, keys: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = keys.py();
        self.locked(py, |v| {
            let batch = v.call_method1(intern!(py, "_batch"), (keys,))?;
            self.core
                .track_prefetch_locked(py, batch.cast::<ObjectKeyBatch>()?.get(), None);
            Ok(())
        })
    }
    fn get_prefetch_locked_bytes(&self, py: Python<'_>) -> usize {
        self.core.prefetch_locked_bytes(py)
    }
    fn get_capacity_bytes(&self) -> usize {
        self.core.capacity
    }
    fn get_staging_memory_usage(&self) -> usize {
        self.core.staging_bytes()
    }
    fn get_memory_usage(&self) -> (usize, usize) {
        self.core.memory_usage()
    }
    fn get_quarantined_memory_usage<'py>(&self, py: Python<'py>) -> Rows<'py> {
        self.locked(py, |v| v.call_method0("_quarantined"))
    }
    fn get_l1_memory_desc<'py>(&self, py: Python<'py>) -> Rows<'py> {
        self.locked(py, |v| v.call_method0("_descriptor"))
    }
    fn memcheck(&self, py: Python<'_>) -> bool {
        self.core.memcheck(py)
    }
    fn report_status<'py>(&self, py: Python<'py>) -> Rows<'py> {
        self.locked(py, |v| {
            v.call_method1(
                "_status",
                (
                    self.core.status(py),
                    self.core.memory_usage(),
                    self.core.memcheck(py),
                ),
            )
        })
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.locked(py, |v| {
            self.core.reset(py);
            v.call_method0("_drop_views")?;
            Ok(())
        })
    }
}
