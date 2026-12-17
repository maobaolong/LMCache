// SPDX-License-Identifier: Apache-2.0

use crate::object_key_batch::ObjectKeyBatch;
use crate::object_key_identity::ObjectKeyData;
use hashbrown::HashMap as KeyMap;
use num_bigint::BigInt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use std::collections::{hash_map::RandomState, BTreeSet, HashMap, VecDeque};
use std::sync::Mutex;

type Request = (u64, Py<PyAny>);

#[derive(Default)]
struct PrefetchState {
    next_id: u64,
    submissions: Vec<(Request, bool)>,
    normal: VecDeque<Request>,
    high: VecDeque<Request>,
}

impl PrefetchState {
    fn pending(&mut self) -> &mut VecDeque<Request> {
        if self.high.is_empty() {
            &mut self.normal
        } else {
            &mut self.high
        }
    }
}

/// Owns submission and priority order while Python retains the request payload.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
#[derive(Default)]
pub(super) struct PrefetchQueue(Mutex<PrefetchState>);

#[pymethods]
impl PrefetchQueue {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn next_id(&self, py: Python<'_>) -> u64 {
        let mut state = self.0.lock_py_attached(py).unwrap();
        let id = state.next_id;
        state.next_id += 1;
        id
    }

    fn submit(&self, py: Python<'_>, id: u64, spec: Py<PyAny>, high: bool) {
        self.0
            .lock_py_attached(py)
            .unwrap()
            .submissions
            .push(((id, spec), high));
    }

    fn drain_submissions(&self, py: Python<'_>) {
        py.detach(|| {
            let mut state = self.0.lock().unwrap();
            for (request, high) in std::mem::take(&mut state.submissions) {
                if high {
                    state.high.push_back(request);
                } else {
                    state.normal.push_back(request);
                }
            }
        });
    }

    fn peek(&self, py: Python<'_>) -> Option<Request> {
        self.0
            .lock_py_attached(py)
            .unwrap()
            .pending()
            .front()
            .map(|(id, spec)| (*id, spec.clone_ref(py)))
    }

    fn pop(&self, py: Python<'_>) -> Option<Request> {
        self.0.lock_py_attached(py).unwrap().pending().pop_front()
    }

    fn sizes(&self, py: Python<'_>) -> (usize, usize, usize) {
        let state = self.0.lock_py_attached(py).unwrap();
        (
            state.submissions.len(),
            state.normal.len(),
            state.high.len(),
        )
    }

    fn clear(&self, py: Python<'_>) {
        let queues = {
            let mut state = self.0.lock_py_attached(py).unwrap();
            (
                std::mem::take(&mut state.submissions),
                std::mem::take(&mut state.normal),
                std::mem::take(&mut state.high),
            )
        };
        // Payloads can dispose of Python objects that re-enter the queue.
        drop(queues);
    }
}

type TaskId = (usize, BigInt);

struct StoreReservation {
    deadline: u64,
    keys: ObjectKeyBatch,
}

#[derive(Default)]
struct BudgetState {
    deadlines: BTreeSet<(u64, TaskId)>,
    tasks: HashMap<TaskId, StoreReservation>,
    keys: KeyMap<ObjectKeyData, (usize, usize), RandomState>,
    bytes: usize,
}

impl BudgetState {
    fn retire(&mut self, task: &TaskId) {
        let Some(reservation) = self.tasks.remove(task) else {
            return;
        };
        self.deadlines.remove(&(reservation.deadline, task.clone()));
        for key in reservation.keys.keys() {
            let (holders, size) = self.keys.get_mut(&key).unwrap();
            *holders -= 1;
            if *holders == 0 {
                self.bytes -= *size;
                self.keys.remove(&key);
            }
        }
    }
}

/// Tracks the bytes pinned by outstanding L2 stores using native key batches.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
#[derive(Default)]
pub(super) struct StoreBudget(Mutex<BudgetState>);

#[pymethods]
impl StoreBudget {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn record(
        &self,
        py: Python<'_>,
        task: TaskId,
        deadline: u64,
        keys: &ObjectKeyBatch,
        sizes: Vec<usize>,
    ) -> PyResult<()> {
        if keys.keys().len() != sizes.len() {
            return Err(PyValueError::new_err("one size per budget key is required"));
        }
        py.detach(|| {
            let mut state = self.0.lock().unwrap();
            if state.tasks.contains_key(&task) {
                return Err(PyValueError::new_err("store task already counted"));
            }
            for (key, size) in keys.keys().zip(sizes) {
                if let Some((holders, _)) = state.keys.get_mut(&key) {
                    *holders += 1;
                } else {
                    state.keys.insert(key.into_owned(), (1, size));
                    state.bytes += size;
                }
            }
            state.deadlines.insert((deadline, task.clone()));
            state.tasks.insert(
                task,
                StoreReservation {
                    deadline,
                    keys: keys.clone(),
                },
            );
            Ok(())
        })
    }

    fn expire(&self, py: Python<'_>, now: u64) {
        py.detach(|| {
            let mut state = self.0.lock().unwrap();
            while let Some((deadline, task)) = state.deadlines.first() {
                if *deadline > now {
                    break;
                }
                let task = task.clone();
                state.retire(&task);
            }
        });
    }

    fn finish(&self, py: Python<'_>, task: TaskId) {
        py.detach(|| self.0.lock().unwrap().retire(&task));
    }

    fn bytes(&self, py: Python<'_>) -> usize {
        self.0.lock_py_attached(py).unwrap().bytes
    }

    fn clear(&self, py: Python<'_>) {
        py.detach(|| {
            let old = std::mem::take(&mut *self.0.lock().unwrap());
            drop(old);
        });
    }
}
