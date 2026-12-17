// SPDX-License-Identifier: Apache-2.0

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::os::fd::RawFd;
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
enum Notifier {
    Control,
    Submission,
    Completion(usize),
    Load(usize),
}

type Tick = (Vec<&'static str>, BTreeSet<usize>, BTreeSet<usize>);

/// Owns notifier routes and emits ordered controller operations.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ControllerPoller {
    registrations: Mutex<BTreeMap<RawFd, Notifier>>,
    eventfd: bool,
    prefetch: bool,
}

#[pymethods]
impl ControllerPoller {
    #[new]
    fn new(eventfd: bool, prefetch: bool) -> Self {
        Self {
            registrations: Mutex::new(BTreeMap::new()),
            eventfd,
            prefetch,
        }
    }

    #[getter]
    fn implementation(&self) -> &'static str {
        "rust"
    }

    #[pyo3(signature = (fd, kind, adapter=0))]
    fn register(&self, py: Python<'_>, fd: RawFd, kind: &str, adapter: usize) -> PyResult<()> {
        let route = match kind {
            "control" => Notifier::Control,
            "submission" => Notifier::Submission,
            "completion" => Notifier::Completion(adapter),
            "load" => Notifier::Load(adapter),
            _ => return Err(PyValueError::new_err("unknown controller notifier kind")),
        };
        self.registrations
            .lock_py_attached(py)
            .unwrap()
            .insert(fd, route);
        Ok(())
    }

    fn unregister(&self, py: Python<'_>, fd: RawFd) -> PyResult<()> {
        self.registrations
            .lock_py_attached(py)
            .unwrap()
            .remove(&fd)
            .map(|_| ())
            .ok_or_else(|| PyKeyError::new_err(fd))
    }

    /// Consume notifier readiness and schedule the next worker operations.
    fn poll(&self, py: Python<'_>, timeout_ms: i32) -> PyResult<Tick> {
        if timeout_ms < 0 {
            return Err(PyValueError::new_err(
                "controller timeout must be non-negative",
            ));
        }
        py.detach(|| self.tick(timeout_ms)).map_err(PyErr::from)
    }

    /// Decide the next transition after Python executes the current phase's I/O.
    fn next_prefetch_step(
        &self,
        looked_up: bool,
        lookups_done: bool,
        loads_done: bool,
    ) -> Option<&'static str> {
        if !lookups_done {
            None
        } else if looked_up {
            Some("plan")
        } else {
            loads_done.then_some("finish")
        }
    }
}

impl ControllerPoller {
    fn tick(&self, timeout_ms: i32) -> io::Result<Tick> {
        let registrations = self.registrations.lock().unwrap().clone();
        let mut descriptors: Vec<_> = registrations
            .keys()
            .map(|&fd| libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            })
            .collect();
        poll_for(&mut descriptors, timeout_ms)?;
        let mut submitted = false;
        let mut completed = BTreeSet::new();
        let mut loaded = BTreeSet::new();
        for (descriptor, route) in descriptors.iter().zip(registrations.values()) {
            if descriptor.revents & libc::POLLIN == 0 {
                continue;
            }
            drain(descriptor.fd, self.eventfd);
            match route {
                Notifier::Submission => submitted = true,
                Notifier::Completion(adapter) => {
                    completed.insert(*adapter);
                }
                Notifier::Load(adapter) => {
                    loaded.insert(*adapter);
                }
                Notifier::Control => {}
            }
        }
        let mut actions = vec!["control"];
        if self.prefetch {
            if submitted {
                actions.push("submissions");
            }
            if !completed.is_empty() || !loaded.is_empty() {
                actions.push("advance");
            }
            actions.extend(["admit", "detach"]);
        } else {
            actions.push("writes");
            if !completed.is_empty() {
                actions.push("complete");
            }
            actions.extend(["submit", "detach", "retry"]);
        }
        Ok((actions, completed, loaded))
    }
}

fn poll_for(descriptors: &mut [libc::pollfd], timeout_ms: i32) -> io::Result<()> {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms as u64);
    let mut remaining = timeout_ms;
    loop {
        // SAFETY: the slice owns valid writable storage throughout this call.
        let result = unsafe {
            libc::poll(
                descriptors.as_mut_ptr(),
                descriptors.len() as libc::nfds_t,
                remaining,
            )
        };
        if result >= 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
        let wait = deadline.saturating_duration_since(Instant::now());
        if wait.is_zero() {
            for descriptor in descriptors.iter_mut() {
                descriptor.revents = 0;
            }
            return Ok(());
        }
        remaining = wait.as_millis().max(1) as i32;
    }
}

fn drain(fd: RawFd, eventfd: bool) {
    let mut buffer = [0u8; 4096];
    let length = if eventfd { 8 } else { buffer.len() };
    loop {
        // SAFETY: the buffer owns at least length writable bytes.
        let read = unsafe { libc::read(fd, buffer.as_mut_ptr().cast(), length) };
        if read < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
            continue;
        }
        if read <= 0 || eventfd {
            break;
        }
    }
}
