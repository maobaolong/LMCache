// SPDX-License-Identifier: Apache-2.0

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use std::collections::BTreeMap;
use std::io;
use std::os::fd::RawFd;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// A controller's notifier registrations and readiness loop.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct ControllerPoller {
    registrations: Mutex<BTreeMap<RawFd, i16>>,
    eventfd: bool,
}

#[pymethods]
impl ControllerPoller {
    #[new]
    fn new(eventfd: bool) -> Self {
        Self {
            registrations: Mutex::new(BTreeMap::new()),
            eventfd,
        }
    }

    fn register(&self, fd: RawFd, flags: i16) {
        self.registrations.lock().unwrap().insert(fd, flags);
    }

    fn unregister(&self, fd: RawFd) -> PyResult<()> {
        self.registrations
            .lock()
            .unwrap()
            .remove(&fd)
            .map(|_| ())
            .ok_or_else(|| PyKeyError::new_err(fd))
    }

    /// Poll and drain readable notifiers before returning a readiness batch.
    fn poll(&self, py: Python<'_>, timeout_ms: i32) -> PyResult<Vec<(RawFd, i16)>> {
        if timeout_ms < 0 {
            return Err(PyValueError::new_err(
                "controller timeout must be non-negative",
            ));
        }
        py.detach(|| -> io::Result<_> {
            let mut descriptors: Vec<_> = self
                .registrations
                .lock()
                .unwrap()
                .iter()
                .map(|(&fd, &events)| libc::pollfd {
                    fd,
                    events,
                    revents: 0,
                })
                .collect();
            poll_for(&mut descriptors, timeout_ms)?;
            Ok(descriptors
                .into_iter()
                .filter(|entry| entry.revents != 0)
                .map(|entry| {
                    if entry.revents & libc::POLLIN != 0 {
                        drain(entry.fd, self.eventfd);
                    }
                    (entry.fd, entry.revents)
                })
                .collect())
        })
        .map_err(PyErr::from)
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
