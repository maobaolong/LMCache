// SPDX-License-Identifier: Apache-2.0

//! Rolling BLAKE3 hashes over the wire token representation. A LOOKUP may
//! inspect a longer prompt than the prefix the session actually consumes.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

const HASH: usize = blake3::OUT_LEN;
const TOKEN: usize = 4;

#[pyclass(module = "lmcache.v1.distributed._rust_core")]
pub(crate) struct NativeSession {
    stride: usize,
    seed: [u8; HASH],
    committed: Py<PyBytes>,
    pending: Option<(Py<PyBytes>, Py<PyBytes>)>,
}

impl NativeSession {
    fn checked_end(&self, tokens: &[u8], end: usize) -> PyResult<usize> {
        let stop = end
            .checked_mul(TOKEN)
            .filter(|&n| tokens.len() % TOKEN == 0 && n <= tokens.len() && n % self.stride == 0);
        stop.ok_or_else(|| PyValueError::new_err("invalid packed token boundary"))
    }

    fn extend(&self, tokens: &[u8], prefix: &[u8]) -> Vec<u8> {
        let mut hashes = prefix.to_vec();
        let mut prev = prefix.last_chunk::<HASH>().copied().unwrap_or(self.seed);
        for chunk in tokens.chunks_exact(self.stride) {
            prev = *blake3::Hasher::new()
                .update(&prev)
                .update(chunk)
                .finalize()
                .as_bytes();
            hashes.extend_from_slice(&prev);
        }
        hashes
    }
}

#[pymethods]
impl NativeSession {
    #[new]
    fn new(py: Python<'_>, chunk_size: usize, seed: &[u8]) -> PyResult<Self> {
        let stride = chunk_size
            .checked_mul(TOKEN)
            .filter(|n| *n > 0)
            .ok_or_else(|| PyValueError::new_err("invalid chunk size"))?;
        Ok(Self {
            stride,
            seed: seed
                .try_into()
                .map_err(|_| PyValueError::new_err("invalid BLAKE3 prefix"))?,
            committed: PyBytes::new(py, &[]).unbind(),
            pending: None,
        })
    }

    #[getter]
    fn committed(&self, py: Python<'_>) -> Py<PyBytes> {
        self.committed.clone_ref(py)
    }

    fn lookup(&mut self, py: Python<'_>, tokens: Py<PyBytes>, end: usize) -> PyResult<Py<PyBytes>> {
        let data = tokens.as_bytes(py);
        let stop = self.checked_end(data, end)?;
        let packed = py.detach(|| self.extend(&data[..stop], &[]));
        let hashes = PyBytes::new(py, &packed).unbind();
        self.pending = Some((tokens, hashes.clone_ref(py)));
        Ok(hashes)
    }

    fn resolve(
        &mut self,
        py: Python<'_>,
        tokens: &Bound<'_, PyBytes>,
        end: usize,
    ) -> PyResult<Py<PyBytes>> {
        let data = tokens.as_bytes();
        let stop = self.checked_end(data, end)?;
        let count = stop / self.stride;
        let prior = self.committed.as_bytes(py);
        let processed = prior.len() / HASH;
        if count <= processed {
            return Ok(if count == processed {
                self.committed(py)
            } else {
                PyBytes::new(py, &prior[..count * HASH]).unbind()
            });
        }
        if let Some((prompt, hashes)) = self.pending.take() {
            let cached = hashes.as_bytes(py);
            if prompt.as_bytes(py) == data
                && cached.len() / HASH >= count
                && cached.starts_with(prior)
            {
                self.committed = if cached.len() / HASH == count {
                    hashes
                } else {
                    PyBytes::new(py, &cached[..count * HASH]).unbind()
                };
                return Ok(self.committed(py));
            }
        }
        let packed = py.detach(|| self.extend(&data[processed * self.stride..stop], prior));
        self.committed = PyBytes::new(py, &packed).unbind();
        Ok(self.committed(py))
    }
}
