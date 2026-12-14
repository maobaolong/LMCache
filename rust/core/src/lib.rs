// SPDX-License-Identifier: Apache-2.0

mod dram_l1;
mod eviction;
mod object_key_batch;
mod object_key_identity;
mod read_view;

use dram_l1::{MemoryHandle, NativeReadDeadline, RustDramL1};
use object_key_batch::ObjectKeyBatch;
use object_key_identity::ObjectKeyIdentity;
use pyo3::prelude::*;

#[pymodule]
fn _rust_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ObjectKeyIdentity>()?;
    module.add_class::<ObjectKeyBatch>()?;
    module.add_class::<MemoryHandle>()?;
    module.add_class::<read_view::ReadView>()?;
    module.add_class::<NativeReadDeadline>()?;
    module.add_class::<RustDramL1>()
}
