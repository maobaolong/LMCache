// SPDX-License-Identifier: Apache-2.0

mod dram_l1;
mod memory_handle;
mod object_key_batch;
mod object_key_identity;
mod read_lease;
mod read_result;
mod result_rows;

pub use memory_handle::MemoryHandle;
use object_key_batch::ObjectKeyBatch;
use object_key_identity::ObjectKeyIdentity;
use pyo3::prelude::*;

#[pymodule(gil_used = false)]
fn _rust_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ObjectKeyIdentity>()?;
    module.add_class::<ObjectKeyBatch>()?;
    module.add_class::<MemoryHandle>()?;
    module.add_class::<dram_l1::DramLease>()?;
    module.add_class::<dram_l1::WriterBatch>()?;
    // The portable result path aliases _ReadResult to the registered lease.
    module.add_class::<read_lease::ReadLease>()?;
    read_result::init(module)?;
    module.add_class::<result_rows::ReadOrder>()?;
    module.add_class::<read_lease::LeaseLayout>()?;
    module.add_class::<dram_l1::RustDramL1>()?;
    module.add_class::<dram_l1::manager::RustDramL1Manager>()
}
