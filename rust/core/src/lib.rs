// SPDX-License-Identifier: Apache-2.0

mod controller_loop;
mod controller_state;
mod dram_l1;
mod eviction;
mod object_key_batch;
mod object_key_identity;
mod read_lease;
mod read_result;
mod result_rows;
mod storage_planner;

use controller_loop::ControllerPoller;
use controller_state::{PrefetchQueue, StoreBudget};
use dram_l1::{MemoryHandle, NativeReadDeadline, RustDramL1};
use object_key_batch::ObjectKeyBatch;
use object_key_identity::ObjectKeyIdentity;
use pyo3::prelude::*;
use storage_planner::StoragePlanner;

#[pymodule]
fn _rust_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ObjectKeyIdentity>()?;
    module.add_class::<ObjectKeyBatch>()?;
    module.add_class::<MemoryHandle>()?;
    module.add_class::<dram_l1::WriterBatch>()?;
    module.add_class::<read_lease::ReadLease>()?;
    read_result::init(module)?;
    module.add_class::<result_rows::ReadOrder>()?;
    module.add_class::<read_lease::LeaseLayout>()?;
    module.add_class::<dram_l1::PackedReads>()?;
    module.add_function(wrap_pyfunction!(dram_l1::_host_regions, module)?)?;
    module.add_class::<NativeReadDeadline>()?;
    module.add_class::<RustDramL1>()?;
    module.add_class::<PrefetchQueue>()?;
    module.add_class::<StoreBudget>()?;
    module.add_class::<ControllerPoller>()?;
    module.add_class::<StoragePlanner>()
}
