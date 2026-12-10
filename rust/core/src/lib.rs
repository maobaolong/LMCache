// SPDX-License-Identifier: Apache-2.0

mod object_key_identity;
mod resident_index;

use object_key_identity::ObjectKeyIdentity;
use pyo3::prelude::*;
use resident_index::ResidentIndex;

#[pymodule]
fn _rust_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ObjectKeyIdentity>()?;
    module.add_class::<ResidentIndex>()
}
