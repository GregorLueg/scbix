//! Python bindings behind `scbix`.
//!
//! Assembles the `_scbix` extension module: `__version__`, `gpu_available`,
//! and the pyfunctions from the modules below.

use pyo3::prelude::*;

mod convert;
mod doublets;
mod error;
mod gpu;
mod seacells;

#[pymodule]
fn _scbix(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(doublets::scdblfinder, m)?)?;
    Ok(())
}
