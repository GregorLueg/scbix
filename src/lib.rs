//! Python bindings behind `scbix`.
//!
//! Assembles the `_scbix` extension module: `__version__`, `gpu_available`,
//! and the pyfunctions from the modules below.

mod convert;
mod doublets;
mod error;
mod gpu;
mod seacells;
