//! Python entry point for Bixverse scDblFinder.
//!
//! Borrows the compressed sparse buffers Python hands over. `InMemoryCounts`
//! validates them, so nothing is checked here.

use bixverse_sc::sc_processing::scdblfinder::{ScDblFinder, ScDblFinderParams};
use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};
use numpy::{IntoPyArray, PyReadonlyArray1, ndarray::Array2};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

/// Store normalisation uses the Bixverse ingest default, independently of the
/// selected-gene normalisation performed by scDblFinder.
const STORE_TARGET: f32 = 10_000.0;

/// Fit scDblFinder on borrowed sparse counts and return cell-aligned results.
///
/// ### Params
///
/// * `data` - Stored counts
/// * `indices` - Minor-axis index of each stored count
/// * `indptr` - Run offsets along the compressed axis
/// * `shape` - `(cells, genes)`
/// * `is_csr` - `true` for CSR (one run per cell), `false` for CSC
/// * `params` - Flat `ScDblFinderParams` mapping
/// * `return_features` - Also return the classifier features
/// * `seed` - Seed
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// Dict with per-cell calls, scores and cluster labels, the selected gene
/// indices, threshold, detected doublet rate and, if requested, the feature
/// names and a `(cells, features)` matrix.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn scdblfinder<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, u32>,
    indices: PyReadonlyArray1<'py, i32>,
    indptr: PyReadonlyArray1<'py, i64>,
    shape: (usize, usize),
    is_csr: bool,
    params: &Bound<'py, PyDict>,
    return_features: bool,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let mut params: ScDblFinderParams = pythonize::depythonize(params.as_any())
        .map_err(|err| PyValueError::new_err(format!("invalid scDblFinder parameters: {err}")))?;
    params.return_features = return_features;

    let indptr = indptr
        .as_slice()?
        .iter()
        .map(|&p| usize::try_from(p))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| PyValueError::new_err("invalid sparse offset"))?;
    let values = data.as_slice()?;
    let indices = indices.as_slice()?;
    let res = py
        .detach(|| {
            let matrix = InMemoryCounts::new(
                values,
                indices,
                indptr,
                is_csr,
                shape,
                NormLayer::Derived {
                    target_size: STORE_TARGET,
                },
                None,
            )
            .map_err(|err| err.to_string())?;
            ScDblFinder::new(
                &matrix.genes(),
                &matrix.cells(),
                params,
                &(0..shape.0).collect::<Vec<_>>(),
            )
            .run(seed, true, verbose)
            .map_err(|err| err.to_string())
        })
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item(
        "predicted_doublets",
        res.predicted_doublets.into_pyarray(py),
    )?;
    out.set_item("doublet_scores", res.doublet_scores.into_pyarray(py))?;
    out.set_item("cxds_scores", res.cxds.into_pyarray(py))?;
    out.set_item("weighted", res.weighted.into_pyarray(py))?;
    out.set_item("cluster_labels", res.cluster_labels.into_pyarray(py))?;
    out.set_item("selected_genes", res.selected_genes.into_pyarray(py))?;
    out.set_item("threshold", res.threshold)?;
    out.set_item("detected_doublet_rate", res.detected_doublet_rate)?;
    if let Some(features) = res.features {
        let matrix = Array2::from_shape_fn(
            (features.values.nrows(), features.values.ncols()),
            |(i, j)| features.values[(i, j)],
        );
        out.set_item("feature_names", features.feature_names)?;
        out.set_item("feature_mat", matrix.into_pyarray(py))?;
    }
    Ok(out)
}
