//! Python entry point for Bixverse scDblFinder.

use bixverse_sc::sc_processing::scdblfinder::{ScDblFinder, ScDblFinderParams, ScDblFinderResult};
use num_traits::ToPrimitive;
use numpy::{Element, IntoPyArray, PyReadonlyArray1, ndarray::Array2};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};

use crate::convert::BorrowedCsr;

// Store normalization uses the Bixverse ingest default, independently of the
// selected-gene normalization performed by scDblFinder.
const STORE_TARGET: f32 = 10_000.0;

fn run_typed<T, I>(
    py: Python<'_>,
    data: PyReadonlyArray1<'_, T>,
    indices: PyReadonlyArray1<'_, I>,
    indptr: PyReadonlyArray1<'_, I>,
    shape: (usize, usize),
    params: ScDblFinderParams,
    seed: usize,
    streaming: bool,
    verbose: usize,
) -> PyResult<ScDblFinderResult>
where
    T: Element + Copy + ToPrimitive + Sync,
    I: Element + Copy + TryInto<usize> + Sync,
{
    let values = data.as_slice()?;
    let indices = indices.as_slice()?;
    let offsets = indptr.as_slice()?;
    py.detach(|| {
        let matrix = BorrowedCsr::new(
            values,
            indices,
            offsets.iter().map(|&i| i.try_into().ok()),
            shape,
            STORE_TARGET,
        )
        .map_err(str::to_owned)?;
        ScDblFinder::new(
            &matrix.reader(false),
            &matrix.reader(true),
            params,
            &(0..shape.0).collect::<Vec<_>>(),
        )
        .run(seed, streaming, verbose)
        .map_err(|err| err.to_string())
    })
    .map_err(PyValueError::new_err)
}

#[pyfunction]
pub(crate) fn scdblfinder<'py>(
    py: Python<'py>,
    counts: &Bound<'py, PyAny>,
    params: &Bound<'py, PyDict>,
    return_features: bool,
    seed: usize,
    streaming: bool,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let params_json: String = py
        .import("json")?
        .call_method1("dumps", (params,))?
        .extract()?;
    let mut params: ScDblFinderParams =
        serde_json::from_str(&params_json).map_err(|err| PyValueError::new_err(err.to_string()))?;
    params.return_features = return_features;

    let shape = counts.getattr("shape")?.extract()?;
    let values = counts.getattr("data")?;
    let indices = counts.getattr("indices")?;
    let indptr = counts.getattr("indptr")?;
    macro_rules! dispatch {
        ($index:ty, $($value:ty),+) => {{
            $(
                if let Ok(data) = values.extract::<PyReadonlyArray1<$value>>() {
                    run_typed::<$value, $index>(
                        py, data, indices.extract()?, indptr.extract()?, shape,
                        params, seed, streaming, verbose,
                    )
                } else
            )+
            { Err(PyTypeError::new_err("unsupported CSR count dtype")) }
        }};
    }
    let res = if indices.extract::<PyReadonlyArray1<i32>>().is_ok() {
        dispatch!(i32, f32, f64, i32, i64, u16, u32)
    } else if indices.extract::<PyReadonlyArray1<i64>>().is_ok() {
        dispatch!(i64, f32, f64, i32, i64, u16, u32)
    } else {
        Err(PyTypeError::new_err("CSR indices must be int32 or int64"))
    }?;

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
