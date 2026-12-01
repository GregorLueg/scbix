//! Python entry point for Bixverse scDblFinder.

use bixverse_sc::sc_processing::scdblfinder::{ScDblFinder, ScDblFinderParams, ScDblFinderResult};
use bixverse_sc_data::store::in_memory::{InMemoryCounts, NormLayer};
use num_traits::ToPrimitive;
use numpy::{
    Element, IntoPyArray, PyArray1, PyArrayMethods, PyUntypedArrayMethods, ndarray::Array2,
};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};

// Store normalization uses the Bixverse ingest default, independently of the
// selected-gene normalization performed by scDblFinder.
const STORE_TARGET: f32 = 10_000.0;

fn run_typed<T, I>(
    data: &Bound<'_, PyArray1<T>>,
    indices: &Bound<'_, PyArray1<I>>,
    offsets: Vec<usize>,
    layout: (bool, (usize, usize)),
    params: ScDblFinderParams,
    seed: usize,
    verbose: usize,
) -> PyResult<ScDblFinderResult>
where
    T: Element + Copy + ToPrimitive + Send + Sync,
    I: Element + Copy + ToPrimitive + Send + Sync,
{
    let py = data.py();
    let (is_csr, shape) = layout;
    let values = snapshot(data)?;
    let indices = snapshot(indices)?;
    let values = values.readonly();
    let indices = indices.readonly();
    let values = values.as_slice()?;
    let indices = indices.as_slice()?;
    py.detach(|| {
        let matrix = InMemoryCounts::new(
            values,
            indices,
            offsets,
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
    .map_err(PyValueError::new_err)
}

fn snapshot<'py, T: Element>(array: &Bound<'py, PyArray1<T>>) -> PyResult<Bound<'py, PyArray1<T>>> {
    // NumPy copies into a fresh base array before Rust borrows the memory.
    let copy = PyArray1::zeros(array.py(), array.len(), false);
    array.copy_to(&copy)?;
    Ok(copy)
}

fn sparse_offsets<I>(indptr: &Bound<'_, PyArray1<I>>) -> PyResult<Vec<usize>>
where
    I: Element + Copy + TryInto<usize>,
{
    snapshot(indptr)?
        .readonly()
        .as_slice()?
        .iter()
        .map(|&offset| offset.try_into())
        .collect::<Result<Vec<usize>, _>>()
        .map_err(|_| PyValueError::new_err("invalid sparse offset"))
}

#[pyfunction]
pub(crate) fn scdblfinder<'py>(
    py: Python<'py>,
    counts: &Bound<'py, PyAny>,
    params: &Bound<'py, PyDict>,
    return_features: bool,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let params_json: String = py
        .import("json")?
        .call_method1("dumps", (params,))?
        .extract()?;
    let mut params: ScDblFinderParams =
        serde_json::from_str(&params_json).map_err(|err| PyValueError::new_err(err.to_string()))?;
    params.return_features = return_features;

    let shape: (usize, usize) = counts.getattr("shape")?.extract()?;
    if shape.0 == 0 || shape.1 == 0 || shape.0 == usize::MAX || shape.1 == usize::MAX {
        return Err(PyValueError::new_err("invalid sparse shape"));
    }
    let is_csr = match counts.getattr("format")?.extract::<String>()?.as_str() {
        "csr" => true,
        "csc" => false,
        _ => return Err(PyTypeError::new_err("expected CSR or CSC counts")),
    };
    let values = counts.getattr("data")?;
    let indices = counts.getattr("indices")?;
    let indptr = counts.getattr("indptr")?;
    let offsets = if let Ok(offsets) = indptr.cast::<PyArray1<i32>>() {
        sparse_offsets(offsets)
    } else if let Ok(offsets) = indptr.cast::<PyArray1<i64>>() {
        sparse_offsets(offsets)
    } else {
        Err(PyTypeError::new_err(
            "sparse offsets must be int32 or int64",
        ))
    }?;
    macro_rules! dispatch {
        ($indices:expr, $($value:ty),+) => {{
            $(
                if let Ok(data) = values.cast::<PyArray1<$value>>() {
                    run_typed(
                        data, $indices, offsets, (is_csr, shape),
                        params, seed, verbose,
                    )
                } else
            )+
            { Err(PyTypeError::new_err("unsupported sparse count dtype")) }
        }};
    }
    let res = if let Ok(indices) = indices.cast::<PyArray1<i32>>() {
        dispatch!(indices, f32, f64, i32, i64, u16, u32)
    } else if let Ok(indices) = indices.cast::<PyArray1<i64>>() {
        dispatch!(indices, f32, f64, i32, i64, u16, u32)
    } else {
        Err(PyTypeError::new_err(
            "sparse indices must be int32 or int64",
        ))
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
