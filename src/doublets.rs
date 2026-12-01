//! Python entry point for Bixverse scDblFinder.

use bixverse_sc::sc_processing::scdblfinder::{ScDblFinder, ScDblFinderParams};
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

/// Store normalisation uses the Bixverse ingest default, independently of the
/// selected-gene normalisation performed by scDblFinder.
const STORE_TARGET: f32 = 10_000.0;

/// Copy through NumPy before creating Rust references to caller-owned data.
fn snapshot<'py, T: Element, U: Element>(
    array: &Bound<'py, PyArray1<T>>,
) -> PyResult<Bound<'py, PyArray1<U>>> {
    let copy = PyArray1::zeros(array.py(), array.len(), false);
    array.copy_to(&copy)?;
    Ok(copy)
}

/// Snapshot signed 32-bit values and reject negatives.
fn nonnegative_i32<'py>(
    array: &Bound<'py, PyArray1<i32>>,
    error: &'static str,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let copy = snapshot::<_, u32>(array)?;
    // Only negative i32 values can set the high bit after conversion.
    if copy
        .readonly()
        .as_slice()?
        .iter()
        .any(|&v| v > i32::MAX as u32)
    {
        return Err(PyValueError::new_err(error));
    }
    Ok(copy)
}

/// Apply a checked conversion to a private snapshot.
fn convert<T, U>(
    array: &Bound<'_, PyArray1<T>>,
    convert: impl Fn(T) -> Option<U>,
    error: &'static str,
) -> PyResult<Vec<U>>
where
    T: Element + Copy,
{
    snapshot::<_, T>(array)?
        .readonly()
        .as_slice()?
        .iter()
        .map(|&value| convert(value).ok_or_else(|| PyValueError::new_err(error)))
        .collect()
}

/// Supported input dtypes for sparse counts.
#[derive(FromPyObject)]
enum CountBuffer<'py> {
    F32(Bound<'py, PyArray1<f32>>),
    F64(Bound<'py, PyArray1<f64>>),
    I32(Bound<'py, PyArray1<i32>>),
    I64(Bound<'py, PyArray1<i64>>),
    U16(Bound<'py, PyArray1<u16>>),
    U32(Bound<'py, PyArray1<u32>>),
}

const INVALID_COUNTS: &str =
    "scDblFinder requires finite, non-negative integer counts that fit in uint32";

/// Convert a count only if it represents an exact unsigned integer.
fn checked_count(value: f64) -> Option<u32> {
    (value.fract() == 0.0).then(|| value.to_u32()).flatten()
}

/// Snapshot input counts and convert them to the engine dtype.
fn count_values<'py, T: Element + Copy + ToPrimitive>(
    array: &Bound<'py, PyArray1<T>>,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let values = convert(array, |v| checked_count(v.to_f64()?), INVALID_COUNTS)?;
    Ok(values.into_pyarray(array.py()))
}

/// Supported dtypes for SciPy compressed sparse indices and offsets.
#[derive(FromPyObject)]
enum IndexBuffer<'py> {
    I32(Bound<'py, PyArray1<i32>>),
    I64(Bound<'py, PyArray1<i64>>),
}

impl<'py> IndexBuffer<'py> {
    /// Snapshot sparse indices as unsigned integers.
    fn indices(&self) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let error = "sparse indices must be in range";
        match self {
            Self::I32(values) => nonnegative_i32(values, error),
            Self::I64(values) => {
                Ok(convert(values, |v| v.to_u32(), error)?.into_pyarray(values.py()))
            }
        }
    }

    /// Snapshot sparse offsets in the engine's pointer-sized representation.
    fn offsets(&self) -> PyResult<Vec<usize>> {
        let error = "invalid sparse offset";
        match self {
            Self::I32(values) => convert(values, |v| v.to_usize(), error),
            Self::I64(values) => convert(values, |v| v.to_usize(), error),
        }
    }
}

/// Fit scDblFinder with private sparse buffers and return cell-aligned results.
#[pyfunction]
pub(crate) fn scdblfinder<'py>(
    py: Python<'py>,
    counts: &Bound<'py, PyAny>,
    params: &Bound<'py, PyDict>,
    return_features: bool,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let mut params: ScDblFinderParams = pythonize::depythonize(params.as_any())
        .map_err(|err| PyValueError::new_err(format!("invalid scDblFinder parameters: {err}")))?;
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
    let offsets = counts
        .getattr("indptr")?
        .extract::<IndexBuffer<'_>>()?
        .offsets()?;
    let values = match counts.getattr("data")?.extract::<CountBuffer<'_>>()? {
        CountBuffer::F32(data) => count_values(&data),
        CountBuffer::F64(data) => count_values(&data),
        CountBuffer::I32(data) => nonnegative_i32(&data, INVALID_COUNTS),
        CountBuffer::I64(data) => count_values(&data),
        CountBuffer::U16(data) => snapshot(&data),
        CountBuffer::U32(data) => snapshot(&data),
    }?;
    let indices = counts
        .getattr("indices")?
        .extract::<IndexBuffer<'_>>()?
        .indices()?;
    // These arrays are private, so Python cannot mutate them while detached.
    let values = values.readonly();
    let indices = indices.readonly();
    let values = values.as_slice()?;
    let indices = indices.as_slice()?;
    let res = py
        .detach(|| {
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

#[cfg(test)]
mod tests {
    use super::checked_count;

    #[test]
    fn rejects_lossy_count_conversion() {
        for value in [
            -1.0,
            -0.5,
            0.5,
            f64::NAN,
            f64::INFINITY,
            f64::from(u32::MAX) + 1.0,
        ] {
            assert_eq!(checked_count(value), None);
        }
        assert_eq!(checked_count(0.0), Some(0));
        assert_eq!(checked_count(f64::from(u32::MAX)), Some(u32::MAX));
    }
}
