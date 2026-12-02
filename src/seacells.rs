//! In-memory CPU SEACells over a cell embedding.

use bixverse_sc::{
    mc_generation::{
        generate::seacells_fit,
        seacells::{SEACellsParams, SeacellsFitResult},
    },
    sc_processing::knn::generate_knn_with_dist,
};
use faer::MatRef;
use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

/// Search neighbours and fit SEACells on the private embedding.
fn fit_embedding(
    embedding: MatRef<'_, f32>,
    params: &SEACellsParams,
    seed: usize,
) -> Result<SeacellsFitResult, String> {
    let n = embedding.nrows();
    let k = params.knn_params.k;
    if n < 2 || embedding.ncols() == 0 {
        return Err("use_rep must contain at least two cells and one component".into());
    }
    if !(1..=n).contains(&params.n_sea_cells) {
        return Err("n_sea_cells must be between 1 and n_obs".into());
    }
    if !(1..n).contains(&k) {
        return Err("k must be positive and smaller than n_obs".into());
    }
    if params.max_iter < params.min_iter {
        return Err(format!("max_iter must be at least {}", params.min_iter));
    }
    if (0..n).any(|row| (0..embedding.ncols()).any(|col| !embedding[(row, col)].is_finite())) {
        return Err("use_rep must contain only finite float32 values".into());
    }

    let (indices, distances) =
        generate_knn_with_dist(embedding, &params.knn_params, true, false, seed, false)
            .map_err(|err| format!("SEACells neighbour search failed: {err}"))?;
    let distances = distances.ok_or("SEACells neighbour search returned no distances")?;
    if indices.len() != n || distances.len() != n {
        return Err("SEACells neighbour search returned the wrong number of rows".into());
    }
    for (row, (neighbors, distances)) in indices.iter().zip(&distances).enumerate() {
        if neighbors.len() != k || distances.len() != k {
            return Err(format!(
                "SEACells neighbour search returned a short row ({row}); try a smaller k or an exact method"
            ));
        }
        // The upstream RBF divides by the product of two median distances.
        let bandwidth = distances[k / 2];
        let squared = bandwidth * bandwidth;
        if squared == 0.0 || !squared.is_finite() {
            return Err(format!(
                "SEACells bandwidth is zero or outside the float32 range in row {row}; check for duplicate cells or rescale the embedding"
            ));
        }
    }

    seacells_fit(embedding, &indices, &distances, params, seed, 0)
        .map_err(|err| format!("SEACells fit failed: {err}"))
}

/// Infer convergence from the RSS history until upstream exposes a flag.
fn converged(rss: &[f32], params: &SEACellsParams) -> bool {
    let n_iter = rss.len().saturating_sub(1);
    n_iter >= params.min_iter.max(2)
        && (rss[n_iter - 1] - rss[n_iter]).abs() < params.convergence_epsilon * rss[0]
}

/// Remap occupied groups to categorical codes.
fn compact_groups(
    assignments: &mut [usize],
    groups: Vec<Vec<usize>>,
    mut archetypes: Vec<usize>,
) -> (Vec<usize>, Vec<usize>) {
    let mut occupied = Vec::with_capacity(archetypes.len());
    for (id, group) in groups.into_iter().enumerate() {
        if !group.is_empty() {
            for cell in group {
                assignments[cell] = occupied.len();
            }
            archetypes[occupied.len()] = archetypes[id];
            occupied.push(id);
        }
    }
    archetypes.truncate(occupied.len());
    (occupied, archetypes)
}

/// Fit CPU SEACells and return cell-aligned assignments and diagnostics.
#[pyfunction]
pub(crate) fn seacells<'py>(
    py: Python<'py>,
    embedding: &Bound<'py, PyArray2<f32>>,
    params: &Bound<'py, PyDict>,
    seed: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let params: SEACellsParams = pythonize::depythonize(params.as_any())
        .map_err(|err| PyValueError::new_err(format!("invalid SEACells parameters: {err}")))?;
    let shape = embedding.shape();
    // The detached fit must never borrow caller-owned memory.
    let snapshot = PyArray2::zeros(py, [shape[0], shape[1]], false);
    embedding.copy_to(&snapshot)?;
    let embedding = snapshot.try_readonly()?;
    let mat = MatRef::from_row_major_slice(embedding.as_slice()?, shape[0], shape[1]);
    let (mut assignments, groups, archetypes, rss) = py
        .detach(|| fit_embedding(mat, &params, seed))
        .map_err(PyValueError::new_err)?;
    let (occupied, archetypes) = compact_groups(&mut assignments, groups, archetypes);

    let out = PyDict::new(py);
    out.set_item("n_iter", rss.len() - 1)?;
    out.set_item("converged", converged(&rss, &params))?;
    out.set_item("assignments", assignments.into_pyarray(py))?;
    out.set_item("occupied", occupied)?;
    out.set_item("archetypes", archetypes.into_pyarray(py))?;
    out.set_item("rss", rss.into_pyarray(py))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_fit_matches_upstream() {
        let x: Vec<f32> = (0..192)
            .map(|i| ((i * 83 % 191) as f32 * 0.19).sin())
            .collect();
        let mat = MatRef::from_row_major_slice(&x, 64, 3);
        let mut params = SEACellsParams {
            n_sea_cells: 8,
            ..Default::default()
        };
        params.knn_params.knn_method = "exhaustive".into();
        let seed = 42;
        let (idx, dist) =
            generate_knn_with_dist(mat, &params.knn_params, true, false, seed, false).unwrap();
        let expected = seacells_fit(mat, &idx, &dist.unwrap(), &params, seed, 0).unwrap();
        assert_eq!(fit_embedding(mat, &params, seed).unwrap(), expected);
    }

    #[test]
    fn compaction_keeps_original_ids_and_matching_archetypes() {
        let mut codes = [2, 0, 2];
        let (occupied, archetypes) =
            compact_groups(&mut codes, vec![vec![1], vec![], vec![0, 2]], vec![1, 0, 2]);
        assert_eq!(occupied, [0, 2]);
        assert_eq!(archetypes, [1, 2]);
        assert_eq!(codes, [1, 0, 1]);
    }

    #[test]
    fn convergence_checks_the_final_iteration_and_strict_threshold() {
        let params = SEACellsParams {
            min_iter: 2,
            max_iter: 2,
            convergence_epsilon: 0.125,
            ..Default::default()
        };
        assert!(converged(&[8.0, 4.0, 3.5], &params));
        assert!(!converged(&[8.0, 4.0, 3.0], &params));
        assert!(!converged(&[8.0, 8.0], &params));
    }
}
