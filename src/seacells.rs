//! In-memory CPU SEACells over a cell embedding.

use std::panic::catch_unwind;

use bixverse_sc::{
    mc_generation::{
        generate::seacells_fit,
        seacells::{SEACellsParams, SeacellsFitResult},
    },
    sc_processing::knn::{generate_knn_with_dist, parse_knn_method},
};
use faer::MatRef;
use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};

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
        return Err("n_metacells must be between 1 and n_obs".into());
    }
    if !(1..n).contains(&k) {
        return Err("n_neighbors must be positive and smaller than n_obs".into());
    }
    if params.max_iter < params.min_iter {
        return Err(format!("max_iter must be at least {}", params.min_iter));
    }
    if parse_knn_method(&params.knn_params.knn_method).is_none() {
        return Err("knn_method must be kmknn, exhaustive, hnsw, annoy, nndescent, or ivf".into());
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
                "SEACells neighbour search returned a short row ({row}); try fewer n_neighbors or an exact method"
            ));
        }
        if neighbors.iter().any(|&j| j >= n || j == row)
            || distances.iter().any(|d| !d.is_finite() || *d < 0.0)
        {
            return Err(format!(
                "SEACells neighbour search returned invalid distances or indices in row {row}"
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

    let result = seacells_fit(embedding, &indices, &distances, params, seed, 0)
        .map_err(|err| format!("SEACells fit failed: {err}"))?;
    if result.3.iter().any(|rss| !rss.is_finite()) {
        return Err("SEACells fit produced non-finite RSS; check the embedding scale".into());
    }
    Ok(result)
}

fn converged(rss: &[f32], params: &SEACellsParams) -> bool {
    let n_iter = rss.len().saturating_sub(1);
    n_iter >= params.min_iter.max(2)
        && (rss[n_iter - 1] - rss[n_iter]).abs() < params.convergence_epsilon * rss[0]
}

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

#[pyfunction]
#[pyo3(signature = (embedding, n_metacells, n_neighbors, knn_method, max_iter, seed))]
pub(crate) fn seacells<'py>(
    py: Python<'py>,
    embedding: &Bound<'py, PyUntypedArray>,
    n_metacells: usize,
    n_neighbors: Option<usize>,
    knn_method: Option<&str>,
    max_iter: Option<usize>,
    seed: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "float32")?;
    kwargs.set_item("order", "C")?;
    // A read-only borrow alone cannot stop Python aliases writing during detach.
    kwargs.set_item("copy", true)?;
    let snapshot = py
        .import("numpy")?
        .call_method("array", (embedding,), Some(&kwargs))?;
    let embedding = snapshot.cast::<PyArray2<f32>>()?.try_readonly()?;
    let shape = embedding.shape();
    let mat = MatRef::from_row_major_slice(embedding.as_slice()?, shape[0], shape[1]);
    let mut params = SEACellsParams {
        n_sea_cells: n_metacells,
        ..Default::default()
    };
    if let Some(k) = n_neighbors {
        params.knn_params.k = k;
    }
    if let Some(method) = knn_method {
        params.knn_params.knn_method = method.to_ascii_lowercase();
    }
    if let Some(limit) = max_iter {
        params.max_iter = limit;
    }
    let (mut assignments, groups, archetypes, rss) = py
        .detach(|| catch_unwind(|| fit_embedding(mat, &params, seed)))
        .map_err(|panic| {
            let detail = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("unknown Rust panic");
            PyRuntimeError::new_err(format!("Bixverse SEACells failed internally: {detail}"))
        })?
        .map_err(PyValueError::new_err)?;

    let (occupied, archetypes) = compact_groups(&mut assignments, groups, archetypes);

    let effective = PyDict::new(py);
    effective.set_item("n_metacells", params.n_sea_cells)?;
    effective.set_item("n_neighbors", params.knn_params.k)?;
    effective.set_item("knn_method", &params.knn_params.knn_method)?;
    effective.set_item("metric", &params.knn_params.ann_dist)?;
    effective.set_item("seed", seed)?;
    effective.set_item("max_iter", params.max_iter)?;
    effective.set_item("min_iter", params.min_iter)?;
    effective.set_item("max_fw_iters", params.max_fw_iters)?;
    effective.set_item("convergence_epsilon", params.convergence_epsilon)?;
    effective.set_item("graph_building", &params.graph_building)?;
    effective.set_item("greedy_threshold", params.greedy_threshold)?;
    effective.set_item("pruning", params.pruning)?;
    effective.set_item("pruning_threshold", params.pruning_threshold)?;

    let out = PyDict::new(py);
    out.set_item("params", effective)?;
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
