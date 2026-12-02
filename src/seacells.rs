//! In-memory CPU SEACells over a borrowed cell embedding.
//!
//! Python validates the embedding and the parameters against it. The kNN row
//! and bandwidth checks and `converged` stay here until bixverse-rs covers
//! them: https://github.com/GregorLueg/bixverse-rs/issues/138.

use bixverse_sc::{
    mc_generation::{
        generate::seacells_fit,
        seacells::{SEACellsParams, SeacellsFitResult},
    },
    sc_processing::knn::generate_knn_with_dist,
};
use faer::MatRef;
use numpy::{IntoPyArray, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

/////////////
// Helpers //
/////////////

/// Search neighbours and fit SEACells on the embedding.
///
/// ### Params
///
/// * `embedding` - Cells by components
/// * `params` - The SEACells parameters
/// * `seed` - Seed for the neighbour search and the fit
///
/// ### Returns
///
/// The upstream fit result, or a message for a short kNN row, a zero or
/// non-finite bandwidth, or an upstream failure.
fn fit_embedding(
    embedding: MatRef<'_, f32>,
    params: &SEACellsParams,
    seed: usize,
) -> Result<SeacellsFitResult, String> {
    let k = params.knn_params.k;
    let (indices, distances) =
        generate_knn_with_dist(embedding, &params.knn_params, true, false, seed, false)
            .map_err(|err| format!("SEACells neighbour search failed: {err}"))?;
    let distances = distances.ok_or("SEACells neighbour search returned no distances")?;
    // Upstream indexes `distances[k / 2]` and divides by its square (bixverse-rs#138).
    for (row, (neighbours, distances)) in indices.iter().zip(&distances).enumerate() {
        if neighbours.len() != k || distances.len() != k {
            return Err(format!(
                "SEACells neighbour search returned a short row ({row}); try a smaller k or an exact method"
            ));
        }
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

/// Infer convergence from the RSS history until upstream exposes a flag:
/// https://github.com/GregorLueg/bixverse-rs/issues/138.
///
/// ### Params
///
/// * `rss` - RSS history, the initial objective first
/// * `params` - The SEACells parameters
///
/// ### Returns
///
/// Whether the last iteration met the upstream stopping rule.
fn converged(rss: &[f32], params: &SEACellsParams) -> bool {
    let n_iter = rss.len().saturating_sub(1);
    n_iter >= params.min_iter.max(2)
        && (rss[n_iter - 1] - rss[n_iter]).abs() < params.convergence_epsilon * rss[0]
}

/// Remap occupied groups to categorical codes.
///
/// ### Params
///
/// * `assignments` - Group per cell, rewritten to the compacted code
/// * `groups` - Member cells per group, empty for unoccupied groups
/// * `archetypes` - Archetype cell per group
///
/// ### Returns
///
/// `(original id of each occupied group, archetype per occupied group)`.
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
///
/// ### Params
///
/// * `embedding` - C-contiguous cells by components
/// * `params` - Flat `SEACellsParams` mapping
/// * `seed` - Seed for the neighbour search and the fit
///
/// ### Returns
///
/// Dict with the compacted assignment per cell, the original id and archetype
/// cell of each occupied metacell, the RSS history, the iteration count and
/// whether the fit converged.
#[pyfunction]
pub(crate) fn seacells<'py>(
    py: Python<'py>,
    embedding: PyReadonlyArray2<'py, f32>,
    params: &Bound<'py, PyDict>,
    seed: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let params: SEACellsParams = pythonize::depythonize(params.as_any())
        .map_err(|err| PyValueError::new_err(format!("invalid SEACells parameters: {err}")))?;
    let shape = embedding.shape();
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

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedding_fit_matches_upstream() {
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
    fn test_compaction_keeps_original_ids_and_matching_archetypes() {
        let mut codes = [2, 0, 2];
        let (occupied, archetypes) =
            compact_groups(&mut codes, vec![vec![1], vec![], vec![0, 2]], vec![1, 0, 2]);
        assert_eq!(occupied, [0, 2]);
        assert_eq!(archetypes, [1, 2]);
        assert_eq!(codes, [1, 0, 1]);
    }

    #[test]
    fn test_convergence_checks_the_final_iteration_and_strict_threshold() {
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
