//! In-memory CPU SEACells over a borrowed cell embedding.
//!
//! Python validates the embedding and the parameters against it; bixverse-sc
//! validates the kNN graph and bandwidths.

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
/// The upstream fit result, or a neighbour search or fit failure.
fn fit_embedding(
    embedding: MatRef<'_, f32>,
    params: &SEACellsParams,
    seed: usize,
) -> Result<SeacellsFitResult, String> {
    let (indices, distances) =
        generate_knn_with_dist(embedding, &params.knn_params, true, false, seed, false)
            .map_err(|err| format!("SEACells neighbour search failed: {err}"))?;
    let distances = distances.ok_or("SEACells neighbour search returned no distances")?;

    seacells_fit(embedding, &indices, &distances, params, seed, 0)
        .map_err(|err| format!("SEACells fit failed: {err}"))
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
    let SeacellsFitResult {
        mut assignments,
        groups,
        archetypes,
        rss,
        converged,
    } = py
        .detach(|| fit_embedding(mat, &params, seed))
        .map_err(PyValueError::new_err)?;
    let (occupied, archetypes) = compact_groups(&mut assignments, groups, archetypes);

    let out = PyDict::new(py);
    out.set_item("n_iter", rss.len() - 1)?;
    out.set_item("converged", converged)?;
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
        let got = fit_embedding(mat, &params, seed).unwrap();
        assert_eq!(got.assignments, expected.assignments);
        assert_eq!(got.groups, expected.groups);
        assert_eq!(got.archetypes, expected.archetypes);
        assert_eq!(got.rss, expected.rss);
        assert_eq!(got.converged, expected.converged);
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
}
