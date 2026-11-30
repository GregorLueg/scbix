"""Shared fixtures."""

import anndata as ad
import manifolds_rs as mf
import numpy as np
import pytest
from scipy import sparse


@pytest.fixture
def adata_neighbors() -> ad.AnnData:
    """300 cells shaped like ``sc.pp.pca`` + ``sc.pp.neighbors`` output.

    Scanpy is not a dependency, so the neighbour graph is faked: ``k - 1``
    distances per row in ``obsp["distances"]`` plus the ``uns["neighbors"]``
    dict, which is all the manifolds-rs wrappers read.
    """
    rng = np.random.default_rng(42)
    n = 300
    a = ad.AnnData(np.zeros((n, 3), dtype=np.float32))
    a.obsm["X_pca"] = rng.standard_normal((n, 20)).astype(np.float32)
    ind, dist = mf.knn_graph(a.obsm["X_pca"], k=14, seed=7)
    a.obsp["distances"] = sparse.csr_matrix(
        (dist.ravel(), ind.ravel(), np.arange(0, ind.size + 1, ind.shape[1])),
        shape=(n, n),
    )
    a.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "params": {"n_neighbors": 15, "method": "umap", "metric": "euclidean"},
    }
    return a
