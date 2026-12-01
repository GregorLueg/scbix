"""CPU SEACells on embedding-only AnnData."""

import anndata as ad
import numpy as np
import pytest

import scbix as sb


@pytest.fixture
def cells():
    rng = np.random.default_rng(19)
    embedding = rng.normal(size=(96, 4)).astype(np.float32)
    cells = ad.AnnData(shape=(len(embedding), 5))
    cells.obsm["X_pca"] = embedding
    return cells


@pytest.mark.parametrize(
    "method", ["kmknn", "exhaustive", "hnsw", "annoy", "nndescent", "ivf"]
)
def test_knn_methods(cells, method):
    assert sb.tl.seacells(cells, n_metacells=8, knn_method=method) is None
    assert cells.X is None
    labels = cells.obs["seacells"]
    info = cells.uns["seacells"]
    assert labels.dtype.name == "category"
    assert labels.notna().all()
    assert info["params"]["knn_method"] == method
    assert info["n_metacells_requested"] == 8
    assert info["n_metacells_realized"] == labels.nunique()
    assert info["n_metacells_realized"] <= 8
    np.testing.assert_array_equal(info["labels"], labels.cat.categories)
    assert len(info["archetype_obs_names"]) == labels.nunique()
    assert set(info["archetype_obs_names"]) <= set(cells.obs_names)
    assert len(set(info["archetype_obs_names"])) == labels.nunique()


def test_reproducibility_and_coercion(cells):
    pca = cells.obsm["X_pca"]
    wider = np.zeros((len(pca), 8), dtype=np.float64)
    wider[:, ::2] = pca
    cells.obsm["X_pca_harmony"] = wider[:, ::2]
    assert not cells.obsm["X_pca_harmony"].flags.c_contiguous
    sb.tl.seacells(cells, n_metacells=8, seed=9)
    sb.tl.seacells(
        cells, n_metacells=8, seed=9, use_rep="X_pca_harmony", key_added="harmony"
    )
    np.testing.assert_array_equal(cells.obs["seacells"], cells.obs["harmony"])
    for key in ["rss", "archetype_obs_names"]:
        np.testing.assert_array_equal(
            cells.uns["seacells"][key], cells.uns["harmony"][key]
        )
    assert cells.uns["seacells"]["params"]["n_neighbors"] == 15


def test_convergence_and_h5ad(cells, tmp_path):
    sb.tl.seacells(cells, n_metacells=8, max_iter=10)
    info = cells.uns["seacells"]
    assert info["n_iter"] == len(info["rss"]) - 1 == 10
    rss = info["rss"]
    expected = abs(rss[-1] - rss[-2]) < np.float32(1e-3) * rss[0]
    assert info["converged"] == expected
    assert not info["converged"]
    target = tmp_path / "seacells.h5ad"
    cells.write_h5ad(target)
    reloaded = ad.read_h5ad(target)
    assert reloaded.X is None
    assert reloaded.obs["seacells"].equals(cells.obs["seacells"])
    np.testing.assert_array_equal(reloaded.uns["seacells"]["rss"], rss)
    np.testing.assert_array_equal(
        reloaded.uns["seacells"]["archetype_obs_names"], info["archetype_obs_names"]
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_metacells": 0}, "n_metacells"),
        ({"n_metacells": 97}, "n_metacells"),
        ({"n_metacells": True}, "n_metacells"),
        ({"n_neighbors": 96}, "n_neighbors"),
        ({"n_neighbors": 0}, "n_neighbors"),
        ({"max_iter": 9}, "max_iter"),
        ({"seed": -1}, "seed"),
        ({"knn_method": "cagra"}, "knn_method"),
        ({"use_rep": "missing"}, "missing"),
        ({"key_added": "a/b"}, "key_added"),
        ({"key_added": "_index"}, "key_added"),
    ],
)
def test_invalid_parameters(cells, kwargs, message):
    with pytest.raises((TypeError, ValueError), match=message):
        sb.tl.seacells(cells, **({"n_metacells": 8} | kwargs))
    assert "seacells" not in cells.obs and "seacells" not in cells.uns


@pytest.mark.parametrize("value", [np.nan, np.inf, 0.0])
def test_invalid_embeddings(cells, value):
    cells.obsm["X_pca"][:] = value
    with pytest.raises(ValueError, match=r"finite|bandwidth"):
        sb.tl.seacells(cells, n_metacells=8)


def test_view_and_existing_output(cells):
    view = cells[:80]
    with pytest.raises(ValueError, match="view"):
        sb.tl.seacells(view, n_metacells=8)
    assert view.is_view
    cells.uns["seacells"] = "existing data"
    with pytest.raises(ValueError, match="already exists"):
        sb.tl.seacells(cells, n_metacells=8)
    assert cells.uns["seacells"] == "existing data"
    assert "seacells" not in cells.obs


def test_matches_bixverse_wheel(cells, tmp_path):
    bv = pytest.importorskip("bixverse")
    pl = pytest.importorskip("polars")
    sparse = pytest.importorskip("scipy.sparse")
    n = cells.n_obs
    store = bv.io.load_csr(
        tmp_path / "reference",
        sparse.csr_matrix(np.ones((n, 2), dtype=np.uint32)),
        pl.DataFrame({"cell_id": cells.obs_names.tolist()}),
        pl.DataFrame({"gene_id": ["g0", "g1"]}),
        qc=bv.params.MinQualityParams(min_unique_genes=0, min_lib_size=0, min_cells=0),
        verbose=False,
    )
    params = bv.params.SeacellsParams(n_sea_cells=8, k=25, knn_method="exhaustive")
    expected = bv._bixverse.seacells(
        str(store.cells_path),
        cells.obsm["X_pca"],
        None,
        None,
        store.cells_to_keep,
        None,
        bv.params.to_rust(params),
        1e5,
        42,
        0,
    )

    sb.tl.seacells(cells, n_metacells=8, n_neighbors=25, knn_method="exhaustive")
    info = cells.uns["seacells"]
    np.testing.assert_allclose(info["rss"], expected["rss"], rtol=1e-5)
    np.testing.assert_array_equal(
        info["archetype_obs_names"], cells.obs_names.take(expected["archetypes"])
    )
    for label, members in zip(info["labels"], expected["metacells"], strict=True):
        np.testing.assert_array_equal(
            np.flatnonzero(cells.obs["seacells"] == label), np.sort(members)
        )


def test_greedy_failure_leaves_anndata_untouched():
    adata = ad.AnnData(shape=(20, 0))
    adata.obsm["X_pca"] = (
        np.random.default_rng(19).normal(size=(20, 2)).astype(np.float32)
    )
    with pytest.raises(RuntimeError, match="SEACells failed internally"):
        sb.tl.seacells(adata, n_metacells=15)
    assert "seacells" not in adata.obs and "seacells" not in adata.uns
