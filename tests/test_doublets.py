"""scDblFinder validation, AnnData output, and Bixverse parity fixtures."""

from dataclasses import asdict

import pytest

from scbix._validate import _counts
from scbix.tl import ScdblfinderParams, scdblfinder
from scbix.tl._doublets import _write_result


def test_parameter_defaults_and_conversion():
    params = ScdblfinderParams()
    rust = params.to_rust()

    assert rust["n_genes"] == 1352
    assert rust["heterotypic_bias"] == 1.0
    assert rust["mean_center"] is True
    assert rust["normalise_variance"] is False
    assert rust["target_size"] == 1_000_000.0
    assert rust["svd_solver"] == "randomised"
    assert rust["e_means_epochs"] is None


def test_parameter_defaults_match_bixverse():
    bixverse_params = pytest.importorskip("bixverse.params")

    assert ScdblfinderParams().to_rust() == asdict(bixverse_params.ScdblfinderParams())


def test_fast_cluster_centroid_default():
    params = ScdblfinderParams(fast_cluster=True)

    assert params.to_rust(n_cells=100)["n_centroids"] == 40
    assert params.to_rust()["n_centroids"] is None


def test_streaming_matches_bixverse_threshold():
    from scbix.tl._doublets import _resolve_streaming

    assert _resolve_streaming(100_000, None) is False
    assert _resolve_streaming(100_001, None) is True
    assert _resolve_streaming(10, True) is True


@pytest.mark.parametrize(
    "kwargs", [{"heterotypic_bias": 1.1}, {"n_genes": 0}, {"knn_method": "bad"}]
)
def test_parameter_ranges(kwargs):
    with pytest.raises((TypeError, ValueError)):
        ScdblfinderParams(**kwargs)


def test_sparse_counts_validation_preserves_canonical_csr(scdblfinder_adata):
    np = pytest.importorskip("numpy")
    source = scdblfinder_adata.layers["counts"]

    matrix, genes = _counts(scdblfinder_adata, "counts")

    assert matrix.format == "csr"
    assert genes[0] == "gene_0"
    for buffer in ("data", "indices", "indptr"):
        assert np.shares_memory(getattr(matrix, buffer), getattr(source, buffer))


@pytest.mark.parametrize(
    ("dtype", "counts", "expected"),
    [
        ("uint16", [40_000, 40_000, 5], 80_000),
        ("int32", [2, 3, 5], 5),
        ("uint32", [2**32 - 1, 0, 5], 2**32 - 1),
        ("uint32", [2**32 - 1, 1, 5], "fit in uint32"),
        ("float64", [-1, 3, 5], "non-negative integer"),
        ("float64", [0.5, 0.5, 5], "non-negative integer"),
    ],
)
@pytest.mark.parametrize("format", ["csr", "csc"])
def test_duplicate_counts_are_checked_without_mutating_input(
    dtype, counts, expected, format
):
    np = pytest.importorskip("numpy")
    ad = pytest.importorskip("anndata")
    sparse = pytest.importorskip("scipy.sparse")
    source = getattr(sparse, f"{format}_matrix")(
        (np.array(counts, dtype=dtype), [1, 1, 0], [0, 3, 3]), shape=(2, 2)
    )
    before = [buffer.copy() for buffer in (source.data, source.indices, source.indptr)]
    adata = ad.AnnData(X=source)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            _counts(adata, None)
    else:
        matrix, _ = _counts(adata, None)
        assert matrix.has_canonical_format
        assert matrix.data.tolist() == [5, expected]

    assert adata.X is source
    assert not source.has_canonical_format
    for buffer, original in zip(
        (source.data, source.indices, source.indptr), before, strict=True
    ):
        np.testing.assert_array_equal(buffer, original)


def test_dense_counts_are_converted_without_changing_input(scdblfinder_adata):
    np = pytest.importorskip("numpy")
    dense = scdblfinder_adata.copy()
    original = dense.layers["counts"].toarray()
    dense.layers["counts"] = original

    matrix, _ = _counts(dense, "counts")

    assert matrix.format == "csr"
    np.testing.assert_array_equal(dense.layers["counts"], original)


def test_missing_layer_reports_available_layers(scdblfinder_adata):
    with pytest.raises(ValueError, match="available layers: counts"):
        _counts(scdblfinder_adata, "missing")


def test_x_and_named_raw_layer(scdblfinder_adata):
    adata = scdblfinder_adata
    adata.raw = adata
    with pytest.raises(ValueError, match="available layers"):
        _counts(adata, "raw")
    adata.layers["raw"] = adata.X
    assert (_counts(adata, None)[0] != _counts(adata, "raw")[0]).nnz == 0


@pytest.mark.parametrize("copy", [False, True])
def test_grouping_order_and_copy(scdblfinder_adata, monkeypatch, copy):
    np = pytest.importorskip("numpy")
    from scbix import _scbix

    adata = scdblfinder_adata
    adata.obs["batch"] = ["b", "a"] * 64
    counts = adata.layers["counts"].tolil()
    counts[:, 0] = np.arange(1, 129).reshape(-1, 1)
    adata.layers["counts"] = counts.tocsr()
    sizes = []

    def native(matrix, params, features, seed, streaming, verbose):
        values = matrix[:, 0].toarray().ravel()
        sizes.append((len(values), params["n_centroids"], seed, verbose))
        return dict(
            predicted_doublets=values % 2 == 0,
            doublet_scores=values,
            cxds_scores=values,
            weighted=values,
            cluster_labels=np.zeros(len(values), dtype=int),
            threshold=float(values[0]),
            detected_doublet_rate=0.0,
            selected_genes=[0],
            feature_names=["first"],
            feature_mat=values[:, None],
        )

    monkeypatch.setattr(_scbix, "scdblfinder", native, raising=False)
    with pytest.warns(UserWarning, match="fewer than 500"):
        output = scdblfinder(
            adata,
            group_by="batch",
            copy=copy,
            return_features=True,
            scdblfinder_params=ScdblfinderParams(fast_cluster=True),
        )
    target = output if copy else adata
    assert (output is None) == (not copy)
    assert ("scDblFinder" in adata.obs) == (not copy)
    assert sizes == [(64, 32, 42, 0)] * 2
    np.testing.assert_array_equal(target.obs["scDblFinder_score"], np.arange(1, 129))
    assert target.obs["scDblFinder_cluster"].tolist() == ["b_0", "a_0"] * 64
    np.testing.assert_array_equal(
        target.obsm["scDblFinder_features"][:, 0], np.arange(1, 129)
    )
    assert target.uns["scDblFinder"]["threshold"] == {"a": 2.0, "b": 1.0}


def test_group_validation(scdblfinder_adata):
    adata = scdblfinder_adata
    with pytest.raises(ValueError, match="missing from"):
        scdblfinder(adata, group_by="missing")
    adata.obs["batch"] = [None] + ["b"] * 127
    with pytest.raises(ValueError, match="missing values"):
        scdblfinder(adata, group_by="batch")
    adata.obs["batch"] = ["a"] + ["b"] * 127
    with pytest.raises(ValueError, match="fewer than 50"):
        scdblfinder(adata, group_by="batch")


@pytest.mark.parametrize("bad_count", [-1, 0.5, float("nan"), float("inf")])
def test_counts_validation_rejects_non_counts(scdblfinder_adata, bad_count):
    pytest.importorskip("numpy")
    invalid = scdblfinder_adata.copy()
    matrix = invalid.layers["counts"].toarray().astype(float)
    matrix[0, 0] = bad_count
    invalid.layers["counts"] = matrix

    with pytest.raises(ValueError, match="non-negative integer counts"):
        _counts(invalid, "counts")


def test_write_result_uses_obs_and_uns_conventions(scdblfinder_adata):
    np = pytest.importorskip("numpy")
    n_obs = scdblfinder_adata.n_obs
    result = {
        "predicted_doublets": np.zeros(n_obs, dtype=bool),
        "doublet_scores": np.linspace(0.0, 1.0, n_obs),
        "cxds_scores": np.zeros(n_obs),
        "weighted": np.ones(n_obs),
        "threshold": 0.5,
        "cluster_labels": np.zeros(n_obs, dtype=np.uint32),
        "detected_doublet_rate": 0.0,
        "selected_genes": np.asarray([0, 2], dtype=np.uint32),
        "feature_names": ["feature_0"],
        "feature_mat": np.ones((n_obs, 1), dtype=np.float32),
    }

    _write_result(
        scdblfinder_adata,
        result,
        genes=tuple(scdblfinder_adata.var_names),
        params=ScdblfinderParams(),
        layer="counts",
        key_added="scDblFinder",
        seed=42,
        return_features=True,
    )

    assert "scDblFinder" in scdblfinder_adata.obs
    assert "scDblFinder_score" in scdblfinder_adata.obs
    assert "scDblFinder_cxds" in scdblfinder_adata.obs
    assert "scDblFinder_weighted" in scdblfinder_adata.obs
    assert "scDblFinder_cluster" in scdblfinder_adata.obs
    assert scdblfinder_adata.uns["scDblFinder"]["selected_genes"] == [
        "gene_0",
        "gene_2",
    ]
    assert scdblfinder_adata.uns["scDblFinder"]["seed"] == 42
    assert scdblfinder_adata.obsm["scDblFinder_features"].shape == (n_obs, 1)


@pytest.mark.native
def test_scdblfinder_functional(scdblfinder_adata):
    from scbix import _scbix

    if not hasattr(_scbix, "scdblfinder"):
        pytest.skip("await the shared borrowed sparse reader and native binding")

    result = scdblfinder(scdblfinder_adata, layer="counts", verbose=False)
    assert result is None
    assert "scDblFinder" in scdblfinder_adata.obs
    assert "scDblFinder" in scdblfinder_adata.uns


@pytest.mark.native
@pytest.mark.parametrize(
    "streaming, use_defaults", [(False, False), (True, False), (None, True)]
)
def test_scdblfinder_matches_bixverse(
    scdblfinder_adata, tmp_path, streaming, use_defaults
):
    bv = pytest.importorskip("bixverse")
    pl = pytest.importorskip("polars")
    np = pytest.importorskip("numpy")
    sparse = pytest.importorskip("scipy.sparse")
    from bixverse.params import MinQualityParams
    from bixverse.params import ScdblfinderParams as BixverseParams

    from scbix import _scbix

    if not hasattr(_scbix, "scdblfinder"):
        pytest.skip("await the shared borrowed sparse reader and native binding")

    adata = scdblfinder_adata.copy()
    counts = sparse.csr_matrix(adata.layers["counts"])
    obs = pl.DataFrame(
        {
            "cell_id": adata.obs_names.to_list(),
            "batch": adata.obs["batch"].to_list(),
        }
    )
    var = pl.DataFrame(
        {
            "gene_id": adata.var_names.to_list(),
            "gene_symbol": adata.var["gene_symbol"].to_list(),
        }
    )
    # Bixverse's API requires its own store; scbix continues to receive AnnData.
    reference_store = bv.io.load_csr(
        tmp_path / "bixverse-reference",
        counts,
        obs,
        var,
        qc=MinQualityParams(min_unique_genes=0, min_lib_size=0, min_cells=0),
        verbose=False,
    )
    params = None
    if not use_defaults:
        params = ScdblfinderParams(
            n_genes=48,
            no_pcs=12,
            include_pcs=8,
            n_iterations=2,
            gbm_n_trees=20,
            min_samples_leaf=5,
            cv_folds=3,
        )
    reference = bv.doublets.scdblfinder(
        reference_store,
        scdblfinder_params=BixverseParams(**params.to_rust()) if params else None,
        return_features=True,
        seed=17,
        streaming=streaming,
        verbose=False,
    )

    result = scdblfinder(
        adata,
        layer="counts",
        scdblfinder_params=params,
        return_features=True,
        seed=17,
        streaming=streaming,
        verbose=False,
    )

    assert result is None
    np.testing.assert_array_equal(
        adata.obs["scDblFinder"], reference.predicted_doublets
    )
    np.testing.assert_allclose(adata.obs["scDblFinder_score"], reference.doublet_score)
    np.testing.assert_allclose(adata.obs["scDblFinder_cxds"], reference.cxds_scores)
    np.testing.assert_allclose(adata.obs["scDblFinder_weighted"], reference.weighted)
    np.testing.assert_array_equal(
        adata.obs["scDblFinder_cluster"], reference.cluster_labels
    )
    assert adata.uns["scDblFinder"]["threshold"] == pytest.approx(reference.threshold)
    features = reference.features.drop("cell_id")
    assert adata.uns["scDblFinder"]["feature_names"] == features.columns
    assert adata.uns["scDblFinder"]["detected_doublet_rate"] == pytest.approx(
        reference.detected_doublet_rate
    )
    np.testing.assert_allclose(
        adata.obsm["scDblFinder_features"],
        features.to_numpy(),
    )


@pytest.mark.native
@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "int32", "int64", "uint16", "uint32"]
)
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
def test_native_csr_dtypes(scdblfinder_adata, dtype, index_dtype):
    from scbix import _scbix

    counts = scdblfinder_adata.layers["counts"].astype(dtype)
    counts.indices = counts.indices.astype(index_dtype)
    counts.indptr = counts.indptr.astype(index_dtype)
    params = ScdblfinderParams(
        n_genes=30,
        no_pcs=8,
        include_pcs=5,
        n_iterations=1,
        gbm_n_trees=10,
    ).to_rust()
    result = _scbix.scdblfinder(counts, params, False, 42, False, 0)
    assert len(result["predicted_doublets"]) == scdblfinder_adata.n_obs


@pytest.mark.native
def test_native_grouped_matches_independent_calls(scdblfinder_adata):
    np = pytest.importorskip("numpy")
    adata = scdblfinder_adata
    adata.obs["batch"] = ["b", "a"] * 64
    params = ScdblfinderParams(
        n_genes=30,
        no_pcs=8,
        include_pcs=5,
        n_iterations=1,
        gbm_n_trees=10,
        manual_threshold=0.3,
    )
    kwargs = dict(
        scdblfinder_params=params,
        manual_threshold=None,
        n_genes=24,
        streaming=True,
        copy=True,
        verbose=False,
    )
    with pytest.warns(UserWarning, match="fewer than 500"):
        grouped = scdblfinder(adata, group_by="batch", **kwargs)
    for group in ("a", "b"):
        mask = adata.obs["batch"] == group
        independent = scdblfinder(adata[mask], **kwargs)
        np.testing.assert_array_equal(
            grouped.obs.loc[mask, "scDblFinder_score"],
            independent.obs["scDblFinder_score"],
        )
        resolved = grouped.uns["scDblFinder"]["params"][group]
        assert resolved["n_genes"] == 24
        assert resolved["manual_threshold"] is None
        assert resolved["no_pcs"] == 8
        assert resolved["gbm_n_trees"] == 10
