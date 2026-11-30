"""Lazy re-exports: the sibling's own function, or an ImportError naming the extra."""

import sys

import anndata as ad
import manifolds_rs as mf
import pytest

import scbix as sb


@pytest.mark.parametrize("name", ["umap", "tsne"])
def test_reexport_is_the_manifolds_function(name: str) -> None:
    assert getattr(sb.tl, name) is getattr(mf, name)


@pytest.mark.parametrize("name", ["umap", "tsne"])
def test_missing_extra_names_it(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "manifolds_rs", None)
    with pytest.raises(ImportError, match=r"scbix\[manifolds\]"):
        getattr(sb.tl, name)


def test_unknown_attribute() -> None:
    with pytest.raises(AttributeError, match="no_such_tool"):
        sb.tl.no_such_tool  # noqa: B018


def test_umap_writes_scanpy_slots(adata_neighbors: ad.AnnData) -> None:
    assert sb.tl.umap(adata_neighbors, n_epochs=50) is None
    assert adata_neighbors.obsm["X_umap"].shape == (adata_neighbors.n_obs, 2)
    assert "params" in adata_neighbors.uns["umap"]


def test_tsne_writes_scanpy_slots(adata_neighbors: ad.AnnData) -> None:
    out = sb.tl.tsne(adata_neighbors, perplexity=10, copy=True)
    assert out is not None
    assert out.obsm["X_tsne"].shape == (out.n_obs, 2)
    assert "params" in out.uns["tsne"]
    assert "X_tsne" not in adata_neighbors.obsm
