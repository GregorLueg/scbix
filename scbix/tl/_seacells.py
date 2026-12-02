"""Embedding-only CPU SEACells for AnnData."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from anndata import AnnData
from beartype import beartype

from .. import _scbix
from .._validate import RepRef
from ._doublets import KnnParams

try:
    from anndata.acc import A
except ImportError:
    A = None


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class SeacellsParams:
    """SEACells fit settings, with the upstream CPU defaults."""

    n_sea_cells: int
    knn: KnnParams = field(default_factory=KnnParams)
    max_iter: int = 100

    def __post_init__(self) -> None:
        if isinstance(self.n_sea_cells, bool) or self.n_sea_cells < 1:
            raise ValueError("n_sea_cells must be a positive integer")
        if self.knn.k < 1:
            raise ValueError("k must be positive for SEACells")
        if self.max_iter < 10:
            raise ValueError("max_iter must be at least 10")

    def to_rust(self) -> dict[str, object]:
        """Flatten kNN settings for the upstream Rust parameter struct."""
        values = asdict(self)
        values.update(values.pop("knn"))
        return values


@beartype
def seacells(
    adata: AnnData,
    *,
    seacells_params: SeacellsParams,
    use_rep: RepRef = "X_pca",
    seed: int = 42,
    key_added: str = "seacells",
    copy: bool = False,
) -> AnnData | None:
    """Fit CPU SEACells on an embedding in `adata.obsm`.

    Args:
        adata: AnnData containing a dense embedding.
        seacells_params: Target group count and fit settings.
        use_rep: Embedding name or an AnnData `A.obsm[...]` accessor.
        seed: Seed for the neighbour search and fit.
        key_added: Output key in obs and uns. Existing outputs are replaced.
        copy: Return an annotated copy.

    Returns:
        The annotated copy when requested, otherwise None.

    Raises:
        ValueError: If the embedding or fit settings are invalid.
    """
    if (
        key_added in {"", ".", "_index", adata.obs.index.name}
        or "/" in key_added
        or "\0" in key_added
    ):
        raise ValueError("key_added must be a valid H5AD observation column name")
    if adata.is_view and not copy:
        raise ValueError("SEACells cannot annotate an AnnData view; use copy=True")
    if isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(use_rep, str):
        if A is None or use_rep.k is None or use_rep != A.obsm[use_rep.k]:
            raise ValueError("use_rep must be an obsm accessor")
        use_rep = use_rep.k
    if use_rep not in adata.obsm:
        raise ValueError(f"Embedding {use_rep!r} is missing from adata.obsm")
    embedding = np.asarray(adata.obsm[use_rep])
    if embedding.ndim != 2 or embedding.dtype.kind not in "fiu":
        raise ValueError("use_rep must refer to a dense two-dimensional real embedding")
    params = seacells_params.to_rust()
    with np.errstate(over="ignore", under="ignore"):
        result = _scbix.seacells(embedding.astype(np.float32, copy=False), params, seed)

    labels = np.asarray([f"SEACell-{i}" for i in result["occupied"]], dtype=str)
    target = adata.copy() if copy else adata
    target.obs[key_added] = pd.Categorical.from_codes(
        result["assignments"], categories=labels
    )
    target.uns[key_added] = {
        "params": {**params, "use_rep": use_rep, "seed": seed},
        "n_metacells_requested": seacells_params.n_sea_cells,
        "n_metacells_realized": len(labels),
        "labels": labels,
        "archetype_obs_names": np.asarray(
            adata.obs_names.take(result["archetypes"]), dtype=str
        ),
        "rss": result["rss"],
        "n_iter": result["n_iter"],
        "converged": result["converged"],
    }
    return target if copy else None
