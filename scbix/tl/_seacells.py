"""Embedding-only CPU SEACells for AnnData."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData
from beartype import beartype

from .. import _scbix
from .._validate import RepRef, _rep_key
from ._params import CONF, KnnParams, check_ranges

###########
# Globals #
###########

# bixverse's `SeacellsParams` default neighbour count.
_DEFAULT_K = 25

# name -> (low, high, low_open, high_open); `None` values are skipped.
_SEACELLS_RANGES = {
    "n_sea_cells": (1, None, False, True),
    "max_fw_iters": (1, None, False, True),
    "max_iter": (1, None, False, True),
    "min_iter": (1, None, False, True),
    "greedy_threshold": (1, None, False, True),
}


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class SeacellsParams:
    """SEACells parameters with bixverse defaults.

    Defaults match ``bixverse.params.SeacellsParams``. Configure neighbours
    through ``knn``; its ``k=None`` means 25 neighbours.

    Attributes:
        n_sea_cells: Number of metacells to fit.
        max_fw_iters: Frank-Wolfe iterations per matrix update.
        convergence_epsilon: Stop once the RSS change falls below
            ``convergence_epsilon * RSS(0)``.
        max_iter: Maximum outer iterations.
        min_iter: Minimum outer iterations.
        greedy_threshold: Above this many cells, archetypes start from a random
            selection instead of the greedy search.
        graph_building: kNN graph symmetrisation.
        pruning: Prune tiny weights during the Frank-Wolfe updates.
        pruning_threshold: Weights below this are pruned.
        n_landmarks: Use the Nystroem extension with this many landmarks to find
            archetypes. Useful for larger data.
        knn: Nearest-neighbour settings.
    """

    n_sea_cells: int
    max_fw_iters: int = 50
    convergence_epsilon: float = 0.001
    max_iter: int = 100
    min_iter: int = 10
    greedy_threshold: int = 20000
    graph_building: str = "union"
    pruning: bool = True
    pruning_threshold: float = 1e-07
    n_landmarks: int | None = None
    knn: KnnParams = field(default_factory=KnnParams)

    def __post_init__(self) -> None:
        check_ranges(self, _SEACELLS_RANGES)

    def to_rust(self) -> dict[str, Any]:
        """Return the flat parameter mapping accepted by the Rust engine."""
        params = asdict(self)
        params.update(params.pop("knn"))
        if params["k"] is None:
            params["k"] = _DEFAULT_K
        return params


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

    The embedding is borrowed when it is already C-contiguous float32: do not
    mutate it during the call.

    Args:
        adata: AnnData containing a dense embedding.
        seacells_params: Target metacell count and fit settings.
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
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    use_rep = _rep_key(use_rep)
    if use_rep not in adata.obsm:
        raise ValueError(f"Embedding {use_rep!r} is missing from adata.obsm")
    embedding = np.asarray(adata.obsm[use_rep])
    if embedding.ndim != 2 or embedding.dtype.kind not in "fiu":
        raise ValueError("use_rep must refer to a dense two-dimensional real embedding")
    embedding = np.ascontiguousarray(embedding, dtype=np.float32)

    params = seacells_params.to_rust()
    n_obs, n_dims = embedding.shape
    if n_obs < 2 or n_dims == 0:
        raise ValueError("use_rep must contain at least two cells and one component")
    if not np.isfinite(embedding).all():
        raise ValueError("use_rep must contain only finite float32 values")
    if seacells_params.n_sea_cells > n_obs:
        raise ValueError("n_sea_cells must be between 1 and n_obs")
    if not 1 <= params["k"] < n_obs:
        raise ValueError("k must be positive and smaller than n_obs")
    if seacells_params.min_iter > seacells_params.max_iter:
        raise ValueError("max_iter must be at least min_iter")
    result = _scbix.seacells(embedding, params, seed)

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
