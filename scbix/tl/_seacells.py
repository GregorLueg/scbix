"""Embedding-only CPU SEACells for AnnData."""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING

from .. import _scbix

if TYPE_CHECKING:
    from anndata import AnnData


def _integer(value: int, name: str) -> int:
    import numpy as np

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    try:
        result = index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if not 0 <= result <= min(np.iinfo(np.uintp).max, np.iinfo(np.int64).max):
        raise ValueError(f"{name} is outside the supported nonnegative integer range")
    return result


def seacells(
    adata: AnnData,
    *,
    n_metacells: int,
    use_rep: str = "X_pca",
    n_neighbors: int | None = None,
    knn_method: str | None = None,
    max_iter: int | None = None,
    seed: int = 42,
    key_added: str = "seacells",
) -> None:
    """Fit CPU SEACells on the dense embedding in `adata.obsm[use_rep]`.

    `n_metacells` is the target number of groups. The upstream defaults are
    15 non-self Euclidean neighbours, `kmknn`, and 100 outer iterations.
    Other methods are `exhaustive`, `hnsw`, `annoy`, `nndescent`, and `ivf`.
    `max_iter` must be at least the upstream minimum of 10. `seed` controls
    both the neighbour search and the fit.

    Writes categorical labels to `obs[key_added]` and diagnostics to
    `uns[key_added]`. Unoccupied groups are omitted. Iteration-limited fits
    keep their assignments and report convergence status. Views and existing
    output keys are rejected. Keep the input fixed until the call returns.
    """
    import numpy as np
    import pandas as pd

    if (
        not isinstance(key_added, str)
        or key_added in {"", ".", "_index", adata.obs.index.name}
        or "/" in key_added
        or "\0" in key_added
    ):
        raise ValueError("key_added must be a valid H5AD observation column name")
    if adata.is_view:
        raise ValueError("SEACells cannot annotate an AnnData view; pass a copy")
    if key_added in adata.obs or key_added in adata.uns:
        raise ValueError(f"key_added {key_added!r} already exists in obs or uns")
    if not isinstance(use_rep, str) or use_rep not in adata.obsm:
        raise ValueError(f"Embedding {use_rep!r} is missing from adata.obsm")
    embedding = np.asarray(adata.obsm[use_rep])
    if embedding.ndim != 2 or embedding.dtype.kind not in "fiu":
        raise ValueError("use_rep must refer to a dense two-dimensional real embedding")
    with np.errstate(over="ignore", under="ignore"):
        result = _scbix.seacells(
            embedding,
            _integer(n_metacells, "n_metacells"),
            None if n_neighbors is None else _integer(n_neighbors, "n_neighbors"),
            knn_method,
            None if max_iter is None else _integer(max_iter, "max_iter"),
            _integer(seed, "seed"),
        )

    labels = np.asarray([f"SEACell-{i}" for i in result["occupied"]], dtype=str)
    archetypes = adata.obs_names.take(result["archetypes"])
    assignments = pd.Categorical.from_codes(result["assignments"], categories=labels)
    metadata = {
        "params": {**result["params"], "use_rep": use_rep},
        "n_metacells_requested": result["params"]["n_metacells"],
        "n_metacells_realized": len(labels),
        "labels": labels,
        "archetype_obs_names": np.asarray(archetypes, dtype=str),
        "rss": result["rss"],
        "n_iter": result["n_iter"],
        "converged": result["converged"],
    }
    if key_added in adata.obs or key_added in adata.uns:
        raise ValueError(f"key_added {key_added!r} already exists in obs or uns")
    adata.obs[key_added] = assignments
    adata.uns[key_added] = metadata
