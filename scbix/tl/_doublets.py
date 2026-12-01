"""AnnData-facing scDblFinder API and result mapping."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from anndata import AnnData
from beartype import BeartypeConf, beartype

from .. import _scbix
from .._validate import _counts

_CONF = BeartypeConf(is_pep484_tower=True)

_DOUBLET_RANGES = {
    "n_genes": (1, None, False, True),
    "doublet_ratio": (0, None, True, True),
    "heterotypic_bias": (0, 1, False, False),
    "cluster_resolution": (0, None, True, True),
    "cluster_iters": (1, None, False, True),
    "n_iterations": (1, None, False, True),
    "gbm_n_trees": (1, None, False, True),
    "max_depth": (1, None, False, True),
    "learning_rate": (0, None, True, True),
    "min_samples_leaf": (1, None, False, True),
    "subsample_rate": (0, 1, True, False),
    "cv_folds": (2, None, False, True),
    "cv_early_stop": (1, None, False, True),
    "se_fraction": (0, None, False, True),
    "expected_doublet_rate": (0, 1, True, False),
    "manual_threshold": (0, None, False, True),
    "target_size": (0, None, False, True),
    "no_pcs": (1, None, False, True),
    "e_means_epochs": (0, None, True, True),
}


_KNN_RANGES = {
    "k": (0, None, False, True),
    "n_trees": (1, None, False, True),
    "search_budget": (1, None, False, True),
    "delta": (0, 1, False, False),
    "diversify_prob": (0, 1, False, False),
    "ef_budget": (1, None, False, True),
    "m": (1, None, False, True),
    "ef_construction": (1, None, False, True),
    "ef_search": (1, None, False, True),
    "n_list": (1, None, False, True),
    "n_probe": (1, None, False, True),
}


def _check_ranges(params, ranges) -> None:
    for name, (low, high, low_open, high_open) in ranges.items():
        value = getattr(params, name)
        if value is None:
            continue
        low_ok = value > low if low_open else value >= low
        high_ok = high is None or (value < high if high_open else value <= high)
        if not (math.isfinite(value) and low_ok and high_ok):
            raise ValueError(f"{name}={value} is outside its allowed range")


@beartype(conf=_CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class KnnParams:
    """Nearest-neighbor settings. scDblFinder uses k=0 for automatic selection."""

    k: int = 15
    knn_method: Literal["kmknn", "hnsw", "annoy", "nndescent", "ivf", "exhaustive"] = (
        "kmknn"
    )
    ann_dist: Literal["euclidean", "cosine"] = "euclidean"
    n_trees: int = 50
    search_budget: int | None = None
    delta: float = 0.001
    diversify_prob: float = 0.0
    ef_budget: int | None = None
    m: int = 16
    ef_construction: int = 200
    ef_search: int = 100
    n_list: int | None = None
    n_probe: int | None = None

    def __post_init__(self) -> None:
        _check_ranges(self, _KNN_RANGES)


@beartype(conf=_CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class ScdblfinderParams:
    """scDblFinder parameters with Bixverse Python defaults.

    Defaults match ``bixverse.params.ScdblfinderParams``. Configure neighbors
    through ``knn``.
    """

    n_genes: int = 1352
    doublet_ratio: float = 1.0
    heterotypic_bias: float = 1.0
    cluster_resolution: float = 1.0
    cluster_iters: int = 10
    fast_cluster: bool = False
    n_iterations: int = 3
    gbm_n_trees: int = 200
    max_depth: int = 4
    learning_rate: float = 0.3
    min_samples_leaf: int = 20
    subsample_rate: float = 0.75
    cv_folds: int = 5
    cv_early_stop: int = 2
    se_fraction: float = 1.0
    include_pcs: int = 19
    expected_doublet_rate: float | None = None
    cxds_genes: int | None = None
    manual_threshold: float | None = None
    log_transform: bool = True
    mean_center: bool = True
    normalise_variance: bool = False
    target_size: float = 1_000_000.0
    no_pcs: int = 30
    svd_solver: Literal["randomised", "auto", "covariance", "exact"] = "randomised"
    knn: KnnParams = field(default_factory=lambda: KnnParams(k=0))
    km_type: Literal["emeans", "standard", "minibatch"] = "emeans"
    e_means_epochs: float | None = None
    n_centroids: int | None = None
    k_means_iter: int = 100
    batch_size: int = 4098

    def __post_init__(self) -> None:
        _check_ranges(self, _DOUBLET_RANGES)

    def to_rust(self, *, n_cells: int | None = None) -> dict[str, object]:
        """Return the flat parameter mapping accepted by the Rust engine."""
        params = asdict(self)
        params.update(params.pop("knn"))
        if self.fast_cluster and self.n_centroids is None and n_cells is not None:
            if isinstance(n_cells, bool) or not isinstance(n_cells, int) or n_cells < 1:
                raise ValueError("n_cells must be a positive integer")
            params["n_centroids"] = int(math.sqrt(n_cells) * 4.0)
        return params


_OBS_FIELDS = {
    "predicted_doublets": "",
    "doublet_scores": "_score",
    "cxds_scores": "_cxds",
    "weighted": "_weighted",
    "cluster_labels": "_cluster",
}


def _write_result(
    adata: AnnData,
    result: Mapping[str, Any],
    *,
    genes: tuple[str, ...],
    params: ScdblfinderParams,
    layer: str | None,
    key_added: str,
    seed: int,
    return_features: bool = False,
    grouped: dict[str, Any] | None = None,
) -> None:
    """Write cell-aligned Bixverse results into AnnData."""
    n_obs = adata.n_obs
    columns = {
        f"{key_added}{suffix}": np.asarray(result[name])
        for name, suffix in _OBS_FIELDS.items()
    }
    for column, values in columns.items():
        if values.shape != (n_obs,):
            raise ValueError(f"{column!r} must contain one value per cell")

    summary = grouped
    if summary is None:
        summary = {
            "threshold": float(result["threshold"]),
            "detected_doublet_rate": float(result["detected_doublet_rate"]),
            "selected_genes": [genes[i] for i in result["selected_genes"]],
        }

    feature_names = feature_mat = None
    if return_features:
        feature_names = list(result["feature_names"])
        feature_mat = np.asarray(result["feature_mat"])
        if feature_mat.shape != (n_obs, len(feature_names)):
            raise ValueError("feature_mat shape does not match cells and feature_names")

    for column, values in columns.items():
        adata.obs[column] = values
    feature_key = f"{key_added}_features"
    adata.uns[key_added] = {
        "params": params.to_rust(n_cells=n_obs),
        "layer": layer,
        "seed": seed,
        "return_features": return_features,
        "feature_names": feature_names,
        **summary,
    }
    if feature_mat is not None:
        adata.obsm[feature_key] = feature_mat
    elif feature_key in adata.obsm:
        del adata.obsm[feature_key]


def scdblfinder(
    adata: AnnData,
    *,
    layer: str | None = "counts",
    key_added: str = "scDblFinder",
    copy: bool = False,
    scdblfinder_params: ScdblfinderParams | None = None,
    return_features: bool = False,
    group_by: str | None = None,
    seed: int = 42,
    verbose: bool | int = True,
) -> AnnData | None:
    """Call doublets on an AnnData count matrix using Bixverse scDblFinder.

    Keep the input stable while scbix validates and snapshots the count buffers.

    Args:
        adata: In-memory AnnData with raw integer counts.
        layer: Named layer, or ``None`` for ``adata.X``.
        key_added: Prefix for the observation columns and uns entry.
        copy: Return a modified copy instead of mutating ``adata``.
        scdblfinder_params: Parameters matching
            ``bixverse.params.ScdblfinderParams``. ``None`` uses its defaults.
        return_features: Store classifier features in ``obsm``.
        group_by: Observation column defining independent sample runs.
        seed: Random seed.
        verbose: ``False``/``0`` for silent, ``True``/``1`` for progress, or ``2``
            for detailed progress.

    Returns:
        ``None`` when ``copy=False``; otherwise the modified AnnData copy.

    Raises:
        TypeError: If inputs or parameters have the wrong types.
        ValueError: If the selected matrix does not contain raw integer counts.

    On completion, ``obs[key_added]`` stores calls; score, CXDS, weighted score,
    and cluster labels use ``_score``, ``_cxds``, ``_weighted``, and ``_cluster``
    suffixes. ``uns[key_added]`` stores parameters and run metadata. Requested
    features are stored in ``obsm[f"{key_added}_features"]``.
    """
    if scdblfinder_params is not None and not isinstance(
        scdblfinder_params, ScdblfinderParams
    ):
        raise TypeError("scdblfinder_params must be a ScdblfinderParams instance")
    if not isinstance(key_added, str) or not key_added:
        raise ValueError("key_added must be a non-empty string")
    for name, value in (
        ("copy", copy),
        ("return_features", return_features),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be bool")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(verbose, (bool, int)) or not 0 <= verbose <= 2:
        raise ValueError("verbose must be False/0, True/1, or 2")

    params = scdblfinder_params or ScdblfinderParams()
    matrix, genes = _counts(adata, layer)
    groups = _group_rows(adata, group_by) if group_by is not None else None

    def run(counts, level):
        n_cells = counts.shape[0]
        return _scbix.scdblfinder(
            counts,
            params.to_rust(n_cells=n_cells),
            return_features,
            seed,
            level,
        )

    grouped = None
    if groups is None:
        result = run(matrix, int(verbose))
    else:
        result, grouped = _combine_groups(
            groups,
            {
                name: run(matrix[rows], max(0, verbose - 1))
                for name, rows in groups.items()
            },
            genes,
            return_features,
        )
        grouped.update(
            group_by=group_by,
            params={g: params.to_rust(n_cells=len(rows)) for g, rows in groups.items()},
        )

    target = adata.copy() if copy else adata
    _write_result(
        target,
        result,
        genes=genes,
        params=params,
        layer=layer,
        key_added=key_added,
        seed=seed,
        return_features=return_features,
        grouped=grouped,
    )
    return target if copy else None


def _group_rows(adata: AnnData, group_by: str) -> dict[str, Any]:
    if not isinstance(group_by, str) or group_by not in adata.obs:
        raise ValueError(f"group_by column {group_by!r} is missing from adata.obs")
    column = adata.obs[group_by]
    if column.isna().any():
        raise ValueError(f"group_by column {group_by!r} contains missing values")
    labels = column.astype(str).to_numpy()
    order = np.argsort(labels, kind="stable")
    names, starts = np.unique(labels[order], return_index=True)
    groups = dict(zip(names.tolist(), np.split(order, starts[1:]), strict=True))
    for name, rows in groups.items():
        if len(rows) < 50:
            raise ValueError(f"Group {name!r} has fewer than 50 cells")
    for name, rows in groups.items():
        if len(rows) < 500:
            warnings.warn(f"Group {name!r} has fewer than 500 cells", stacklevel=3)
    return groups


def _combine_groups(groups, results, genes, return_features):
    first = next(iter(results.values()))
    n_obs = sum(len(rows) for rows in groups.values())
    combined = {}
    for key in _OBS_FIELDS:
        clusters = key == "cluster_labels"
        values = np.empty(n_obs, dtype=object if clusters else first[key].dtype)
        for group, rows in groups.items():
            vector = np.asarray(results[group][key])
            if vector.shape != rows.shape:
                raise ValueError(f"Group {group!r} has invalid {key} length")
            values[rows] = (
                [f"{group}_{label}" for label in vector] if clusters else vector
            )
        combined[key] = values.astype(str) if clusters else values

    metadata: dict[str, Any] = {
        key: {g: float(r[key]) for g, r in results.items()}
        for key in ("threshold", "detected_doublet_rate")
    }
    metadata["selected_genes"] = {
        g: [genes[i] for i in r["selected_genes"]] for g, r in results.items()
    }
    if return_features:
        names = first["feature_names"]
        features = np.empty((n_obs, len(names)), dtype=first["feature_mat"].dtype)
        for group, rows in groups.items():
            result = results[group]
            matrix = np.asarray(result["feature_mat"])
            if result["feature_names"] != names or matrix.shape != (
                len(rows),
                len(names),
            ):
                raise ValueError(
                    f"Group {group!r} has incompatible classifier features"
                )
            features[rows] = matrix
        combined.update(feature_names=names, feature_mat=features)
    return combined, metadata
