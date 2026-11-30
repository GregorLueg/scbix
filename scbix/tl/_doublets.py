"""AnnData-facing scDblFinder API and result mapping."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

from .. import _scbix
from .._validate import _counts

if TYPE_CHECKING:
    from anndata import AnnData


class _Unset(Enum):
    VALUE = "unset"


_INTEGER_FIELDS = (
    "n_genes",
    "cluster_iters",
    "n_iterations",
    "gbm_n_trees",
    "max_depth",
    "min_samples_leaf",
    "cv_folds",
    "cv_early_stop",
    "include_pcs",
    "no_pcs",
    "k",
    "n_trees",
    "m",
    "ef_construction",
    "ef_search",
    "k_means_iter",
    "batch_size",
    "cxds_genes",
    "search_budget",
    "ef_budget",
    "n_list",
    "n_probe",
    "n_centroids",
)
_FLOAT_FIELDS = (
    "doublet_ratio",
    "heterotypic_bias",
    "cluster_resolution",
    "learning_rate",
    "subsample_rate",
    "se_fraction",
    "expected_doublet_rate",
    "manual_threshold",
    "target_size",
    "delta",
    "diversify_prob",
    "e_means_epochs",
)
_RANGES = {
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
    "e_means_epochs": (0, None, True, True),
}


@dataclass(frozen=True, kw_only=True, slots=True)
class ScdblfinderParams:
    """scDblFinder parameters with Bixverse Python defaults.

    Field names and defaults match ``bixverse.params.ScdblfinderParams``.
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
    k: int = 0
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
    km_type: Literal["emeans", "standard", "minibatch"] = "emeans"
    e_means_epochs: float | None = None
    n_centroids: int | None = None
    k_means_iter: int = 100
    batch_size: int = 4098

    def __post_init__(self) -> None:
        optional = {
            "cxds_genes",
            "search_budget",
            "ef_budget",
            "n_list",
            "n_probe",
            "n_centroids",
            "expected_doublet_rate",
            "manual_threshold",
            "e_means_epochs",
        }
        for name in (*_INTEGER_FIELDS, *_FLOAT_FIELDS):
            if getattr(self, name) is None and name not in optional:
                raise TypeError(f"{name} cannot be None")
        for name in _INTEGER_FIELDS:
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                raise TypeError(f"{name} must be an integer")
        for name in _FLOAT_FIELDS:
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                raise TypeError(f"{name} must be numeric")
        for name in (
            "fast_cluster",
            "log_transform",
            "mean_center",
            "normalise_variance",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")

        choices = {
            "svd_solver": ("randomised", "auto", "covariance", "exact"),
            "knn_method": ("kmknn", "hnsw", "annoy", "nndescent", "ivf", "exhaustive"),
            "ann_dist": ("euclidean", "cosine"),
            "km_type": ("emeans", "standard", "minibatch"),
        }
        for name, allowed in choices.items():
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string")
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")

        for name, (low, high, low_open, high_open) in _RANGES.items():
            value = getattr(self, name)
            if value is None:
                continue
            below = low is not None and (value <= low if low_open else value < low)
            above = high is not None and (value >= high if high_open else value > high)
            if below or above:
                left = "(" if low_open else "["
                right = ")" if high_open else "]"
                low_text = "" if low is None else low
                high_text = "" if high is None else high
                raise ValueError(
                    f"{name}={value} is outside {left}{low_text}, {high_text}{right}"
                )

    def to_rust(self, *, n_cells: int | None = None) -> dict[str, object]:
        """Return the flat parameter mapping accepted by the Rust engine."""
        params = asdict(self)
        if self.fast_cluster and self.n_centroids is None and n_cells is not None:
            if isinstance(n_cells, bool) or not isinstance(n_cells, int) or n_cells < 1:
                raise ValueError("n_cells must be a positive integer")
            params["n_centroids"] = int(math.sqrt(n_cells) * 4.0)
        return params


def _resolve_streaming(n_cells: int, streaming: bool | None) -> bool:
    """Match Bixverse's automatic gene-streaming threshold."""
    return n_cells > 100_000 if streaming is None else streaming


def _write_result(
    adata: AnnData,
    result: Mapping[str, Any],
    *,
    genes: tuple[str, ...],
    params: ScdblfinderParams,
    layer: str | None,
    key_added: str,
    seed: int,
    streaming: bool = False,
    return_features: bool = False,
    grouped: dict[str, Any] | None = None,
) -> None:
    """Write a validated Bixverse-shaped result into AnnData."""
    import numpy as np

    if not isinstance(key_added, str) or not key_added:
        raise ValueError("key_added must be a non-empty string")
    n_obs = adata.n_obs

    def vector(name: str) -> Any:
        value = np.asarray(result[name])
        if value.ndim != 1 or value.shape[0] != n_obs:
            raise ValueError(f"result[{name!r}] must contain one value per cell")
        return value

    calls = vector("predicted_doublets")
    scores = vector("doublet_scores")
    cxds = vector("cxds_scores")
    weighted = vector("weighted")
    clusters = vector("cluster_labels")
    if calls.dtype.kind != "b":
        raise TypeError("predicted_doublets must be boolean")
    if any(values.dtype.kind not in "iuf" for values in (scores, cxds, weighted)):
        raise TypeError("scDblFinder score vectors must be numeric")
    if any(not np.all(np.isfinite(values)) for values in (scores, cxds, weighted)):
        raise ValueError("scDblFinder score vectors must be finite")
    if grouped is None and clusters.dtype.kind not in "iu":
        raise TypeError("cluster_labels must contain integers")

    if grouped is None:
        selected = np.asarray(result["selected_genes"])
        if selected.ndim != 1 or selected.dtype.kind not in "iu":
            raise TypeError("selected_genes must be a 1-D integer vector")
        if selected.size and (
            int(selected.min()) < 0 or int(selected.max()) >= len(genes)
        ):
            raise ValueError(
                "selected_genes contains an index outside the AnnData var axis"
            )
        threshold = float(result["threshold"])
        detected_rate = float(result["detected_doublet_rate"])
        if not math.isfinite(threshold) or not math.isfinite(detected_rate):
            raise ValueError("threshold and detected_doublet_rate must be finite")
        if not 0 <= detected_rate <= 1:
            raise ValueError("detected_doublet_rate must be between 0 and 1")

        summary = {
            "threshold": threshold,
            "detected_doublet_rate": detected_rate,
            "selected_genes": [genes[int(index)] for index in selected],
        }
    else:
        summary = grouped

    feature_names = result.get("feature_names")
    feature_mat = result.get("feature_mat")
    if return_features:
        if feature_names is None or feature_mat is None:
            raise ValueError(
                "native result did not include requested classifier features"
            )
        feature_names = list(feature_names)
        feature_mat = np.asarray(feature_mat)
        if feature_mat.shape != (n_obs, len(feature_names)):
            raise ValueError("feature_mat shape does not match cells and feature_names")
        if any(not isinstance(name, str) for name in feature_names):
            raise TypeError("feature_names must contain strings")
        if feature_mat.dtype.kind not in "iuf" or not np.all(np.isfinite(feature_mat)):
            raise ValueError("feature_mat must contain finite numeric values")
    elif feature_names is not None or feature_mat is not None:
        raise ValueError(
            "native result included classifier features when not requested"
        )

    feature_key = f"{key_added}_features"
    adata.obs[key_added] = calls
    adata.obs[f"{key_added}_score"] = scores
    adata.obs[f"{key_added}_cxds"] = cxds
    adata.obs[f"{key_added}_weighted"] = weighted
    adata.obs[f"{key_added}_cluster"] = clusters
    adata.uns[key_added] = {
        "params": params.to_rust(n_cells=n_obs),
        "layer": layer,
        "seed": seed,
        "streaming": streaming,
        "return_features": return_features,
        "feature_names": feature_names,
        **summary,
    }
    if return_features:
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
    expected_doublet_rate: float | _Unset | None = _Unset.VALUE,
    manual_threshold: float | _Unset | None = _Unset.VALUE,
    n_genes: int | _Unset = _Unset.VALUE,
    doublet_ratio: float | _Unset = _Unset.VALUE,
    heterotypic_bias: float | _Unset = _Unset.VALUE,
    fast_cluster: bool | _Unset = _Unset.VALUE,
    cluster_resolution: float | _Unset = _Unset.VALUE,
    n_iterations: int | _Unset = _Unset.VALUE,
    no_pcs: int | _Unset = _Unset.VALUE,
    knn_method: str | _Unset = _Unset.VALUE,
    k: int | _Unset = _Unset.VALUE,
    return_features: bool = False,
    group_by: str | None = None,
    streaming: bool | None = None,
    seed: int = 42,
    verbose: bool | int = True,
) -> AnnData | None:
    """Call doublets on an AnnData count matrix using Bixverse scDblFinder.

    Explicit algorithm keywords override the matching configuration fields.
    Do not mutate the underlying sparse buffers, including through aliases or
    from other threads, while native execution is in progress.

    Args:
        adata: In-memory AnnData with raw integer counts.
        layer: Named layer, or ``None`` for ``adata.X``.
        key_added: Prefix for the observation columns and uns entry.
        copy: Return a modified copy instead of mutating ``adata``.
        scdblfinder_params: Parameters matching
            ``bixverse.params.ScdblfinderParams``. ``None`` uses its defaults.
        return_features: Store classifier features in ``obsm``.
        group_by: Observation column defining independent sample runs.
        streaming: Stream gene selection; ``None`` enables it above 100,000 cells.
        seed: Random seed.
        verbose: ``False``/``0`` for silent, ``True``/``1`` for progress, or ``2``
            for detailed progress.

    Returns:
        ``None`` when ``copy=False``; otherwise the modified AnnData copy.

    Raises:
        ImportError: If the ``anndata`` optional dependencies are missing.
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
    if streaming is not None and not isinstance(streaming, bool):
        raise TypeError("streaming must be bool or None")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(verbose, (bool, int)) or not 0 <= verbose <= 2:
        raise ValueError("verbose must be False/0, True/1, or 2")

    overrides = {
        "expected_doublet_rate": expected_doublet_rate,
        "manual_threshold": manual_threshold,
        "n_genes": n_genes,
        "doublet_ratio": doublet_ratio,
        "heterotypic_bias": heterotypic_bias,
        "fast_cluster": fast_cluster,
        "cluster_resolution": cluster_resolution,
        "n_iterations": n_iterations,
        "no_pcs": no_pcs,
        "knn_method": knn_method,
        "k": k,
    }
    params = replace(
        scdblfinder_params or ScdblfinderParams(),
        **{
            name: value
            for name, value in overrides.items()
            if value is not _Unset.VALUE
        },
    )
    matrix, genes = _counts(adata, layer)
    groups = _group_rows(adata, group_by) if group_by is not None else None

    def run(counts, level):
        n_cells = counts.shape[0]
        return _scbix.scdblfinder(
            counts,
            params.to_rust(n_cells=n_cells),
            return_features,
            seed,
            _resolve_streaming(n_cells, streaming),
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
            streaming={
                g: _resolve_streaming(len(rows), streaming)
                for g, rows in groups.items()
            },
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
        streaming=_resolve_streaming(adata.n_obs, streaming),
        return_features=return_features,
        grouped=grouped,
    )
    return target if copy else None


def _group_rows(adata: AnnData, group_by: str) -> dict[str, Any]:
    import numpy as np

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
    import numpy as np

    order = np.argsort(np.concatenate(list(groups.values())))
    combined = {}
    for key in (
        "predicted_doublets",
        "doublet_scores",
        "cxds_scores",
        "weighted",
        "cluster_labels",
    ):
        values = []
        for group, rows in groups.items():
            vector = np.asarray(results[group][key])
            if vector.shape != rows.shape:
                raise ValueError(f"Group {group!r} has invalid {key} length")
            values.append(
                [f"{group}_{label}" for label in vector]
                if key == "cluster_labels"
                else vector
            )
        combined[key] = np.concatenate(values)[order]

    metadata = {
        key: {g: float(r[key]) for g, r in results.items()}
        for key in ("threshold", "detected_doublet_rate")
    }
    metadata["selected_genes"] = {
        g: [genes[i] for i in r["selected_genes"]] for g, r in results.items()
    }
    if return_features:
        names = next(iter(results.values()))["feature_names"]
        mats = []
        for group, rows in groups.items():
            result = results[group]
            mat = np.asarray(result["feature_mat"])
            if (
                names is None
                or result["feature_names"] != names
                or mat.shape != (len(rows), len(names))
            ):
                raise ValueError(
                    f"Group {group!r} has incompatible classifier features"
                )
            mats.append(mat)
        combined.update(feature_names=names, feature_mat=np.concatenate(mats)[order])
    return combined, metadata
