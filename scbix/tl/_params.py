"""Parameter records shared by the tools: the kNN settings and the range check."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from beartype import BeartypeConf, beartype

###########
# Globals #
###########

CONF = BeartypeConf(is_pep484_tower=True)

# name -> (low, high, low_open, high_open); `None` values are skipped.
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

#############
# Functions #
#############


def check_ranges(
    params: object, ranges: Mapping[str, tuple[float, float | None, bool, bool]]
) -> None:
    """Check the numeric ranges of a parameter record.

    Args:
        params: The dataclass to check.
        ranges: Field name to `(low, high, low_open, high_open)`.

    Raises:
        ValueError: If a field is not finite or falls outside its range.
    """
    for name, (low, high, low_open, high_open) in ranges.items():
        value = getattr(params, name)
        if value is None:
            continue
        low_ok = value > low if low_open else value >= low
        high_ok = high is None or (value < high if high_open else value <= high)
        if not (math.isfinite(value) and low_ok and high_ok):
            raise ValueError(f"{name}={value} is outside its allowed range")


@beartype(conf=CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class KnnParams:
    """Nearest-neighbour settings, shared by scDblFinder and SEACells.

    Field names and defaults match the kNN fields of the bixverse params.

    Attributes:
        k: Number of neighbours. `None` takes the method's default: automatic
            (`0`) for scDblFinder, 25 for SEACells.
        knn_method: Nearest-neighbour search.
        ann_dist: Distance metric.
        n_trees: Annoy: number of trees.
        search_budget: Annoy: search budget per tree. `None` is `n_trees * k * 20`.
        delta: NN-Descent: early termination criterion.
        diversify_prob: NN-Descent: diversification probability.
        ef_budget: NN-Descent: query budget.
        m: HNSW: connections per layer.
        ef_construction: HNSW: candidate list size during construction.
        ef_search: HNSW: candidate list size at query time.
        n_list: IVF and kmknn: number of lists. `None` is `sqrt(n)`.
        n_probe: IVF: number of lists to probe. `None` is `sqrt(n_list)`.
    """

    k: int | None = None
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
        check_ranges(self, _KNN_RANGES)
