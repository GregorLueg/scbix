# Type stub for the compiled `_scbix` extension. Mirrors src/lib.rs.

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix

__version__: str

def scdblfinder(
    counts: csr_matrix | csc_matrix | csr_array | csc_array,
    params: dict[str, object],
    return_features: bool,
    seed: int,
    verbose: int,
) -> dict[str, object]: ...

class _SeacellsResult(TypedDict):
    assignments: NDArray[np.uintp]
    occupied: list[int]
    archetypes: NDArray[np.uintp]
    rss: NDArray[np.float32]
    params: dict[str, str | int | float | bool]
    n_iter: int
    converged: bool

def seacells(
    embedding: NDArray[np.generic],
    n_metacells: int,
    n_neighbors: int | None,
    knn_method: str | None,
    max_iter: int | None,
    seed: int,
) -> _SeacellsResult: ...
