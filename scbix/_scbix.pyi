# Type stub for the compiled `_scbix` extension. Mirrors src/lib.rs.

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

__version__: str

def scdblfinder(
    data: NDArray[np.uint32],
    indices: NDArray[np.int32],
    indptr: NDArray[np.int64],
    shape: tuple[int, int],
    is_csr: bool,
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
    n_iter: int
    converged: bool

def seacells(
    embedding: NDArray[np.float32],
    params: dict[str, object],
    seed: int,
) -> _SeacellsResult: ...
