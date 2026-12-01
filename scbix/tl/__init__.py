"""Tools, scanpy style: `fn(adata, *, ..., key_added=..., copy=False)`.

`umap` and `tsne` are the `manifolds_rs` functions themselves, imported on
first access so the `manifolds` extra stays optional.
"""

from typing import TYPE_CHECKING

from beartype import beartype

from ._doublets import KnnParams, ScdblfinderParams, scdblfinder
from ._external import EXTERNAL, lazy
from ._seacells import SeacellsParams, seacells

__all__ = [
    "KnnParams",
    "ScdblfinderParams",
    "SeacellsParams",
    "scdblfinder",
    "seacells",
    "tsne",
    "umap",
]

if TYPE_CHECKING:
    from manifolds_rs import tsne, umap


@beartype
def __getattr__(name: str) -> object:
    if name in EXTERNAL:
        return lazy(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
