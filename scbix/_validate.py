"""AnnData input checks shared by the analysis entry points."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anndata import AnnData
    from scipy.sparse import csr_matrix


def _counts(adata: AnnData, layer: str | None) -> tuple[csr_matrix, tuple[str, ...]]:
    """Resolve an AnnData count matrix to CSR without changing the input."""
    try:
        import numpy as np
        from anndata import AnnData as AnnDataType
        from scipy import sparse
    except ImportError as exc:
        raise ImportError(
            "AnnData support requires optional dependencies; install scbix[anndata]."
        ) from exc

    if not isinstance(adata, AnnDataType):
        raise TypeError("adata must be an anndata.AnnData instance")
    if adata.isbacked:
        raise ValueError("scDblFinder requires an in-memory AnnData object")
    if layer is not None and not isinstance(layer, str):
        raise TypeError("layer must be a layer name or None")

    if layer is None:
        matrix, var_names = adata.X, adata.var_names
    else:
        if layer not in adata.layers:
            available = ", ".join(map(str, adata.layers.keys())) or "none"
            raise ValueError(
                f"layer {layer!r} not found; available layers: {available}"
            )
        matrix, var_names = adata.layers[layer], adata.var_names

    if matrix is None:
        raise ValueError(f"the selected matrix for layer={layer!r} is empty")
    if sparse.issparse(matrix):
        if matrix.ndim != 2:
            raise ValueError("the selected count matrix must be two-dimensional")
        csr = sparse.csr_matrix(matrix, copy=False)
        if not csr.has_canonical_format:
            csr = csr.copy()
            csr.sum_duplicates()
        values = csr.data
    else:
        matrix = np.asarray(matrix)
        if matrix.ndim != 2:
            raise ValueError("the selected count matrix must be two-dimensional")
        values = matrix
        csr = None

    n_obs, n_vars = matrix.shape
    if n_obs == 0 or n_vars == 0:
        raise ValueError("the selected count matrix must have cells and genes")
    if len(var_names) != n_vars:
        raise ValueError("the selected count matrix does not match its var names")
    if values.dtype.kind not in "iuf":
        raise TypeError("the selected count matrix must contain real numeric values")
    if (
        not np.all(np.isfinite(values))
        or np.any(values < 0)
        or np.any(values != np.floor(values))
    ):
        raise ValueError("scDblFinder requires finite, non-negative integer counts")

    if csr is None:
        csr = sparse.csr_matrix(matrix)
    return csr, tuple(map(str, var_names))
