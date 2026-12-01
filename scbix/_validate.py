"""AnnData input checks shared by the analysis entry points."""

from __future__ import annotations

import numpy as np
from anndata import AnnData
from scipy import sparse
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix

try:
    from anndata.acc import LayerAcc, MultiAcc
except ImportError:
    LayerRef = str | None
    RepRef = str
else:
    LayerRef = str | None | LayerAcc
    RepRef = str | MultiAcc


def _layer_key(layer: LayerRef) -> str | None:
    """Normalise an AnnData layer reference to its key."""
    return layer if isinstance(layer, str) or layer is None else layer.k


_INDEX_DTYPES = (np.dtype(np.int32), np.dtype(np.int64))


def _counts(
    adata: AnnData, layer: str | None
) -> tuple[csr_matrix | csc_matrix | csr_array | csc_array, tuple[str, ...]]:
    """Resolve AnnData counts to canonical CSR or CSC without changing the input."""
    if adata.isbacked:
        raise ValueError("scDblFinder requires an in-memory AnnData object")

    if layer is not None and layer not in adata.layers:
        available = ", ".join(map(str, adata.layers)) or "none"
        raise ValueError(f"layer {layer!r} not found; available layers: {available}")
    matrix = adata.X if layer is None else adata.layers[layer]
    genes = tuple(map(str, adata.var_names))

    if matrix is None:
        raise ValueError(f"the selected matrix for layer={layer!r} is empty")
    if not sparse.issparse(matrix):
        matrix = np.asarray(matrix)
    if len(matrix.shape) != 2:
        raise ValueError("the selected count matrix must be two-dimensional")

    n_obs, n_vars = matrix.shape
    if n_obs == 0 or n_vars == 0:
        raise ValueError("the selected count matrix must have cells and genes")
    if len(genes) != n_vars:
        raise ValueError("the selected count matrix does not match its var names")
    if isinstance(matrix, np.ndarray):
        _validate_count_values(matrix)
        return sparse.csr_matrix(matrix, dtype=np.uint32), genes
    if isinstance(
        matrix,
        (sparse.csr_matrix, sparse.csr_array, sparse.csc_matrix, sparse.csc_array),
    ):
        major, minor = (n_obs, n_vars) if matrix.format == "csr" else (n_vars, n_obs)
        offsets, indices = matrix.indptr, matrix.indices
        # SciPy's sparse kernels assume valid offsets, including when checking order.
        if (
            matrix.data.ndim != 1
            or offsets.ndim != 1
            or indices.ndim != 1
            or offsets.dtype not in _INDEX_DTYPES
            or indices.dtype not in _INDEX_DTYPES
            or offsets.size != major + 1
            or offsets[0] != 0
            or offsets[-1] != indices.size
            or indices.size != matrix.data.size
            or np.any(offsets[1:] < offsets[:-1])
            or (indices.size and (indices.min() < 0 or indices.max() >= minor))
        ):
            raise ValueError("invalid compressed sparse count buffers")
        if matrix.has_canonical_format:
            return matrix, genes
        constructor = sparse.csr_matrix if matrix.format == "csr" else sparse.csc_matrix
        values = _wide_counts(matrix.data)
        matrix = constructor(
            (values, indices.copy(), offsets.copy()), shape=matrix.shape
        )
        matrix.sum_duplicates()
    else:
        entries = sparse.coo_matrix(matrix, copy=False)
        matrix = sparse.csr_matrix(
            (_wide_counts(entries.data), (entries.row, entries.col)),
            shape=entries.shape,
        )

    if matrix.data.max(initial=0) >= 2**32:
        raise ValueError("scDblFinder counts must fit in uint32")
    matrix.data = matrix.data.astype(np.uint32)
    return matrix, genes


def _wide_counts(values):
    # Widen before summing duplicates so even uint32 inputs cannot wrap.
    if values.size >= 2**32:
        raise ValueError("the count matrix has too many stored entries")
    _validate_count_values(values)
    return values.astype(np.uint64)


def _validate_count_values(values) -> None:
    kind = values.dtype.kind
    if kind not in "iuf":
        raise TypeError("the selected count matrix must contain real numeric values")
    if np.any(values < 0) or (
        kind == "f"
        and (not np.all(np.isfinite(values)) or np.any(values != np.floor(values)))
    ):
        raise ValueError("scDblFinder requires finite, non-negative integer counts")
    if np.any(values >= 2**32):
        raise ValueError("scDblFinder counts must fit in uint32")
