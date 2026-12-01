"""AnnData input checks shared by the analysis entry points."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anndata import AnnData
    from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix


def _counts(
    adata: AnnData, layer: str | None
) -> tuple[csr_matrix | csc_matrix | csr_array | csc_array, tuple[str, ...]]:
    """Resolve AnnData counts to canonical CSR or CSC without changing the input."""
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
    if not sparse.issparse(matrix):
        matrix = np.asarray(matrix)
    if len(matrix.shape) != 2:
        raise ValueError("the selected count matrix must be two-dimensional")

    n_obs, n_vars = matrix.shape
    if n_obs == 0 or n_vars == 0:
        raise ValueError("the selected count matrix must have cells and genes")
    if len(var_names) != n_vars:
        raise ValueError("the selected count matrix does not match its var names")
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
            or offsets.size != major + 1
            or offsets[0] != 0
            or offsets[-1] != indices.size
            or indices.size != matrix.data.size
            or np.any(offsets[1:] < offsets[:-1])
            or (indices.size and (indices.min() < 0 or indices.max() >= minor))
        ):
            raise ValueError("invalid compressed sparse count buffers")
        if matrix.has_canonical_format:
            _validate_count_values(matrix.data)
            return matrix, tuple(map(str, var_names))
    if isinstance(matrix, np.ndarray):
        _validate_count_values(matrix)
        matrix = sparse.csr_matrix(matrix)
    else:
        # COO exposes the stored entries before compression sums duplicates.
        entries = sparse.coo_matrix(matrix, copy=False)
        _validate_count_values(entries.data)
        if entries.nnz >= 2**32:
            raise ValueError("the count matrix has too many stored entries")
        # At most (2**32 - 1) entries, each at most 2**32 - 1, fit in uint64.
        constructor = (
            sparse.csc_matrix
            if isinstance(matrix, (sparse.csc_matrix, sparse.csc_array))
            else sparse.csr_matrix
        )
        matrix = constructor(
            (entries.data.astype(np.uint64), (entries.row, entries.col)),
            shape=entries.shape,
        )
        _validate_count_values(matrix.data)
        matrix = matrix.astype(np.uint32, copy=False)

    return matrix, tuple(map(str, var_names))


def _validate_count_values(values) -> None:
    import numpy as np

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
