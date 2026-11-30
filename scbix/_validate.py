"""Input checks shared by every entry point.

- `layer` resolution: a key in `adata.layers`, `None` for `X`, `"raw"` for
  `adata.raw.X`
- integral counts, refused with a message pointing at `layer=`
- dtype rules: float32 native, other dtypes by one cast, int64 indptr with the
  nnz ceiling, C order only
"""
