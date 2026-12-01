# Tools

## Embeddings

From [manifolds-rs](https://gregorlueg.github.io/manifolds-rs/), extra
`manifolds`. `scbix.tl.umap` and `scbix.tl.tsne` are these functions. Its docs
cover the estimators and every keyword argument passed through.

::: manifolds_rs.umap
    options:
      show_root_full_path: false

::: manifolds_rs.tsne
    options:
      show_root_full_path: false

## scDblFinder

`scbix.tl.scdblfinder` is available in the base install and reads raw counts from
`adata.layers["counts"]` by default. Use `layer=None` for `adata.X`, a layer name
for another layer. With AnnData 0.13 or later, pass `A.X` or
`A.layers["counts"]` from `anndata.acc` through the same argument. Native CSR and CSC accept float32, float64, int32, int64, uint16,
and uint32 counts. Sparse indices and offsets can each be int32 or int64.
Counts must be finite, nonnegative integers that fit in uint32. scbix copies
the sparse buffers before releasing the GIL, then Bixverse reads the private
buffers in their original sparse format. Keep the input stable during the call.
Grouped runs also slice the matrix once per group. Floating-point counts and
64-bit count or index buffers require a temporary snapshot for checked
conversion. Noncanonical input uses uint64 counts to sum duplicates without
integer overflow.

```python
import scbix
from scbix.tl import ScdblfinderParams

scbix.tl.scdblfinder(
    adata,
    layer="counts",
    group_by="capture_id",
    scdblfinder_params=ScdblfinderParams(
        expected_doublet_rate=0.08,
        gbm_n_trees=150,
    ),
    seed=42,
)
```

Calls go to `adata.obs["scDblFinder"]`; the classifier score, CXDS score,
weighted score, and cluster label go to `scDblFinder_score`,
`scDblFinder_cxds`, `scDblFinder_weighted`, and `scDblFinder_cluster`.
Parameters and run metadata go to `adata.uns["scDblFinder"]`. With
`return_features=True`, classifier features go to
`adata.obsm["scDblFinder_features"]`. `copy=True` returns a modified copy;
otherwise the function mutates `adata` and returns `None`.

Set algorithm options through `ScdblfinderParams`. It uses Bixverse defaults
and takes a `KnnParams` object through `knn`. The scDblFinder default is
`KnnParams(k=0)` for automatic neighbor selection. An explicitly constructed
`KnnParams()` defaults to 15 neighbors. When `fast_cluster=True` and
`n_centroids=None`, scbix resolves the centroid count to
`int(sqrt(n_cells) * 4)`.

Set `group_by` to a column in `adata.obs` to score each sample or capture
independently. Groups under 50 cells are rejected and groups under 500 cells
warn. Results retain the original observation order, cluster labels are
prefixed with the group name, and `uns` stores per-group thresholds, rates,
selected genes, and resolved parameters.

::: scbix.tl
