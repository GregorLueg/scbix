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

Install AnnData support with `pip install "scbix[anndata]"`. The public entry
point follows Scanpy's `scbix.tl` namespace and reads raw counts from
`adata.layers["counts"]` by default. Use `layer=None` for `adata.X`, a layer name
for another layer. Native CSR and CSC accept float32, float64, int32, int64, uint16,
and uint32 counts. Sparse indices and offsets can each be int32 or int64.
Counts must be finite nonnegative integers that fit in uint32. Keep the input stable while scbix validates and snapshots the count buffers.
Bixverse reads and normalises the snapshots in their original sparse format.

```python
import scbix
from scbix.tl import ScdblfinderParams

scbix.tl.scdblfinder(
    adata,
    layer="counts",
    group_by="capture_id",
    expected_doublet_rate=0.08,
    scdblfinder_params=ScdblfinderParams(gbm_n_trees=150),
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

`ScdblfinderParams` mirrors Bixverse Python field names and defaults. When
`fast_cluster=True` and `n_centroids=None`, it resolves to
`int(sqrt(n_cells) * 4)`. The complete parameter fields and defaults are shown
in the API below.
Set `group_by` to a column in `adata.obs` to score each sample or capture
independently. Groups under 50 cells are rejected and groups under 500 cells
warn. Results retain the original observation order, cluster labels are
prefixed with the group name, and `uns` stores per-group thresholds, rates,
selected genes, and resolved parameters.

Direct algorithm keywords override matching fields in `ScdblfinderParams`
only when supplied. For example, `manual_threshold=None` clears a threshold
from an advanced configuration. The defaults come from `ScdblfinderParams()`.

::: scbix.tl
