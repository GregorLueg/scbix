# scbix

scbix brings Rust implementations of single cell methods to AnnData, in memory
and scanpy style: `sb.tl.umap(adata)` writes where `sc.tl.umap(adata)` would,
so the rest of your scanpy workflow doesn't notice.

scbix works on data that fits in memory. For atlas-scale data,
[bixverse](https://github.com/GregorLueg/bixverse-rs) runs the same Rust core
out of core from an on-disk store, reads h5ad and Zarr directly and writes
results back to h5ad.

## What's in

| function | from | extra | status |
|---|---|---|---|
| `tl.umap`, `tl.tsne` | [manifolds-rs](https://gregorlueg.github.io/manifolds-rs/) | `manifolds` | shipped |
| `tl.nebula` | edge-rs | `nebula` | planned |
| `tl.sanity`, `tl.bonsai` | bonsai-rs | `bonsai` | planned |
| [`tl.scdblfinder`](api/tl.md) | bixverse | none | shipped |
| [`tl.seacells`](api/tl.md) | bixverse | none | shipped |

The re-exported functions are the sibling package's own: same signature, same
docstring, maintained there.

## Install

```bash
uv add scbix                # scDblFinder
uv add 'scbix[all]'          # include UMAP and t-SNE
```

Without the `manifolds` extra, `sb.tl.umap` raises an `ImportError` naming it.

## Quick start

```python
import scanpy as sc
import scbix as sb

adata = sc.datasets.pbmc3k_processed()
sb.tl.umap(adata)
sc.pl.umap(adata, color="louvain")
```

More in the [embeddings vignette](vignettes/embeddings.ipynb).
