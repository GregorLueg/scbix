# Changelog

## 0.1.0 (in progress)

First release.

**Features**

- `tl.scdblfinder(adata)`: scDblFinder doublet detection on raw counts from a
  layer, CSR or CSC, with `group_by` to score captures independently.
- `tl.seacells(adata)`: SEACells metacells on an `obsm` embedding.
- `tl.umap` and `tl.tsne` from manifolds-rs, behind the `manifolds` extra.
- `tl.nebula` from edge-rs, behind the `nebula` extra. Needs Python 3.11 or
  later.
- `tl.sanity` and `tl.bonsai` from bonsai-rs, behind the `bonsai` extra.
- A function called without its extra raises an `ImportError` naming it.
