# Changelog

## 0.1.0 (in progress)

First release.

**Features**

- `tl.scdblfinder(adata)`: scDblFinder doublet detection on raw counts from a
  layer, CSR or CSC, with `group_by` to score captures independently.
- `tl.seacells(adata)`: SEACells metacells on an `obsm` embedding.
  `SeacellsParams` mirrors bixverse, all fit settings included; 25 neighbours
  by default.
- `KnnParams` is shared by both. `k=None` means the method default: automatic
  for scDblFinder, 25 for SEACells.
- Counts and embeddings are borrowed, not copied. Don't mutate `adata` during a
  call.
- `tl.umap` and `tl.tsne` from manifolds-rs, behind the `manifolds` extra.
- `tl.nebula` from edge-rs, behind the `nebula` extra. Needs Python 3.11 or
  later.
- `tl.sanity` and `tl.bonsai` from bonsai-rs, behind the `bonsai` extra.
- A function called without its extra raises an `ImportError` naming it.
- Doublets and metacells vignette, plus links to the edge-rs, bonsai-rs and
  manifolds-rs vignettes.
