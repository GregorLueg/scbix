# scbix

scbix brings Rust implementations of single cell methods to AnnData, in memory
and scanpy style. It includes doublet detection via scDblFinder, plus UMAP and t-SNE from
[manifolds-rs](https://github.com/GregorLueg/manifolds-rs), with optional GPU
acceleration via wgpu. SEACells is also available. NEBULA and Sanity/Bonsai are next.

scbix works on data that fits in memory. For atlas-scale data,
[bixverse](https://github.com/GregorLueg/bixverse-rs) runs the same Rust core
out of core from an on-disk store, reads h5ad and Zarr directly and writes
results back to h5ad.

## Install

```bash
uv add scbix
uv add 'scbix[all]'  # include UMAP and t-SNE
```

The base install includes NumPy, SciPy, AnnData, and `tl.scdblfinder` and `tl.seacells`.
The `manifolds` extra adds UMAP and t-SNE.

Accessing `tl.umap` or `tl.tsne` without `manifolds` raises an `ImportError` naming the extra.

## Usage

Same slots as scanpy, so `sc.pl.umap` and friends work unchanged:

```python
import scanpy as sc
import scbix as sb

adata = sc.datasets.pbmc3k_processed()
sb.tl.umap(adata)  # on the sc.pp.neighbors graph
sb.tl.tsne(adata, approx="fft")
sc.pl.umap(adata, color="louvain")
```

`device="gpu"` switches to the GPU estimators where the wheel was built with
them. Everything else the manifolds-rs estimators take goes through as keyword
arguments.

`scbix.tl.scdblfinder` accepts CSR and CSC raw counts and can score captures
independently via `group_by`. Pass a `ScdblfinderParams` object through
`scdblfinder_params` to configure the algorithm. See the [API documentation](docs/api/tl.md).

Fit CPU SEACells on an AnnData embedding:

```python
import scbix as sb

sb.tl.seacells(adata, seacells_params=sb.tl.SeacellsParams(n_sea_cells=500))
```

Assignments are stored in `adata.obs["seacells"]` and fit diagnostics in
`adata.uns["seacells"]`. See the [tools documentation](docs/api/tl.md).

## Docs

[gregorlueg.github.io/scbix](https://gregorlueg.github.io/scbix/), with the API
reference and vignettes.

## Licence

MIT.
