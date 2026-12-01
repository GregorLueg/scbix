# scbix

scbix brings Rust implementations of single cell methods to AnnData, in memory
and scanpy style. It includes doublet detection via scDblFinder, plus UMAP and t-SNE from
[manifolds-rs](https://github.com/GregorLueg/manifolds-rs), with optional GPU
acceleration via wgpu. SEACells, NEBULA and Sanity/Bonsai
are next.

scbix works on data that fits in memory. For atlas-scale data,
[bixverse](https://github.com/GregorLueg/bixverse-rs) runs the same Rust core
out of core from an on-disk store, reads h5ad and Zarr directly and writes
results back to h5ad.

## Install

```bash
uv add 'scbix[all]'
```

Each method family sits behind its own extra, so you only pull in what you use:

| extra | brings | functions |
|---|---|---|
| `anndata` | `anndata` | `tl.scdblfinder` |
| `manifolds` | `manifolds-rs[anndata]` | `tl.umap`, `tl.tsne` |
| `nebula` | `edge-rs[anndata]` | `tl.nebula` (planned) |
| `bonsai` | `bonsai-rs[anndata]` | `tl.sanity`, `tl.bonsai` (planned) |

Calling a function without its extra raises an `ImportError` telling you which
one to add.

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

Install the AnnData extra with `pip install "scbix[anndata]"` and see the
[API documentation](docs/api/tl.md) for `scbix.tl.scdblfinder`. It accepts CSR and
CSC raw counts directly and can score captures independently via `group_by`.

## Docs

[gregorlueg.github.io/scbix](https://gregorlueg.github.io/scbix/), with the API
reference and vignettes.

## Licence

MIT.
