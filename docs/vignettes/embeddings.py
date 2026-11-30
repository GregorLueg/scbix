# %% [markdown]
# # UMAP and t-SNE
#
# `sb.tl.umap` and `sb.tl.tsne` are the
# [manifolds-rs](https://gregorlueg.github.io/manifolds-rs/) AnnData functions,
# re-exported. They read and write the same slots as `sc.tl.umap` and
# `sc.tl.tsne`, so plotting and everything downstream stays scanpy. Install
# with `uv add 'scbix[manifolds]'`.
#
# Data: the processed PBMC 3k from scanpy's datasets. It already has PCA and
# Louvain labels; we rebuild the neighbour graph so it looks like what a
# current `sc.pp.neighbors` writes.

# %%
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="IProgress not found")

import anndata as ad
import harmonypy
import manifolds_rs as mf
import matplotlib.pyplot as plt
import scanpy as sc

import scbix as sb

adata = sc.datasets.pbmc3k_processed()
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=50)
adata

# %% [markdown]
# ## UMAP
#
# `sb.tl.umap` takes the graph from `sc.pp.neighbors` rather than searching
# again, the same as `sc.tl.umap`. Run both into one AnnData: `key_added`
# keeps them apart.

# %%
sc.tl.umap(adata)
sb.tl.umap(adata, key_added="X_umap_scbix")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
sc.pl.embedding(
    adata,
    basis="X_umap",
    color="louvain",
    ax=axes[0],
    show=False,
    title="sc.tl.umap",
    legend_loc=None,
)
sc.pl.embedding(
    adata,
    basis="X_umap_scbix",
    color="louvain",
    ax=axes[1],
    show=False,
    title="sb.tl.umap",
)
plt.tight_layout()

# %% [markdown]
# The parameters land in `uns`, as scanpy's do, so you can see later what
# produced an embedding. Only scalars are kept, so it survives `write_h5ad`.

# %%
adata.uns["X_umap_scbix"]["params"]

# %% [markdown]
# Anything else the `manifolds_rs.UMAP` estimator takes goes through as a
# keyword argument. A tighter layout with more epochs, written to the default
# `obsm["X_umap"]` so `sc.pl.umap` picks it up:

# %%
sb.tl.umap(adata, min_dist=0.1, n_epochs=1000)
sc.pl.umap(adata, color="louvain", title="sb.tl.umap, min_dist=0.1")

# %% [markdown]
# ## t-SNE
#
# t-SNE searches its own `3 * perplexity` neighbours on the representation, as
# `sc.tl.tsne` does, so it ignores the neighbour graph. Barnes-Hut is the
# default; `approx="fft"` switches to FFT-accelerated interpolation.

# %%
sb.tl.tsne(adata, n_pcs=50)
sb.tl.tsne(adata, n_pcs=50, approx="fft", key_added="X_tsne_fft")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
sc.pl.tsne(
    adata,
    color="louvain",
    ax=axes[0],
    show=False,
    title="Barnes-Hut",
    legend_loc=None,
)
sc.pl.embedding(
    adata,
    basis="X_tsne_fft",
    color="louvain",
    ax=axes[1],
    show=False,
    title="FFT",
)
plt.tight_layout()

# %% [markdown]
# ## Batch-corrected representation, custom neighbour graph
#
# The usual integration workflow: correct the PCA, build a second neighbour
# graph on it under its own `key_added`, and point `sb.tl.umap` at that graph
# with `neighbors_key`. The representation comes along for free:
# `sc.pp.neighbors` records `use_rep` in `uns[key_added]["params"]` and
# `sb.tl.umap` reads it back from there.
#
# For two real batches, concatenate PBMC 3k with scanpy's bundled
# `pbmc68k_reduced`, two separate 10x runs, on their 208 shared genes, and
# correct with [Harmony](https://github.com/slowkow/harmonypy).

# %%
# The two runs come with different annotations; map both to coarse lineages.
LINEAGE = {
    "B cells": "B",
    "CD19+ B": "B",
    "CD4 T cells": "CD4 T",
    "CD4+/CD25 T Reg": "CD4 T",
    "CD4+/CD45RA+/CD25- Naive T": "CD4 T",
    "CD4+/CD45RO+ Memory": "CD4 T",
    "CD8 T cells": "CD8 T",
    "CD8+ Cytotoxic T": "CD8 T",
    "CD8+/CD45RA+ Naive Cytotoxic": "CD8 T",
    "NK cells": "NK",
    "CD56+ NK": "NK",
    "CD14+ Monocytes": "Monocyte",
    "CD14+ Monocyte": "Monocyte",
    "FCGR3A+ Monocytes": "Monocyte",
    "Dendritic cells": "DC",
    "Dendritic": "DC",
    "Megakaryocytes": "Megakaryocyte",
    "CD34+": "CD34+",
}

pbmc68k = sc.datasets.pbmc68k_reduced()
adata.obs["cell_type"] = adata.obs["louvain"].astype(str).map(LINEAGE)
pbmc68k.obs["cell_type"] = pbmc68k.obs["bulk_labels"].astype(str).map(LINEAGE)
genes = adata.var_names.intersection(pbmc68k.var_names)

merged = ad.concat(
    {"pbmc3k": adata[:, genes], "pbmc68k": pbmc68k[:, genes]},
    label="batch",
    index_unique="-",
)
sc.pp.pca(merged)
merged.obsm["X_pca_harmony"] = harmonypy.run_harmony(
    merged.obsm["X_pca"], merged.obs, "batch", random_state=0, verbose=False
).Z_corr

sc.pp.neighbors(merged)
sc.pp.neighbors(merged, use_rep="X_pca_harmony", key_added="harmony")

sb.tl.umap(merged)
sb.tl.umap(merged, neighbors_key="harmony", key_added="X_umap_harmony")
merged.uns["X_umap_harmony"]["params"]["neighbors_key"]

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for row, basis, label in [
    (0, "X_umap", "uncorrected"),
    (1, "X_umap_harmony", "Harmony"),
]:
    for col, colour in enumerate(["batch", "cell_type"]):
        sc.pl.embedding(
            merged,
            basis=basis,
            color=colour,
            ax=axes[row, col],
            show=False,
            title=f"{label}, {colour}",
            legend_loc="right margin" if row == 1 else None,
        )
plt.tight_layout()

# %% [markdown]
# ## GPU
#
# `device="gpu"` swaps in the GPU estimators, where the wheel was built with
# them and an adapter is around. When it pays off is covered in the
# [manifolds-rs GPU vignette](https://gregorlueg.github.io/manifolds-rs/vignettes/gpu/).

# %%
if mf.gpu_available():
    sb.tl.umap(adata, device="gpu", key_added="X_umap_gpu")
    sc.pl.embedding(adata, basis="X_umap_gpu", color="louvain", title="sb.tl.umap, GPU")
else:
    print("No GPU adapter found, skipping.")

# %% [markdown]
# ## What next
#
# PHATE, PaCMAP, diffusion maps and ForceAtlas2 exist in manifolds-rs as
# estimators already. They get scanpy-style functions there first, then show
# up here as `sb.tl.*`. Watch this space.
