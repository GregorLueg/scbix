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
