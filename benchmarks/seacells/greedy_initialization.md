# Bixverse SEACells greedy-initialization panic

This is a synthetic reproducer, separate from the PBMC benchmark. It uses the
reviewed scbix wheel and the published `bixverse-sc` 0.12.0 crate.

```bash
RAYON_NUM_THREADS=4 python - <<'PY'
import anndata as ad
import numpy as np
import scbix as sb

x = np.random.default_rng(19).normal(size=(20, 2)).astype(np.float32)
adata = ad.AnnData(shape=(len(x), 0))
adata.obsm["X_pca"] = x
try:
    sb.tl.seacells(adata, n_metacells=15, seed=42)
except RuntimeError as err:
    print(err)
    assert "seacells" not in adata.obs and "seacells" not in adata.uns
else:
    raise AssertionError("The upstream failure did not reproduce")
PY
```

Observed exception: `Bixverse SEACells failed internally: called
Option::unwrap() on a None value`. The default Rust panic hook also prints
diagnostics on stderr. The panic originates in the greedy center search at
`partial_cmp(...).unwrap()` when two scores cannot be ordered. The binding
catches the unwind before any output assignment. The benchmark does not
patch or retry the algorithm with alternate parameters.

The earlier review reproduced the failure for five of five fit seeds with
15 requested metacells. All five succeeded on the same embedding with five
requested metacells. This is an example of a failure on a valid input.
There is no universal target cutoff established by this test.

[Upstream greedy-center comparison](https://github.com/GregorLueg/bixverse-rs/blob/c03525b8311fb5a520e7a67477ec26ec589afd31/crates/bixverse-sc/src/mc_generation/seacells.rs#L2539)
