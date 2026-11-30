# scDblFinder on 10x PBMC

Run from the scbix repository root in an environment with the compiled scbix
extension, `scbix[anndata]`, and `bixverse==0.4.0`. The benchmark uses the
filtered barcode matrices with raw UMI counts.

| Input | 10x source | Use |
|---|---|---|
| PBMC 3k | [2,700-cell capture](https://www.10xgenomics.com/cn/datasets/3-k-pbm-cs-from-a-healthy-donor-1-standard-1-1-0) | Standalone and grouped |
| PBMC 10k v3 | [11,769-cell capture](https://www.10xgenomics.com/datasets/10-k-pbm-cs-from-a-healthy-donor-v-3-chemistry-3-standard-3-0-0) | Standalone and grouped |
| Fresh PBMC 68k donor A | [68k capture](https://www.10xgenomics.com/datasets/fresh-68-k-pbm-cs-donor-a-1-standard-1-1-0) | Seeded 50,000-barcode subset |

```sh
mkdir -p /tmp/scbix-pbmc
base=https://cf.10xgenomics.com/samples
curl -fLsS "$base/cell/pbmc3k/pbmc3k_filtered_gene_bc_matrices.tar.gz" \
    -o /tmp/scbix-pbmc/pbmc3k.tar.gz
curl -fLsS "$base/cell-exp/3.0.0/pbmc_10k_v3/pbmc_10k_v3_filtered_feature_bc_matrix.h5" \
    -o /tmp/scbix-pbmc/pbmc10k.h5
curl -fLsS "$base/cell/fresh_68k_pbmc_donor_a/fresh_68k_pbmc_donor_a_filtered_gene_bc_matrices.tar.gz" \
    -o /tmp/scbix-pbmc/pbmc68k.tar.gz

.venv/bin/python -m benchmarks.scdblfinder_pbmc \
    --downloads /tmp/scbix-pbmc --dataset 3k 10k grouped 50k \
    --threads 4 --repeat 1 --output /tmp/scbix-pbmc/results.json
```

## Measurement

- Grouped input intersects the 3k and 10k gene IDs and interleaves the
  captures with a seeded shuffle. All inputs drop genes with no observed counts.
  The script checks the Bixverse store's cell IDs, gene IDs, and every raw count
  against the shared input. Before comparing outputs it checks cell ID order.
- Both implementations use seed 42 and run once with default parameters and
  once with `expected_doublet_rate=0.10`. The reported run sets Rayon, Polars,
  OpenMP, OpenBLAS, and MKL thread limits to four in each worker.
- Store creation, scbix execution, and Bixverse execution run in separate Linux
  processes. Peak RSS includes imports, input objects, and execution allocations.
  The store preparation measurement ends before raw-count verification.
- Native time covers the engine, native input handling, and result conversion.
  It includes CSC construction for scbix and store reads for Bixverse. API
  time also includes validation, group slicing, and result placement.
- End-to-end time is the sum of measured phases starting from the shared CSR
  artifact. It includes input opening and, for Bixverse, store preparation and
  reopening. Bixverse preparation was performed once per input and is charged
  once per scenario in the end-to-end figures. Download, 10x parsing, verification,
  report writing, and process launch are outside the timers.
- JSON contains timings, RSS, agreement statistics, and SHA-256 for each original
  download. Intermediate CSR files, stores, and result vectors are removed
  automatically. Keep downloads and JSON outside the repository.

## Observed results

One run per scenario on Linux x86-64, AMD Ryzen AI 7 450, Python 3.14,
NumPy 2.5.5, SciPy 1.18.1, AnnData 0.13.4, and h5py 3.16.0.
scbix used the local Cargo dev build at optimization level 2 and
Bixverse used its published Python 0.4.0 wheel. Timings are descriptive
and the builds use different optimization profiles.

All eight scenarios had 100% call agreement, zero discordant cells,
Pearson correlation 1 to floating-point precision, and zero mean and maximum
absolute score difference. The following thresholds and detected rates matched
between implementations. Grouped values are listed in 3k, 10k capture order.

| Dataset | Cells | Genes | Nonzeros | Expected rate | Threshold | Detected rate |
|---|---:|---:|---:|---|---:|---:|
| 3k | 2,700 | 16,634 | 2,286,884 | Default | 0.460142 | 3.926% |
| 3k | 2,700 | 16,634 | 2,286,884 | 10% | 0.406060 | 9.222% |
| 10k | 11,769 | 23,036 | 24,825,783 | Default | 0.429767 | 8.454% |
| 10k | 11,769 | 23,036 | 24,825,783 | 10% | 0.447114 | 8.981% |
| grouped | 14,469 | 21,785 | 26,727,305 | Default | 0.502807 / 0.487194 | 4.037% / 8.301% |
| grouped | 14,469 | 21,785 | 26,727,305 | 10% | 0.466888 / 0.623212 | 9.407% / 8.123% |
| 50k | 50,000 | 19,823 | 27,191,242 | Default | 0.075705 | 25.504% |
| 50k | 50,000 | 19,823 | 27,191,242 | 10% | 0.337726 | 9.550% |

Timing and RSS pairs are **scbix / Bixverse**. Preparation was measured
separately per dataset.

| Dataset | Expected rate | Native (s) | Public API (s) | End to end (s) | Execution peak RSS (MiB) |
|---|---|---:|---:|---:|---:|
| 3k | Default | 0.562 / 0.465 | 0.568 / 0.466 | 0.832 / 1.711 | 324 / 279 |
| 3k | 10% | 0.559 / 0.463 | 0.564 / 0.463 | 0.843 / 1.697 | 320 / 278 |
| 10k | Default | 3.401 / 2.554 | 3.428 / 2.554 | 3.738 / 4.211 | 1,278 / 833 |
| 10k | 10% | 3.470 / 2.625 | 3.498 / 2.626 | 3.813 / 4.296 | 1,278 / 818 |
| grouped | Default | 4.171 / 3.239 | 4.226 / 3.304 | 4.561 / 5.064 | 1,472 / 873 |
| grouped | 10% | 4.132 / 3.293 | 4.189 / 3.344 | 4.520 / 5.133 | 1,473 / 849 |
| 50k | Default | 14.028 / 12.350 | 14.059 / 12.351 | 14.415 / 14.208 | 2,357 / 1,869 |
| 50k | 10% | 13.950 / 12.745 | 13.982 / 12.746 | 14.352 / 14.614 | 2,334 / 1,885 |

| Dataset | Bixverse store creation (s) | Preparation process peak RSS (MiB) |
|---|---:|---:|
| 3k | 0.104 | 221 |
| 10k | 0.475 | 985 |
| grouped | 0.535 | 1,048 |
| 50k | 0.602 | 1,085 |

Native time, end-to-end time, and RSS measure different tradeoffs. RSS is
measured per process, so the preparation and execution peaks should not be
added. These timings were recorded before the duplicate-count validation
fix. All benchmark inputs were canonical CSR.

### Input SHA-256

- `pbmc3k.tar.gz` — `847d6ebd9a1ec9a768f2be7e40ca42cbfe75ebeb6d76a4c24167041699dc28b5`
- `pbmc10k.h5` — `ebc5dedc938830e20f8e1aafb893b0a9e0bf88584f3ef2d00b232dd277a188af`
- `pbmc68k.tar.gz` — `3f35f37ff344bc9b32f97cd003ac986ebb9b5d7f31006c53dff4cb38da267931`

## Implementation review

| Area | Finding |
|---|---|
| Count integrity | The benchmark uses canonical CSR. Noncanonical inputs now validate individual counts, aggregate duplicates in uint64, and reject aggregates above the uint32 limit without changing caller buffers. |
| NumPy lifetime | The readonly array guards remain alive through the synchronous detached call, and the Rust reader does not retain their slices afterward. Aliased NumPy/SciPy writes from other threads are not prevented by that lifetime. The API docs require unmodified buffers during execution, and that restriction should remain visible to callers. |
| Matrix copies | Canonical CSR shares values and indices. The reader builds one raw CSC companion per run and copies chunk payloads for the public Bixverse trait. A grouped run also takes a CSR row slice for each capture; `copy=True` copies the AnnData after computation. The measured RSS does not isolate the cost of individual allocations. |
| Sparse orientations | AnnData rows are cells. The CSC companion scatters by gene and stores cell indices. Raw store and output ID checks passed for all benchmark inputs. |
| Parameters and AnnData | Explicit overrides use the same configuration validator as defaults. The new 10% runs changed thresholds while preserving exact parity. Results use the existing `tl`, `obs`, and `uns` conventions. The test suite covers input ordering and both copy modes. |
