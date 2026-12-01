# scDblFinder on 10x PBMC

Run from the scbix repository root in an environment with the release-built scbix
extension, `scbix[anndata]`, and the corresponding `bixverse==0.4.1` wheel.
Run `maturin develop --release` before benchmarking. The benchmark uses the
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

taskset --cpu-list 4-7 .venv/bin/python -m benchmarks.scdblfinder_pbmc \
    --downloads /tmp/scbix-pbmc --dataset 3k 10k grouped 50k \
    --threads 4 --repeat 1 --output /tmp/scbix-pbmc/results.json
```

## Measurement

- Grouped input intersects the 3k and 10k gene IDs and interleaves the
  captures with a seeded shuffle. All inputs drop genes with no observed counts.
  The script checks the Bixverse store's cell IDs, gene IDs, and every raw count
  against the shared input. Before comparing outputs it checks cell ID order.
- Both implementations use seed 42 and run once with default parameters and
  once with `expected_doublet_rate=0.10`. Each worker caps Rayon, Polars,
  OpenMP, OpenBLAS, and MKL at four threads by default.
- Store creation, scbix CSR, scbix CSC, and Bixverse use separate Linux
  processes that run sequentially and inherit the CPU affinity of the driver.
  Peak RSS includes imports, input objects, and execution allocations.
  The store preparation measurement ends before raw-count verification.
- Native time covers the engine, native input handling, and result conversion.
  It includes private input snapshots for scbix and store reads for Bixverse.
  API time also includes validation, group slicing, and result placement.
- End-to-end time is the sum of measured phases starting from the shared CSR
  artifact. It includes input opening, construction of the CSC benchmark input
  for the CSC worker, and store preparation and reopening for Bixverse.
  Bixverse preparation runs once per input and is charged
  once per scenario in the end-to-end figures. Download, 10x parsing, verification,
  report writing, and process launch are outside the timers.
- JSON contains timings, RSS, agreement statistics, CPU affinity, and SHA-256
  for each original download. Intermediate CSR files, stores, and result vectors are removed
  automatically. Keep downloads and JSON outside the repository.

## Published-release results

scbix was built with `maturin develop --release --locked` against the published
Bixverse 0.12.0 Rust crates. The reference was the published Bixverse 0.4.1 Linux
x86-64 wheel. Both releases use upstream commit `c03525b`. This was one
sequential run per scenario on an AMD Ryzen AI 7 450, with Linux CPU affinity
4–7, four threads, seed 42, and CPython 3.14.4.

Each result is **native call seconds / end-to-end seconds / peak execution RSS
in MiB**. Native-call time includes engine work, input handling and result
conversion. All eight scenarios had exact score and classification agreement
across CSR, CSC and Bixverse.

| Dataset (cells) | Expected rate | scbix CSR | scbix CSC | Bixverse |
|---|---|---:|---:|---:|
| PBMC 3k (2,700) | Default | 0.60 / 0.87 / 284 | 3.73 / 4.03 / 300 | 0.59 / 1.84 / 287 |
| PBMC 3k (2,700) | 10% | 0.68 / 0.98 / 286 | 3.64 / 3.99 / 301 | 0.63 / 1.90 / 285 |
| PBMC 10k v3 (11,769) | Default | 3.68 / 4.08 / 1,158 | 138.99 / 139.45 / 1,176 | 2.77 / 4.60 / 805 |
| PBMC 10k v3 (11,769) | 10% | 3.42 / 3.76 / 1,158 | 130.26 / 130.69 / 1,126 | 2.81 / 4.63 / 832 |
| Grouped (14,469) | Default | 3.91 / 4.27 / 1,354 | 172.52 / 173.14 / 1,309 | 3.88 / 5.79 / 841 |
| Grouped (14,469) | 10% | 4.76 / 5.27 / 1,355 | 147.63 / 148.26 / 1,269 | 3.55 / 5.38 / 849 |
| PBMC 68k subset (50,000) | Default | 16.66 / 17.07 / 2,284 | 435.71 / 436.18 / 2,299 | 14.08 / 16.29 / 1,887 |
| PBMC 68k subset (50,000) | 10% | 15.49 / 15.85 / 2,286 | 393.88 / 394.37 / 2,322 | 13.68 / 15.82 / 1,943 |

The Bixverse store-preparation process peaked at 228 MiB (3k), 988 MiB (10k), 1,052 MiB (grouped), 1,087 MiB (50k).
The prepare and execution processes have separate RSS measurements.

CSC was numerically identical and slower in every measured case. scDblFinder
repeatedly reads individual cells, which the Bixverse reader can access
directly in CSR. CSC uses the opposite-orientation read for those calls.

## Preliminary source builds

Both extensions were built in release mode against Bixverse PR #137 revision
`9b77a0a`. One run per scenario, four threads, seed 42. The table shows default
expected rates. Scores and calls also matched exactly at the 10% expected rate.

| Dataset | scbix CSR total s / peak MiB | scbix CSC total s / peak MiB | Bixverse total s / peak MiB |
|---|---:|---:|---:|
| PBMC 3k | 0.86 / 280 | 3.34 / 296 | 1.83 / 278 |
| PBMC 10k v3 | 3.85 / 1,144 | — | 4.43 / 809 |
| Grouped | 4.48 / 1,335 | — | 5.20 / 835 |

Peak RSS is for the execution process, while Bixverse total time includes
store preparation. On PBMC 3k, the scbix API took 0.54 s with CSR and 3.07 s
with CSC. Larger CSC inputs and the 50k subset were left for the published-wheel
comparison.

### Input SHA-256

- `pbmc3k.tar.gz` — `847d6ebd9a1ec9a768f2be7e40ca42cbfe75ebeb6d76a4c24167041699dc28b5`
- `pbmc10k.h5` — `ebc5dedc938830e20f8e1aafb893b0a9e0bf88584f3ef2d00b232dd277a188af`
- `pbmc68k.tar.gz` — `3f35f37ff344bc9b32f97cd003ac986ebb9b5d7f31006c53dff4cb38da267931`
