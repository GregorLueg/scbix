# PBMC SEACells benchmark

Build scbix with `maturin develop --release` using the repository's Cargo
release profile. Install a release build of Bixverse from the same
bixverse-sc revision in the benchmark environment.

`seacells_pbmc.py prepare DOWNLOADS WORK` writes input checksums and shared
float32 embeddings from a seeded 30-component sparse SVD of log-normalized
counts. The inputs are 10x PBMC 3k, 10k and a seeded 50,000-cell sample of PBMC 68k.

Run `seacells_pbmc.py run WORK --engines scbix Bixverse`. Each fit runs in a
fresh process pinned to four CPUs, with seed 42, 15 neighbours and one
requested metacell per 50 cells. Use separate work directories for different
builds because the runner reuses existing results.

Reports record native binding wall time, fit API wall time, end-to-end worker
wall time including input loading, and process peak RSS. The Bixverse store
is prepared once, with its time and peak RSS recorded separately. Its native
call also aggregates counts, so the two native paths perform different
amounts of work. Compare assignments and archetypes using the saved arrays,
and compare the complete RSS histories.
