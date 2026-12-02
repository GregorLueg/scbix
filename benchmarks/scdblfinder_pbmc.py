"""Compare scbix and Bixverse on raw 10x PBMC counts (Linux)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from time import perf_counter

SEED = 42
BIXVERSE_VERSION = "0.4.1"


def read_10x(path):
    import h5py
    import numpy as np
    from scipy import io, sparse

    if path.suffix == ".h5":
        with h5py.File(path) as file:
            m = file["matrix"]
            genes = m["features/id"].asstr()[:]
            keep = m["features/feature_type"].asstr()[:] == "Gene Expression"
            cells = m["barcodes"].asstr()[:]
            counts = sparse.csr_matrix(
                (m["data"][:], m["indices"][:], m["indptr"][:]),
                shape=tuple(reversed(m["shape"][:])),
            )
        counts, genes = counts[:, keep], genes[keep]
    else:
        with tarfile.open(path) as archive:
            paths = {Path(p).name: p for p in archive.getnames()}

            def member(name):
                file = archive.extractfile(paths[name])
                if file is None:
                    raise ValueError(f"{name} in {path} is not a regular file")
                return file

            with member("matrix.mtx") as file:
                counts = io.mmread(file, spmatrix=True).T.tocsr()
            with member("genes.tsv") as file:
                genes = np.array([row.decode().split("\t")[0] for row in file])
            with member("barcodes.tsv") as file:
                cells = np.array([row.decode().strip() for row in file])
    counts = counts.astype(np.int32, copy=False)
    counts.sum_duplicates()
    counts.eliminate_zeros()
    return counts, np.asarray(cells, dtype=str), np.asarray(genes, dtype=str)


def inputs(downloads, work, dataset):
    import numpy as np
    from scipy import sparse

    if dataset == "grouped":
        a, a_cells, a_genes = read_10x(downloads / "pbmc3k.tar.gz")
        b, b_cells, b_genes = read_10x(downloads / "pbmc10k.h5")
        genes, ia, ib = np.intersect1d(a_genes, b_genes, return_indices=True)
        matrix = sparse.vstack([a[:, ia], b[:, ib]], format="csr")
        captures = np.repeat(["3k", "10k"], [len(a_cells), len(b_cells)])
        cells = np.concatenate([a_cells, b_cells])
        cells = np.char.add(np.char.add(captures, "_"), cells)
        order = np.random.default_rng(SEED).permutation(len(cells))
        matrix, cells, captures = matrix[order], cells[order], captures[order]
    else:
        name = {"3k": "pbmc3k.tar.gz", "10k": "pbmc10k.h5", "50k": "pbmc68k.tar.gz"}[
            dataset
        ]
        matrix, cells, genes = read_10x(downloads / name)
        if dataset == "50k":
            rows = np.sort(
                np.random.default_rng(SEED).choice(len(cells), 50_000, False)
            )
            matrix, cells = matrix[rows], cells[rows]
        captures = np.repeat(dataset, len(cells))
    # Give both APIs the same expressed gene universe and stable row/column order.
    keep = np.bincount(matrix.indices, minlength=matrix.shape[1]) > 0
    matrix, genes = matrix[:, keep], genes[keep]
    matrix.sort_indices()
    assert np.all(np.diff(matrix.indptr) > 0)
    file = work / "input.npz"
    np.savez(
        file,
        data=matrix.data,
        indices=matrix.indices,
        indptr=matrix.indptr,
        shape=matrix.shape,
        cells=cells,
        genes=genes,
        captures=captures,
    )
    return {"cells": len(cells), "genes": len(genes), "nnz": matrix.nnz}


def rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def worker(mode, work, rate):
    import numpy as np

    load_start = perf_counter()
    is_scbix = mode in {"scbix_csr", "scbix_csc"}
    if mode == "prepare" or is_scbix:
        from scipy import sparse

        with np.load(work / "input.npz") as f:
            matrix = sparse.csr_matrix(
                (f["data"], f["indices"], f["indptr"]), shape=tuple(f["shape"])
            )
            cells, genes, captures = f["cells"], f["genes"], f["captures"]
        if mode == "scbix_csc":
            matrix = matrix.tocsc()
    if not is_scbix:
        import bixverse as bv

        assert bv.__version__ == BIXVERSE_VERSION, bv.__version__
    if mode == "prepare":
        import polars as pl
        from bixverse.params import MinQualityParams

        obs = pl.DataFrame({"cell_id": cells, "capture": captures})
        var = pl.DataFrame({"gene_id": genes})
        load_s = perf_counter() - load_start
        start = perf_counter()
        sc = bv.io.load_csr(
            work / "store",
            matrix,
            obs,
            var,
            qc=MinQualityParams(min_unique_genes=0, min_lib_size=0, min_cells=0),
            verbose=False,
        )
        report = {
            "input_s": load_s,
            "prepare_s": perf_counter() - start,
            "peak_mib": rss_mib(),
        }
        # Verify the raw store outside the timing and RSS measurement.
        np.testing.assert_array_equal(sc.cell_ids(), cells)
        np.testing.assert_array_equal(sc.gene_ids(), genes)
        for start in range(0, len(cells), 1000):
            stop = min(start + 1000, len(cells))
            rows = np.arange(start, stop, dtype=np.uint32)
            stored = bv.get_counts(sc, cells=rows).matrix
            raw = sparse.csr_matrix(
                (stored.data, stored.indices, stored.indptr), shape=stored.shape
            )
            assert (raw != matrix[start:stop]).nnz == 0
    else:
        native_s = 0.0
        if is_scbix:
            import anndata as ad
            import pandas as pd

            import scbix
            from scbix import _scbix as extension

            adata = ad.AnnData(
                matrix,
                obs=pd.DataFrame({"capture": captures}, index=cells),
                var=pd.DataFrame(index=genes),
            )
            grouped = len(set(captures)) > 1
        else:
            from bixverse import _bixverse as extension
            from bixverse.params import ScdblfinderParams

            store = bv.io.load_existing(work / "store")
            grouped = (work / "grouped").exists()
        load_s = perf_counter() - load_start
        native = extension.scdblfinder

        def timed(*args, **kwargs):
            nonlocal native_s
            start = perf_counter()
            result = native(*args, **kwargs)
            native_s += perf_counter() - start
            return result

        extension.scdblfinder = timed  # ty: ignore[invalid-assignment]
        group_by = "capture" if grouped else None
        start = perf_counter()
        if is_scbix:
            params = (
                None
                if rate is None
                else scbix.tl.ScdblfinderParams(expected_doublet_rate=rate)
            )
            scbix.tl.scdblfinder(
                adata,
                layer=None,
                group_by=group_by,
                scdblfinder_params=params,
                seed=SEED,
                verbose=False,
            )
            meta = adata.uns["scDblFinder"]
            calls = adata.obs["scDblFinder"].to_numpy()
            scores = adata.obs["scDblFinder_score"].to_numpy()
            threshold, detected = meta["threshold"], meta["detected_doublet_rate"]
        else:
            params = (
                None if rate is None else ScdblfinderParams(expected_doublet_rate=rate)
            )
            result = bv.doublets.scdblfinder(
                store,
                scdblfinder_params=params,
                group_by=group_by,
                seed=SEED,
                verbose=False,
            )
            cells = store.cell_ids(result.cell_indices)
            calls, scores = result.predicted_doublets, result.doublet_score
            threshold, detected = result.threshold, result.detected_doublet_rate
        report = {
            "input_s": load_s,
            "execute_s": perf_counter() - start,
            "native_s": native_s,
            "peak_mib": rss_mib(),
            "threshold": threshold,
            "rate": detected,
        }
        np.savez(
            work / f"{mode}.npz",
            cells=np.asarray(cells, dtype=str),
            calls=calls,
            scores=scores,
        )
    (work / f"{mode}.json").write_text(json.dumps(report))


def compare(work, left, right):
    import numpy as np

    with np.load(work / f"{left}.npz") as a, np.load(work / f"{right}.npz") as b:
        np.testing.assert_array_equal(a["cells"], b["cells"])
        x, y = a["scores"].astype(float), b["scores"].astype(float)
        diff = np.abs(x - y)
        return {
            "agreement": float(np.mean(a["calls"] == b["calls"])),
            "discordant": int(np.count_nonzero(a["calls"] != b["calls"])),
            "pearson": float(np.corrcoef(x, y)[0, 1]),
            "mean_abs_diff": float(diff.mean()),
            "max_abs_diff": float(diff.max()),
        }


def main():
    if sys.platform != "linux":
        raise SystemExit("the benchmark pins CPUs and needs Linux")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--downloads", type=Path)
    p.add_argument("--dataset", choices=["3k", "10k", "50k", "grouped"], nargs="+")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--worker", choices=["prepare", "scbix_csr", "scbix_csc", "bixverse"]
    )
    p.add_argument("--work", type=Path)
    p.add_argument("--rate", type=float)
    args = p.parse_args()
    if args.worker:
        worker(args.worker, args.work, args.rate)
        return
    if not args.downloads or not args.output or not args.dataset:
        p.error("--downloads, --output and --dataset are required")
    if args.threads < 1 or args.repeat < 1:
        p.error("--threads and --repeat must be positive")
    env = os.environ | {
        key: str(args.threads)
        for key in (
            "RAYON_NUM_THREADS",
            "POLARS_MAX_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
        )
    }
    hashes = {}
    records = []
    for dataset in args.dataset:
        sources = {
            "3k": ["pbmc3k.tar.gz"],
            "10k": ["pbmc10k.h5"],
            "grouped": ["pbmc3k.tar.gz", "pbmc10k.h5"],
            "50k": ["pbmc68k.tar.gz"],
        }
        for name in sources[dataset]:
            if name not in hashes:
                data = (args.downloads / name).read_bytes()
                hashes[name] = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory(prefix="scbix-pbmc-") as directory:
            work = Path(directory)
            shape = inputs(args.downloads, work, dataset)
            if dataset == "grouped":
                (work / "grouped").touch()

            def run(mode, rate=None, *, work=work):
                cmd = [
                    sys.executable,
                    "-m",
                    "benchmarks.scdblfinder_pbmc",
                    "--worker",
                    mode,
                    "--work",
                    str(work),
                ]
                if rate is not None:
                    cmd.extend(["--rate", str(rate)])
                subprocess.run(cmd, env=env, check=True)
                return json.loads((work / f"{mode}.json").read_text())

            prep = run("prepare")
            for rate in (None, 0.10):
                for repeat in range(args.repeat):
                    modes = (
                        ("scbix_csr", "scbix_csc", "bixverse")
                        if repeat % 2 == 0
                        else ("bixverse", "scbix_csc", "scbix_csr")
                    )
                    result = {mode: run(mode, rate) for mode in modes}
                    for mode in ("scbix_csr", "scbix_csc"):
                        result[mode]["end_to_end_s"] = (
                            result[mode]["input_s"] + result[mode]["execute_s"]
                        )
                    result["bixverse"]["end_to_end_s"] = (
                        prep["input_s"]
                        + prep["prepare_s"]
                        + result["bixverse"]["input_s"]
                        + result["bixverse"]["execute_s"]
                    )
                    record = dict(
                        dataset=dataset,
                        expected_rate=rate,
                        repeat=repeat + 1,
                        **shape,
                        preparation=prep,
                        **result,
                        concordance={
                            "csr_vs_bixverse": compare(work, "scbix_csr", "bixverse"),
                            "csc_vs_bixverse": compare(work, "scbix_csc", "bixverse"),
                            "csr_vs_csc": compare(work, "scbix_csr", "scbix_csc"),
                        },
                    )
                    records.append(record)
                    args.output.write_text(
                        json.dumps(
                            {
                                "seed": SEED,
                                "threads": args.threads,
                                "cpu_affinity": sorted(os.sched_getaffinity(0)),
                                "sha256": hashes,
                                "records": records,
                            },
                            indent=2,
                        )
                        + "\n"
                    )
                    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
