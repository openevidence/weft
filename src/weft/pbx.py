"""Panbiota (.pbx) single-cell ingestion & unified cell-matrix interoperability for WEFT."""
from __future__ import annotations

import gzip
import os
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy import sparse

from ._pbx import PbxError, PbxReader, is_pbx_source


@dataclass
class PbxDataset:
    """In-memory single-cell count matrix loaded from a `.pbx` file/URL or WEFT `--cell-matrix` TSV."""

    counts: sparse.csr_matrix | None
    barcodes: list[str]
    gene_names: list[str]
    gene_ids: list[str]
    obs: dict[str, Any] = field(default_factory=dict)
    var: dict[str, Any] = field(default_factory=dict)
    obsm: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    shape: tuple[int, int] = (0, 0)

    @property
    def n_cells(self) -> int:
        return int(self.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.shape[1])

    @property
    def clusters(self) -> np.ndarray | None:
        return self.obs.get("cluster")


def _extract_from_reader(
    reader: PbxReader,
    *,
    as_anndata: bool,
    load_counts: bool,
    genes: Sequence[str | int] | None,
) -> Any:
    if as_anndata:
        return reader.to_anndata(load_counts=load_counts, genes=genes)
    d = reader.to_dict(load_counts=load_counts, genes=genes)
    return PbxDataset(
        counts=d["X"],
        barcodes=d["barcodes"],
        gene_names=d["var"]["gene_name"],
        gene_ids=d["var"]["gene_id"],
        obs=d["obs"],
        var=d["var"],
        obsm=d["obsm"],
        meta=d["uns"]["pbx"],
        shape=d["shape"],
    )


def read_pbx(
    source: str | os.PathLike[str] | PbxReader,
    *,
    as_anndata: bool = False,
    load_counts: bool = True,
    genes: Sequence[str | int] | None = None,
) -> Any:
    """Read a Panbiota `.pbx` local file, HTTP(S) URL, or open `PbxReader`.

    Returns a `PbxDataset` by default, or an `anndata.AnnData` when `as_anndata=True`
    (requires optional `anndata` and `pandas`).
    """
    if isinstance(source, PbxReader):
        return _extract_from_reader(source, as_anndata=as_anndata, load_counts=load_counts, genes=genes)
    with PbxReader(source) as reader:
        return _extract_from_reader(reader, as_anndata=as_anndata, load_counts=load_counts, genes=genes)


def load_pbx_counts(
    source: str | os.PathLike[str] | PbxReader,
    *,
    genes: Sequence[str | int] | None = None,
) -> PbxDataset:
    """Load the `(n_cells, n_genes)` sparse CSR count matrix and metadata from a `.pbx` source."""
    return read_pbx(source, as_anndata=False, load_counts=True, genes=genes)


def _load_cell_matrix_tsv(
    tsv_path: str | os.PathLike[str],
    *,
    genes: Sequence[str] | None = None,
) -> PbxDataset:
    """Load WEFT's native `--cell-matrix` sparse TSV (`cell_barcode`, `transcript_id`, `gene_id`, `count`)."""
    wanted = set(genes) if genes is not None else None
    cb_map: dict[str, int] = {}
    barcodes: list[str] = []
    feat_map: dict[str, int] = {}
    feat_ids: list[str] = []
    feat_genes: list[str] = []
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    p_str = os.fspath(tsv_path)
    opener = gzip.open if p_str.lower().endswith(".gz") else open
    with opener(p_str, "rt", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            return PbxDataset(
                counts=sparse.csr_matrix((0, 0), dtype=np.float32),
                barcodes=[],
                gene_names=[],
                gene_ids=[],
                shape=(0, 0),
                meta={"source_format": "weft_cell_matrix_tsv"},
            )
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            cb, tid, gid, cnt_s = parts[0], parts[1], parts[2], parts[3]
            if wanted is not None and (tid not in wanted and gid not in wanted):
                continue
            ci = cb_map.get(cb)
            if ci is None:
                ci = len(barcodes)
                cb_map[cb] = ci
                barcodes.append(cb)
            fi = feat_map.get(tid)
            if fi is None:
                fi = len(feat_ids)
                feat_map[tid] = fi
                feat_ids.append(tid)
                feat_genes.append(gid)
            rows.append(ci)
            cols.append(fi)
            vals.append(float(cnt_s))

    n_c, n_f = len(barcodes), len(feat_ids)
    if vals:
        X = sparse.coo_matrix(
            (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
            shape=(n_c, n_f),
            dtype=np.float32,
        ).tocsr()
    else:
        X = sparse.csr_matrix((n_c, n_f), dtype=np.float32)

    return PbxDataset(
        counts=X,
        barcodes=barcodes,
        gene_names=feat_genes,
        gene_ids=feat_ids,
        var={"gene_name": feat_genes, "gene_id": feat_ids, "transcript_id": feat_ids},
        meta={"source_format": "weft_cell_matrix_tsv"},
        shape=(n_c, n_f),
    )


def load_cell_matrix(
    source: str | os.PathLike[str] | PbxReader,
    *,
    genes: Sequence[str | int] | None = None,
) -> PbxDataset:
    """Unified single-cell count matrix loader accepting `.pbx` paths/URLs/`PbxReader` and WEFT `--cell-matrix` TSVs."""
    if is_pbx_source(source):
        return load_pbx_counts(source, genes=genes)
    gene_strs = [str(g) for g in genes] if genes is not None else None
    return _load_cell_matrix_tsv(source, genes=gene_strs)


def pbx_to_cell_matrix_tsv(
    source: str | os.PathLike[str] | PbxReader,
    out_tsv: str | os.PathLike[str],
    *,
    min_count: float = 0.5,
    genes: Sequence[str | int] | None = None,
) -> int:
    """Export a `.pbx` source to WEFT's native sparse `--cell-matrix` TSV (`cell_barcode`, `transcript_id`, `gene_id`, `count`).

    Uses `count > min_count` (default `0.5`, matching the PBX v1 detection convention)
    and full float32 precision (`{v:.9g}`). Returns the number of non-zero entries written.
    """
    ds = load_pbx_counts(source, genes=genes)
    assert ds.counts is not None
    X = ds.counts.tocsr()
    n_written = 0
    import sys as _sys
    from contextlib import nullcontext
    p_out = os.fspath(out_tsv)
    if p_out != "-":
        if os.path.isdir(p_out):
            raise IsADirectoryError(f"Output path is an existing directory: {p_out}")
        parent = os.path.dirname(os.path.abspath(p_out))
        if not os.path.exists(parent):
            raise FileNotFoundError(f"Output directory does not exist: {parent}")
    cm = (
        nullcontext(_sys.stdout)
        if p_out == "-"
        else (
            gzip.open(p_out, "wt", encoding="utf-8")
            if p_out.lower().endswith(".gz")
            else open(p_out, "w", encoding="utf-8")
        )
    )
    with cm as out:
        out.write("cell_barcode\ttranscript_id\tgene_id\tcount\n")
        indptr, indices, data = X.indptr, X.indices, X.data
        barcodes, g_ids, g_names = ds.barcodes, ds.gene_ids, ds.gene_names
        for ci in range(ds.n_cells):
            s0, s1 = int(indptr[ci]), int(indptr[ci + 1])
            if s0 == s1:
                continue
            cb = barcodes[ci]
            for p in range(s0, s1):
                v = float(data[p])
                if v > min_count:
                    gi = int(indices[p])
                    out.write(f"{cb}\t{g_ids[gi]}\t{g_names[gi]}\t{v:.9g}\n")
                    n_written += 1
    return n_written


def pseudobulk_from_pbx(
    source: str | os.PathLike[str] | PbxReader,
    *,
    groupby: str = "cluster",
    genes: Sequence[str | int] | None = None,
    min_count: float = 0.5,
) -> dict[str, Any]:
    """Compute exact per-group pseudobulk summaries directly from a `.pbx` source.

    Returns a dict with:
    - `groups`: sorted group labels
    - `n_cells`: array `(n_groups,)` of cells per group
    - `gene_names`, `gene_ids`: feature lists `(n_genes,)`
    - `sum`: float64 `(n_groups, n_genes)` raw count sums
    - `detected`: int64 `(n_groups, n_genes)` cells with `count > min_count`
    - `detect_frac`: float64 `(n_groups, n_genes)` detection fraction per group
    - `mean_log1p_1e4`: float64 `(n_groups, n_genes)` mean of `ln(1 + 1e4 * c / total_counts)`
    """
    ds = load_pbx_counts(source, genes=genes)
    assert ds.counts is not None
    X = ds.counts.tocsr()
    if groupby in ds.obs:
        labels = np.asarray(ds.obs[groupby], dtype=object).astype(str)
    elif groupby == "all":
        labels = np.full(ds.n_cells, "all", dtype=object)
    else:
        raise KeyError(f"Cell column {groupby!r} not found in PBX obs (available: {sorted(ds.obs.keys())})")

    groups = sorted(set(labels.tolist()))
    g_to_i = {g: i for i, g in enumerate(groups)}
    codes = np.fromiter((g_to_i[s] for s in labels), dtype=np.int64, count=ds.n_cells)
    n_g = len(groups)

    # Full-cell totals: prefer `cell/total_counts` (fractional RNA sums), then `cell/n_umis` (spatial slides),
    # before falling back to row sums of the loaded matrix X.
    if "total_counts" in ds.obs:
        cell_totals = np.asarray(ds.obs["total_counts"], dtype=np.float64)
    elif "n_umis" in ds.obs:
        cell_totals = np.asarray(ds.obs["n_umis"], dtype=np.float64)
    else:
        cell_totals = np.asarray(X.sum(axis=1), dtype=np.float64).ravel()

    G = sparse.csr_matrix(
        (np.ones(ds.n_cells, dtype=np.float64), (codes, np.arange(ds.n_cells, dtype=np.int32))),
        shape=(n_g, ds.n_cells),
    )
    n_cells_grp = np.bincount(codes, minlength=n_g).astype(np.int64)
    sum_mat = np.asarray((G @ X.astype(np.float64)).todense(), dtype=np.float64)

    X_det = sparse.csr_matrix(
        ((X.data > min_count).astype(np.float64), X.indices.copy(), X.indptr.copy()),
        shape=X.shape,
    )
    X_det.eliminate_zeros()
    det_mat = np.asarray((G @ X_det).todense(), dtype=np.int64)
    det_frac = det_mat / np.maximum(n_cells_grp[:, None], 1)

    inv_tot = np.where(cell_totals > 0.0, 1e4 / np.maximum(cell_totals, 1e-12), 0.0)
    row_rep = np.repeat(np.arange(ds.n_cells, dtype=np.int32), np.diff(X.indptr))
    log_data = np.log1p(X.data.astype(np.float64) * inv_tot[row_rep])
    X_log = sparse.csr_matrix((log_data, X.indices.copy(), X.indptr.copy()), shape=X.shape)
    mean_log = np.asarray((G @ X_log).todense(), dtype=np.float64) / np.maximum(n_cells_grp[:, None], 1)

    return {
        "groups": groups,
        "n_cells": n_cells_grp,
        "gene_names": ds.gene_names,
        "gene_ids": ds.gene_ids,
        "sum": sum_mat,
        "detected": det_mat,
        "detect_frac": det_frac,
        "mean_log1p_1e4": mean_log,
        "meta": ds.meta,
    }


__all__ = [
    "PbxError",
    "PbxReader",
    "PbxDataset",
    "is_pbx_source",
    "read_pbx",
    "load_pbx_counts",
    "load_cell_matrix",
    "pbx_to_cell_matrix_tsv",
    "pseudobulk_from_pbx",
]
