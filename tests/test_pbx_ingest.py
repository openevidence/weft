"""Self-contained offline tests for WEFT Panbiota (.pbx v1) single-cell ingestion."""
from __future__ import annotations

import base64
import http.server
import json
import os
import struct
import threading
import zlib
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from scipy import sparse

import weft
from weft._pbx import (
    CODEC_DEFLATE,
    CODEC_NONE,
    CODEC_ZSTD,
    ESCAPE,
    HEADER,
    HEADER_LENGTH,
    MAGIC,
    PbxError,
    PbxReader,
    _HttpRangeSource,
)
from weft.cli import main as cli_main


def _shuffle(arr: np.ndarray) -> bytes:
    w = arr.dtype.itemsize
    if w == 1:
        return arr.tobytes()
    b = np.frombuffer(np.ascontiguousarray(arr).tobytes(), dtype=np.uint8)
    return b.reshape(-1, w).T.reshape(-1).tobytes()


def _deflate_raw(data: bytes) -> bytes:
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return comp.compress(data) + comp.flush()


def _encode_shard(mat_csr: sparse.csr_matrix, row_start: int, row_end: int, width: int, val_to_code: dict[float, int]) -> bytes:
    sub = mat_csr[row_start:row_end]
    sizes = np.diff(sub.indptr).astype("<u4")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    idx = sub.indices.astype(dt)
    gaps = np.empty_like(idx)
    if idx.size:
        gaps[0] = idx[0]
        if idx.size > 1:
            gaps[1:] = idx[1:] - idx[:-1]
    codes = np.empty(idx.size, dtype=np.uint8)
    escapes: list[float] = []
    for k, v in enumerate(sub.data.astype(np.float32)):
        fv = float(v)
        c = val_to_code.get(fv, ESCAPE)
        codes[k] = c
        if c == ESCAPE:
            escapes.append(fv)
    esc_bytes = _shuffle(np.asarray(escapes, dtype="<f4")) if escapes else b""
    return _shuffle(sizes) + _shuffle(gaps) + codes.tobytes() + esc_bytes


def _pack_pbx(directory: dict, payload: bytes, n_cells: int, n_genes: int, front_hint: int | None = None) -> bytes:
    dir_raw = json.dumps(directory, separators=(",", ":")).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    dir_offset = HEADER_LENGTH
    data_offset = ((dir_offset + len(dir_packed) + 7) // 8) * 8
    pad = b"\x00" * (data_offset - (dir_offset + len(dir_packed)))
    file_length = data_offset + len(payload)
    front_length = min(file_length, front_hint if front_hint is not None else file_length)
    hdr_prefix = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC, 1, HEADER_LENGTH, 0, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_length, front_length,
    )
    hdr_crc = zlib.crc32(hdr_prefix) & 0xFFFFFFFF
    header = HEADER.pack(
        MAGIC, 1, HEADER_LENGTH, 0, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_length, front_length, hdr_crc,
    )
    return header + dir_packed + pad + payload


def write_synthetic_pbx(
    path: str,
    X: sparse.csr_matrix,
    barcodes: list[str],
    gene_names: list[str],
    gene_ids: list[str],
    clusters: list[str],
    *,
    cell_codec: int = CODEC_DEFLATE,
    index_width: int = 2,
    include_held_back: bool = True,
    total_col_name: str = "total_counts",
    include_svg: bool = False,
    cluster_categories: list[str] | None = None,
) -> None:
    """Write a spec-exact PBX v1 file for offline testing."""
    n_cells, n_genes = X.shape
    X = X.tocsr().astype(np.float32)
    X.sort_indices()

    uniq_vals, counts = np.unique(X.data, return_counts=True)
    order = np.argsort(-counts)
    dict_vals = uniq_vals[order[: min(2, len(uniq_vals))]].astype("<f4")
    val_to_code = {float(v): i for i, v in enumerate(dict_vals)}

    payload = bytearray()
    def _append_block(raw: bytes, codec: int) -> tuple[int, int, int, int]:
        while len(payload) % 8:
            payload.append(0)
        off = len(payload)
        packed = raw if codec == CODEC_NONE else _deflate_raw(raw)
        crc = zlib.crc32(packed) & 0xFFFFFFFF
        payload.extend(packed)
        return off, len(packed), len(raw), crc

    blocks = []

    xy = np.column_stack([np.arange(n_cells, dtype="<f4"), -np.arange(n_cells, dtype="<f4")])
    off, sz, rw, crc = _append_block(_shuffle(xy), CODEC_DEFLATE)
    blocks.append({
        "name": "cell/xy", "type": "view", "codec": CODEC_DEFLATE,
        "offset": off, "size": sz, "raw": rw, "crc": crc,
        "arrays": [{"name": "xy", "dtype": "f32", "shape": [n_cells, 2], "filter": "shuffle", "at": 0, "bytes": rw}],
    })

    cats = list(cluster_categories) if cluster_categories is not None else sorted(set(clusters))
    c_codes = np.asarray([cats.index(c) for c in clusters], dtype=np.uint8)
    off, sz, rw, crc = _append_block(c_codes.tobytes(), CODEC_DEFLATE)
    blocks.append({
        "name": "cell/cluster", "type": "view", "codec": CODEC_DEFLATE,
        "offset": off, "size": sz, "raw": rw, "crc": crc, "categories": cats,
        "arrays": [{"name": "cluster", "dtype": "u8", "shape": [n_cells], "at": 0, "bytes": rw}],
    })

    if total_col_name:
        tot = np.asarray(X.sum(axis=1), dtype="<f4").ravel()
        off, sz, rw, crc = _append_block(_shuffle(tot), CODEC_DEFLATE)
        blocks.append({
            "name": f"cell/{total_col_name}", "type": "column", "codec": CODEC_DEFLATE,
            "offset": off, "size": sz, "raw": rw, "crc": crc,
            "arrays": [{"name": total_col_name, "dtype": "f32", "shape": [n_cells], "filter": "shuffle", "at": 0, "bytes": rw}],
        })

    for bname, aname, strings in [
        ("cell/barcode", "barcode", barcodes),
        ("gene/name", "name", gene_names),
        ("gene/id", "id", gene_ids),
    ]:
        raw_s = "\n".join(strings).encode("utf-8")
        off, sz, rw, crc = _append_block(raw_s, CODEC_DEFLATE)
        blocks.append({
            "name": bname, "type": "column", "codec": CODEC_DEFLATE,
            "offset": off, "size": sz, "raw": rw, "crc": crc,
            "arrays": [{"name": aname, "dtype": "utf8", "shape": [len(strings)], "at": 0, "bytes": rw}],
        })

    if include_svg:
        qvals = np.linspace(0.001, 0.5, n_genes, dtype="<f8")
        scats = ["domain_gradient", "focal_hotspot", "non_svg"]
        scodes = np.asarray([i % len(scats) for i in range(n_genes)], dtype=np.uint8)
        raw_q = _shuffle(qvals)
        raw_svg = raw_q + scodes.tobytes()
        off, sz, rw, crc = _append_block(raw_svg, CODEC_DEFLATE)
        blocks.append({
            "name": "gene/svg", "type": "column", "codec": CODEC_DEFLATE,
            "offset": off, "size": sz, "raw": rw, "crc": crc, "categories": scats,
            "arrays": [
                {"name": "qval", "dtype": "f64", "shape": [n_genes], "filter": "shuffle", "at": 0, "bytes": len(raw_q)},
                {"name": "category", "dtype": "u8", "shape": [n_genes], "at": len(raw_q), "bytes": n_genes},
            ],
        })

    if include_held_back:
        pt = np.linspace(0.0, 1.0, n_cells, dtype="<f4")
        off, sz, rw, crc = _append_block(_shuffle(pt), CODEC_DEFLATE)
        blocks.append({
            "name": "cell/pseudotime", "type": "column", "codec": CODEC_DEFLATE,
            "offset": off, "size": sz, "raw": rw, "crc": crc, "source": "legacy_flow",
            "arrays": [{"name": "pseudotime", "dtype": "f32", "shape": [n_cells], "filter": "shuffle", "at": 0, "bytes": rw}],
        })

    X_g = X.tocsc().T.tocsr()
    X_g.sort_indices()
    g_mid = max(1, n_genes // 2)
    g_starts = [0, g_mid, n_genes] if g_mid < n_genes else [0, n_genes]
    g_meta = {"codec": CODEC_DEFLATE, "index_width": index_width, "start": g_starts, "offset": [], "size": [], "raw": [], "values": [], "crc": []}
    for a, b in zip(g_starts, g_starts[1:]):
        raw_sh = _encode_shard(X_g, a, b, index_width, val_to_code)
        off, sz, rw, crc = _append_block(raw_sh, CODEC_DEFLATE)
        g_meta["offset"].append(off); g_meta["size"].append(sz); g_meta["raw"].append(rw)
        g_meta["values"].append(int(X_g[a:b].nnz)); g_meta["crc"].append(crc)

    c_mid = max(1, n_cells // 2)
    c_starts = [0, c_mid, n_cells] if c_mid < n_cells else [0, n_cells]
    c_meta = {"codec": cell_codec, "index_width": index_width, "start": c_starts, "offset": [], "size": [], "raw": [], "values": [], "crc": []}
    for a, b in zip(c_starts, c_starts[1:]):
        if cell_codec == CODEC_ZSTD:
            raw_sh = b"FAKE_ZSTD_UNREAD_WHEN_FALLING_BACK"
            off, sz, rw, crc = _append_block(raw_sh, CODEC_NONE)
        else:
            raw_sh = _encode_shard(X, a, b, index_width, val_to_code)
            off, sz, rw, crc = _append_block(raw_sh, cell_codec)
        c_meta["offset"].append(off); c_meta["size"].append(sz); c_meta["raw"].append(rw)
        c_meta["values"].append(int(X[a:b].nnz)); c_meta["crc"].append(crc)

    directory = {
        "format": "pbx",
        "version": 1,
        "meta": {
            "accession": "SYNTH001",
            "species": "homo_sapiens",
            "modality": "rna",
            "matrix": "molecule counts",
            "packer": "1.0.0",
            "flow": {"deprecated": True},
        },
        "blocks": blocks,
        "counts": {
            "dictionary": base64.b64encode(dict_vals.tobytes()).decode("ascii"),
            "escape": ESCAPE,
            "genes": g_meta,
            "cells": c_meta,
        },
    }
    Path(path).write_bytes(_pack_pbx(directory, bytes(payload), n_cells, n_genes))


def _sample_matrix():
    X = sparse.csr_matrix(
        np.array([
            [1.0, 0.0, 2.5, 0.0, 7.25, 0.25],
            [0.0, 1.0, 0.0, 3.0, 0.0,  1.0],
            [2.0, 1.0, 0.0, 0.0, 9.5,  0.0],
            [0.0, 0.0, 1.0, 4.0, 0.0,  0.4],
            [1.0, 2.0, 1.0, 0.0, 1.0,  5.0],
            [0.0, 0.0, 0.0, 2.0, 3.5,  0.0],
        ], dtype=np.float32)
    )
    barcodes = [f"CELL_{i}" for i in range(6)]
    gene_names = ["ACTB", "GAPDH", "SOX2", "NANOG", "MYC", "MALAT1"]
    gene_ids = [f"ENSG000000{i}" for i in range(6)]
    clusters = ["A", "A", "A", "B", "B", "B"]
    return X, barcodes, gene_names, gene_ids, clusters


@pytest.mark.parametrize("index_width,cell_codec", [(2, CODEC_DEFLATE), (4, CODEC_NONE)])
def test_pbx_roundtrip_parity_and_held_back_strip(tmp_path, index_width, cell_codec):
    X, barcodes, gnames, gids, clusters = _sample_matrix()
    p = str(tmp_path / f"toy_w{index_width}.pbx")
    write_synthetic_pbx(p, X, barcodes, gnames, gids, clusters, cell_codec=cell_codec, index_width=index_width)

    assert weft.is_pbx_source(p)
    with PbxReader(p) as r:
        assert "cell/pseudotime" not in r.blocks
        assert "flow" not in r.meta
        X_cell = r.read_counts_csr(force_gene_fallback=False)
        X_gene = r.read_counts_csr(force_gene_fallback=True)
        assert (X_cell - X).nnz == 0
        assert (X_gene - X).nnz == 0

        for gi, nm in enumerate(gnames):
            ci, vals = r.read_gene(nm)
            col = X[:, gi].toarray().ravel()
            got = np.zeros(X.shape[0], dtype=np.float32)
            got[ci] = vals
            np.testing.assert_array_equal(got, col)

        sub_csr, sel = r.read_genes_csr(["MYC", gids[0], 3])
        assert sel == [4, 0, 3]
        np.testing.assert_array_equal(sub_csr.toarray(), X[:, [4, 0, 3]].toarray())

        # Open PbxReader works directly in read_pbx / load_cell_matrix without closing caller!
        ds_from_reader = weft.load_cell_matrix(r)
        np.testing.assert_array_equal(ds_from_reader.counts.toarray(), X.toarray())
        assert r.gene_names() == gnames

    ds = weft.read_pbx(p)
    assert ds.n_cells == 6 and ds.n_genes == 6
    assert ds.barcodes == barcodes
    assert ds.gene_names == gnames
    assert ds.gene_ids == gids
    assert ds.clusters.tolist() == clusters
    assert "pseudotime" not in ds.obs
    assert "X_xy" in ds.obsm and ds.obsm["X_xy"].shape == (6, 2)
    np.testing.assert_array_equal(ds.counts.toarray(), X.toarray())


def test_pbx_zstd_absent_falls_back_to_deflate_gene_shards(tmp_path):
    X, barcodes, gnames, gids, clusters = _sample_matrix()
    p = str(tmp_path / "zstd_cell.pbx")
    write_synthetic_pbx(p, X, barcodes, gnames, gids, clusters, cell_codec=CODEC_ZSTD)
    with mock.patch("weft._pbx._has_zstd", return_value=False):
        ds = weft.load_pbx_counts(p)
        np.testing.assert_array_equal(ds.counts.toarray(), X.toarray())


def test_pbx_svg_categories_and_spatial_numis_subset_pseudobulk(tmp_path):
    X, barcodes, gnames, gids, _ = _sample_matrix()
    # Non-lexicographical category order ("2", "10", "1", "unused") + spatial cell/n_umis instead of total_counts!
    clusters = ["2", "2", "10", "10", "1", "1"]
    cats = ["2", "10", "1", "unused"]
    p = str(tmp_path / "spatial.pbx")
    write_synthetic_pbx(
        p, X, barcodes, gnames, gids, clusters,
        total_col_name="n_umis", include_svg=True, cluster_categories=cats,
    )
    ds = weft.read_pbx(p)
    assert ds.var["svg_category"].tolist() == [
        "domain_gradient", "focal_hotspot", "non_svg", "domain_gradient", "focal_hotspot", "non_svg"
    ]
    ds_sub = weft.read_pbx(p, genes=["MYC", "ACTB"])
    assert ds_sub.var["svg_category"].tolist() == ["focal_hotspot", "domain_gradient"]

    # Subset pseudobulk MUST match full-matrix pseudobulk to machine precision using cell/n_umis!
    pb_full = weft.pseudobulk_from_pbx(p, groupby="cluster")
    pb_sub = weft.pseudobulk_from_pbx(p, groupby="cluster", genes=["MYC"])
    np.testing.assert_allclose(pb_sub["mean_log1p_1e4"][:, 0], pb_full["mean_log1p_1e4"][:, 4], rtol=1e-6, atol=1e-6)

    # Also verify exact category order in to_anndata() when anndata/pandas are installed
    try:
        import anndata  # noqa: F401
        import pandas  # noqa: F401
    except ImportError:
        return
    ad_obj = weft.read_pbx(p, as_anndata=True)
    assert list(ad_obj.obs["cluster"].cat.categories) == cats
    assert list(ad_obj.var["svg_category"].cat.categories) == ["domain_gradient", "focal_hotspot", "non_svg"]


def test_pbx_rejects_corruption_truncation_and_adversarial_indices(tmp_path):
    X, barcodes, gnames, gids, clusters = _sample_matrix()
    p = str(tmp_path / "good.pbx")
    write_synthetic_pbx(p, X, barcodes, gnames, gids, clusters)
    raw = bytearray(Path(p).read_bytes())

    for tag, mut, pat in [
        ("bad_magic", lambda b: b.__setitem__(0, b[0] ^ 0xFF), "Not a PBX"),
        ("bad_hcrc", lambda b: b.__setitem__(60, b[60] ^ 0x01), "header CRC"),
        ("trunc", lambda b: b.__delitem__(slice(-5, None)), "Truncated"),
        ("bad_dcrc", lambda b: b.__setitem__(HEADER_LENGTH + 2, b[HEADER_LENGTH + 2] ^ 0xFF), "directory CRC"),
        ("bad_bcrc", lambda b: b.__setitem__(-1, b[-1] ^ 0xFF), "CRC-32 mismatch"),
    ]:
        b = bytearray(raw)
        mut(b)
        fp = str(tmp_path / f"{tag}.pbx")
        Path(fp).write_bytes(b)
        with pytest.raises(PbxError, match=pat):
            weft.read_pbx(fp)

    # Crafted valid-CRC uint32 index >= 2^31 (previously caused SIGSEGV!) and positive OOB index >= n_genes
    for tag, width, bad_idx in [("u32_highbit", 4, 0x80000005), ("u16_oob", 2, 500)]:
        dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
        raw_sh = _shuffle(np.array([1], dtype="<u4")) + _shuffle(np.array([bad_idx], dtype=dt)) + bytes([0])
        packed = _deflate_raw(raw_sh)
        crc = zlib.crc32(packed) & 0xFFFFFFFF
        d = {
            "format": "pbx", "version": 1, "meta": {}, "blocks": [],
            "counts": {
                "dictionary": base64.b64encode(np.array([1.0], dtype="<f4").tobytes()).decode("ascii"),
                "escape": ESCAPE,
                "cells": {"codec": CODEC_DEFLATE, "index_width": width, "start": [0, 1], "offset": [0], "size": [len(packed)], "raw": [len(raw_sh)], "values": [1], "crc": [crc]},
            },
        }
        fp = str(tmp_path / f"{tag}.pbx")
        Path(fp).write_bytes(_pack_pbx(d, packed, n_cells=1, n_genes=2))
        with pytest.raises(PbxError, match="out of bounds"):
            weft.load_pbx_counts(fp)

    # Partial/missing start tables & negative block offset -> PbxError (never uninitialized indptr or IndexError!)
    d_part = {
        "format": "pbx", "version": 1, "meta": {}, "blocks": [],
        "counts": {
            "dictionary": base64.b64encode(np.array([1.0], dtype="<f4").tobytes()).decode("ascii"),
            "escape": ESCAPE,
            "genes": {"codec": CODEC_DEFLATE, "index_width": 2, "start": [0], "offset": [], "size": [], "raw": [], "values": [], "crc": []},
            "cells": {"codec": CODEC_DEFLATE, "index_width": 2, "start": [0, 1], "offset": [0], "size": [0], "raw": [0], "values": [0], "crc": [0]},
        },
    }
    fp_part = str(tmp_path / "partial_starts.pbx")
    Path(fp_part).write_bytes(_pack_pbx(d_part, b"", n_cells=5, n_genes=2))
    with PbxReader(fp_part) as r:
        with pytest.raises(PbxError, match="start boundaries"):
            r.read_gene(0)
        with pytest.raises(PbxError, match="start boundaries"):
            r.read_counts_csr()

    # Malformed directory root ([]), unknown dtype, OOB category code, negative block offset -> PbxError!
    fp_list = str(tmp_path / "list_dir.pbx")
    dir_raw = b"[]"; dir_p = _deflate_raw(dir_raw)
    hdr_p = struct.pack("<8sHHIQIIIIIIQI", MAGIC, 1, HEADER_LENGTH, 0, 1, 1, HEADER_LENGTH, len(dir_p), len(dir_raw), zlib.crc32(dir_p) & 0xFFFFFFFF, ((HEADER_LENGTH + len(dir_p) + 7) // 8) * 8, ((HEADER_LENGTH + len(dir_p) + 7) // 8) * 8, ((HEADER_LENGTH + len(dir_p) + 7) // 8) * 8)
    Path(fp_list).write_bytes(hdr_p + struct.pack("<I", zlib.crc32(hdr_p) & 0xFFFFFFFF) + dir_p + b"\x00" * ((((HEADER_LENGTH + len(dir_p) + 7) // 8) * 8) - HEADER_LENGTH - len(dir_p)))
    with pytest.raises(PbxError, match="directory root type"):
        weft.read_pbx(fp_list)

    # OOB category code (99 >= 2)
    packed_cat = _deflate_raw(bytes([99]))
    d_oob_cat = {
        "format": "pbx", "version": 1, "meta": {},
        "blocks": [{
            "name": "cell/cluster", "type": "view", "codec": CODEC_DEFLATE, "offset": 0,
            "size": len(packed_cat), "raw": 1, "crc": zlib.crc32(packed_cat) & 0xFFFFFFFF, "categories": ["a", "b"],
            "arrays": [{"name": "cluster", "dtype": "u8", "shape": [1], "at": 0, "bytes": 1}],
        }],
    }
    fp_cat = str(tmp_path / "oob_cat.pbx")
    Path(fp_cat).write_bytes(_pack_pbx(d_oob_cat, packed_cat, n_cells=1, n_genes=1))
    with pytest.raises(PbxError, match="category code out of range"):
        weft.read_pbx(fp_cat)


@pytest.mark.parametrize("support_206", [True, False])
def test_pbx_http_range_ingestion_uppercase_and_eof(tmp_path, support_206):
    X, barcodes, gnames, gids, clusters = _sample_matrix()
    p = str(tmp_path / "remote.pbx")
    write_synthetic_pbx(p, X, barcodes, gnames, gids, clusters)
    blob = Path(p).read_bytes()

    class _RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            rng = self.headers.get("Range")
            if support_206 and rng and rng.startswith("bytes="):
                lo_s, hi_s = rng[6:].split("-", 1)
                lo, hi = int(lo_s), min(int(hi_s), len(blob) - 1)
                chunk = blob[lo : hi + 1] if lo < len(blob) else b""
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(blob)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"HTTP://127.0.0.1:{port}/remote.pbx"  # uppercase scheme!
        assert weft.is_pbx_source(url)
        ds = weft.load_pbx_counts(url)
        np.testing.assert_array_equal(ds.counts.toarray(), X.toarray())
        ds_sub = weft.load_pbx_counts(url, genes=["SOX2", "MALAT1"])
        np.testing.assert_array_equal(ds_sub.counts.toarray(), X[:, [2, 5]].toarray())
        # Verify HTTP 200 past-EOF returns empty bytes, never byte 0!
        src = _HttpRangeSource(f"http://127.0.0.1:{port}/remote.pbx")
        assert src.read(len(blob) + 100, 10) == b""
    finally:
        srv.shutdown()
        srv.server_close()


def test_unified_load_cell_matrix_tsv_header_precision_pseudobulk_and_cli(tmp_path, capsys):
    X, barcodes, gnames, gids, clusters = _sample_matrix()
    # Include a high-precision float32 intensity (proteomics-style) to test lossless .9g round-trip!
    X_arr = X.toarray()
    X_arr[0, 4] = np.float32(1234567.25)
    X = sparse.csr_matrix(X_arr, dtype=np.float32)

    p = str(tmp_path / "atlas.pbx")
    write_synthetic_pbx(p, X, barcodes, gnames, gids, clusters)

    tsv_p = str(tmp_path / "cells.tsv")
    n_w = weft.pbx_to_cell_matrix_tsv(p, tsv_p, min_count=0.5)
    assert n_w == int(np.count_nonzero(X.data > 0.5))
    tsv_lines = Path(tsv_p).read_text(encoding="utf-8").splitlines()
    # Must match WEFT C++ cells.hpp:107 header verbatim!
    assert tsv_lines[0] == "cell_barcode\ttranscript_id\tgene_id\tcount"

    ds_tsv = weft.load_cell_matrix(tsv_p)
    ds_pbx = weft.load_cell_matrix(p)
    assert ds_pbx.shape == (6, 6)
    X_exp = X.toarray()
    X_exp[X_exp <= 0.5] = 0.0
    got_tsv = np.zeros_like(X_exp)
    for r, cb in enumerate(ds_tsv.barcodes):
        ri = barcodes.index(cb)
        for c, tid in enumerate(ds_tsv.gene_ids):
            ci = gids.index(tid)
            got_tsv[ri, ci] = ds_tsv.counts[r, c]
    np.testing.assert_array_equal(got_tsv, X_exp)  # exact float32 bit equality via .9g!

    pb = weft.pseudobulk_from_pbx(p, groupby="cluster", min_count=0.5)
    assert pb["groups"] == ["A", "B"]
    assert pb["n_cells"].tolist() == [3, 3]
    np.testing.assert_allclose(pb["sum"][0], X[:3].toarray().sum(axis=0), rtol=1e-6)
    np.testing.assert_allclose(pb["sum"][1], X[3:].toarray().sum(axis=0), rtol=1e-6)
    assert pb["detected"][:, 5].tolist() == [1, 1]

    assert cli_main(["pbx", "inspect", p]) == 0
    out_ins = capsys.readouterr().out
    assert "6 cells x 6 genes" in out_ins and "SYNTH001" in out_ins

    tsv_cli = str(tmp_path / "cli_cells.tsv")
    assert cli_main(["pbx", "to-tsv", p, "-o", tsv_cli, "--genes", "ACTB", "MYC"]) == 0
    pb_cli = str(tmp_path / "cli_pb.tsv")
    assert cli_main(["pbx", "pseudobulk", p, "-o", pb_cli, "--groupby", "cluster"]) == 0
    lines = Path(pb_cli).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 2 * 6


def test_pbx_tsv_gz_roundtrip_empty_genes_and_malformed_schema_json(tmp_path):
    X, barcodes, gnames, gids, clusters = _sample_matrix()
    p = str(tmp_path / "atlas_gz.pbx")
    write_synthetic_pbx(p, X, barcodes, gnames, gids, clusters, include_svg=True)

    # 1. Empty genes=[] indexing safety (including NumPy 1.24-1.26)
    ds_empty = weft.read_pbx(p, genes=[])
    assert ds_empty.shape == (6, 0)
    assert ds_empty.counts.shape == (6, 0)
    assert len(ds_empty.var["svg_category"]) == 0

    # 2. Auto-gzip .tsv.gz export + transparent .tsv.gz load_cell_matrix() parity!
    gz_p = str(tmp_path / "cells.tsv.gz")
    nw = weft.pbx_to_cell_matrix_tsv(p, gz_p, min_count=0.5)
    assert nw == int(np.count_nonzero(X.data > 0.5))
    assert Path(gz_p).read_bytes()[:2] == b"\x1f\x8b"  # true gzip magic!
    ds_gz = weft.load_cell_matrix(gz_p)
    assert ds_gz.counts.nnz == nw

    # 3. Contrived valid-CRC malformed schema JSON (arrays: [123], arrays: [], categories: null) -> PbxError!
    packed_one = _deflate_raw(bytes([0]))
    crc_one = zlib.crc32(packed_one) & 0xFFFFFFFF
    for tag, blk in [
        ("bad_arr_elem", {"name": "cell/x", "type": "column", "codec": CODEC_DEFLATE, "offset": 0, "size": len(packed_one), "raw": 1, "crc": crc_one, "arrays": [123]}),
        ("empty_arrays", {"name": "cell/x", "type": "column", "codec": CODEC_DEFLATE, "offset": 0, "size": len(packed_one), "raw": 1, "crc": crc_one, "arrays": []}),
        ("null_cats", {"name": "cell/cluster", "type": "view", "codec": CODEC_DEFLATE, "offset": 0, "size": len(packed_one), "raw": 1, "crc": crc_one, "categories": None, "arrays": [{"name": "cluster", "dtype": "u8", "shape": [1], "at": 0, "bytes": 1}]}),
    ]:
        fp = str(tmp_path / f"{tag}.pbx")
        Path(fp).write_bytes(_pack_pbx({"format": "pbx", "version": 1, "meta": {}, "blocks": [blk]}, packed_one, 1, 1))
        with pytest.raises(PbxError):
            weft.read_pbx(fp)
