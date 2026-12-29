"""Zero-dependency reader for Panbiota cell files (.pbx, version 1).

Implements the PBX1 v1 binary specification using only Python's standard
library (`zlib`, `struct`, `json`, `base64`, `urllib.request`) plus `numpy`
and `scipy.sparse` (both already core WEFT dependencies), with optional
Zstandard acceleration (`compression.zstd` on Python 3.14+ or `zstandard`)
for cell chunks and a pure-stdlib deflate-raw gene-shard fallback.

Key guarantees:
- Works identically on local paths (`str | os.PathLike`) and HTTP(S) Range URLs
  (case-insensitive scheme, HTTP 206 Partial Content + HTTP 200 OK slicing,
  http/https-only redirects, and remote/local `file_length` truncation checks).
- Checks CRC-32 checksums on header, directory, every block, every gene shard,
  and every cell chunk; validates all shard tables, offsets, category codes,
  and unsigned sparse indices before casting to `int32`.
- Explicitly strips all held-back v1.0.0 flow/pseudotime blocks and `meta.flow`.
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import struct
import urllib.parse
import urllib.request
import zlib
from typing import Any, Iterator, Sequence

import numpy as np
from scipy import sparse

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")
_HELD_BACK_BLOCKS = frozenset({
    "cell/pseudotime",
    "cell/flow",
    "cell/branch",
    "cell/fates",
    "cell/fate_entropy",
    "cell/cyclic_phase",
    "cell/growth_rate",
})


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, or fails CRC-32 verification."""


def _is_http_url(s: str) -> bool:
    return s.lower().startswith(("http://", "https://"))


def is_pbx_source(obj: Any) -> bool:
    """Return True when `obj` is a `PbxReader`, `.pbx` path/URL, or local file with PBX1 magic."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not _is_http_url(s) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if raw_size < 0:
        raise PbxError(f"Negative unpacked block length {raw_size}")
    if codec == CODEC_NONE:
        out = bytes(data)
    elif codec == CODEC_DEFLATE:
        try:
            out = zlib.decompress(data, -15, raw_size or 1)
        except zlib.error as exc:
            raise PbxError(f"Deflate decompression failed: {exc}") from exc
    elif codec == CODEC_ZSTD:
        out = None
        try:
            from compression import zstd as _py_zstd
            out = _py_zstd.decompress(data)
        except Exception:
            pass
        if out is None:
            try:
                import zstandard
            except ImportError as exc:
                raise PbxError(
                    "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                    "(or Python 3.14 `compression.zstd`); install `zstandard` or use `read_counts_csr()` "
                    "which falls back automatically to deflate-raw gene shards."
                ) from exc
            try:
                out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
            except Exception as exc:
                raise PbxError(f"Zstandard decompression failed: {exc}") from exc
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    n = buf.size // w
    if n * w != buf.size:
        raise PbxError(f"Shuffled buffer size {buf.size} is not a multiple of itemsize {w}")
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    if not isinstance(spec, dict):
        raise PbxError("Malformed PBX array spec (expected object)")
    try:
        at, size = int(spec["at"]), int(spec["bytes"])
        dtype_name = spec["dtype"]
        shape = spec["shape"]
        name = str(spec.get("name", "?"))
    except (KeyError, TypeError, ValueError) as exc:
        raise PbxError(f"Malformed PBX array spec: {exc}") from exc
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"{name}: slice [{at}:{at + size}] out of bounds for {len(raw)} bytes")
    if dtype_name == "utf8":
        try:
            n = int(shape[0])
            text = raw[at : at + size].decode("utf-8")
        except (IndexError, TypeError, ValueError, UnicodeDecodeError) as exc:
            raise PbxError(f"{name}: invalid utf8 array: {exc}") from exc
        out = text.split("\n") if n else []
        if len(out) != n:
            raise PbxError(f"{name}: decoded {len(out)} strings, expected {n}")
        return out
    if dtype_name not in DTYPES:
        raise PbxError(f"{name}: unsupported PBX array dtype {dtype_name!r}")
    dt = np.dtype(DTYPES[dtype_name])
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    try:
        return arr.reshape(shape).copy()
    except (TypeError, ValueError) as exc:
        raise PbxError(f"{name}: cannot reshape {arr.size} elements to {shape!r}: {exc}") from exc


def _validate_category_codes(arr: np.ndarray, cats: Sequence[Any], name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray) or not np.issubdtype(arr.dtype, np.integer):
        raise PbxError(f"{name}: categorical block requires integer codes")
    n_cats = len(cats)
    if arr.size:
        lo = int(arr.min())
        hi = int(arr.max())
        if lo < 0 or hi >= n_cats:
            raise PbxError(f"{name}: category code out of range [{lo}, {hi}] for {n_cats} categories")
    return arr


def _validate_categories_list(cats: Any, name: str) -> list[Any]:
    if not isinstance(cats, list):
        raise PbxError(f"{name}: 'categories' must be a list, got {type(cats).__name__}")
    return cats


def _apply_categories(arr: np.ndarray, cats: Any, name: str) -> np.ndarray:
    cat_list = _validate_categories_list(cats, name)
    codes = _validate_category_codes(arr, cat_list, name)
    return np.asarray(cat_list, dtype=object)[codes]


def _validate_shard_table(t: Any, n_rows: int, label: str) -> tuple[list[int], int, int]:
    if not isinstance(t, dict):
        raise PbxError(f"Malformed PBX {label} table (expected object)")
    try:
        starts = [int(x) for x in t["start"]]
        width = int(t["index_width"])
        codec = int(t["codec"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PbxError(f"Malformed PBX {label} table header: {exc}") from exc
    if width not in (2, 4):
        raise PbxError(f"Unsupported PBX {label} index_width {width}")
    if len(starts) < 1 or starts[0] != 0 or starts[-1] != n_rows:
        raise PbxError(f"Invalid PBX {label} start boundaries {starts[:2]}..{starts[-1:] if starts else []} for {n_rows} rows")
    for i in range(len(starts) - 1):
        if starts[i] > starts[i + 1]:
            raise PbxError(f"Non-monotone PBX {label} start array at index {i}: {starts[i]} > {starts[i + 1]}")
    n_shards = len(starts) - 1
    for key in ("offset", "size", "raw", "values", "crc"):
        arr = t.get(key)
        if not isinstance(arr, list) or len(arr) != n_shards:
            raise PbxError(f"PBX {label}.{key} length mismatch (expected {n_shards})")
        if key != "crc":
            for idx_k, v in enumerate(arr):
                try:
                    iv = int(v)
                except (TypeError, ValueError) as exc:
                    raise PbxError(f"Invalid PBX {label}.{key}[{idx_k}]: {exc}") from exc
                if iv < 0:
                    raise PbxError(f"Negative PBX {label}.{key}[{idx_k}] = {iv}")
    return starts, width, codec


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray, *, axis_limit: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0:
        raise PbxError(f"Negative shard dimensions rows={rows} nnz={nnz}")
    if width not in (2, 4):
        raise PbxError(f"Unsupported .pbx shard index_width {width}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    if q + nnz > b.size:
        raise PbxError(f"Truncated .pbx shard payload: {b.size} bytes < required {q + nnz}")
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    if int(sizes.sum(dtype=np.uint64)) != nnz:
        raise PbxError(f"Shard row sizes sum {int(sizes.sum(dtype=np.uint64))} != directory values {nnz}")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    index = np.cumsum(gaps, dtype=dt)
    if index.size:
        # Validate on unsigned integer BEFORE casting to signed int32 (prevents >=2^31 wrap & OOB writes!)
        max_idx = int(index.max())
        if max_idx >= axis_limit or max_idx >= 0x80000000:
            raise PbxError(f"PBX shard index {max_idx} out of bounds for axis limit {axis_limit}")
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    n_esc = int(np.count_nonzero(codes == ESCAPE))
    esc_bytes = b.size - (q + nnz)
    if esc_bytes != 4 * n_esc:
        raise PbxError(f"Shard escape payload {esc_bytes} bytes != 4 * {n_esc}")
    if n_esc:
        values[codes == ESCAPE] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, index.astype(np.int32, copy=False), values


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")
        self.size: int | None = os.fstat(self._fh.fileno()).st_size

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _SafeHttpRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Restrict HTTP redirects strictly to http:// and https:// schemes."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        scheme = urllib.parse.urlsplit(newurl).scheme.lower()
        if scheme not in ("http", "https"):
            raise PbxError(f"Disallowed redirect scheme {scheme!r} for PBX URL")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_HTTP_OPENER = urllib.request.build_opener(_SafeHttpRedirectHandler())


class _HttpRangeSource:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout
        self.size: int | None = None

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with _HTTP_OPENER.open(req, timeout=self.timeout) as resp:
            status = getattr(resp, "status", None)
            if status == 206:
                cr = resp.headers.get("Content-Range", "")
                if "/" in cr:
                    tot_s = cr.rsplit("/", 1)[-1].strip()
                    if tot_s.isdigit():
                        self.size = int(tot_s)
            elif status == 200:
                cl = resp.headers.get("Content-Length", "")
                if cl.isdigit():
                    self.size = int(cl)
            data = resp.read()
            if status == 200:
                if self.size is None:
                    self.size = len(data)
                return data[offset : offset + length]
            return data

    def close(self) -> None:
        pass


class PbxReader:
    """Zero-dependency reader for PBX v1 (.pbx) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str], *, timeout: float = 60.0):
        s = os.fspath(source)
        self.path = s
        self._source: _FileSource | _HttpRangeSource = (
            _HttpRangeSource(s, timeout=timeout)
            if _is_http_url(s)
            else _FileSource(s)
        )
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, header_len = int(h[1]), int(h[2])
            self.flags, self.n_cells, self.n_genes = int(h[3]), int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            if header_len != HEADER_LENGTH:
                raise PbxError(f"Unexpected PBX header_length {header_len} (expected {HEADER_LENGTH})")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            if self._source.size is not None and self._source.size < self.file_length:
                raise PbxError(
                    f"Truncated PBX file: size {self._source.size} < header file_length {self.file_length}"
                )
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            raw_dir = _decompress(packed, CODEC_DEFLATE, dir_raw)
            try:
                parsed_dir = json.loads(raw_dir.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise PbxError(f"Corrupt PBX directory JSON: {exc}") from exc
            if not isinstance(parsed_dir, dict):
                raise PbxError(f"Invalid PBX directory root type {type(parsed_dir).__name__} (expected dict)")
            self.directory: dict[str, Any] = parsed_dir
            raw_meta = self.directory.get("meta", {})
            if not isinstance(raw_meta, dict):
                raise PbxError("Invalid PBX directory 'meta' field (expected dict)")
            self.meta: dict[str, Any] = dict(raw_meta)
            self.meta.pop("flow", None)
            raw_blocks = self.directory.get("blocks", [])
            if not isinstance(raw_blocks, list):
                raise PbxError("Invalid PBX directory 'blocks' field (expected list)")
            self.blocks: dict[str, dict[str, Any]] = {}
            for b in raw_blocks:
                if not isinstance(b, dict) or "name" not in b:
                    raise PbxError("Malformed PBX block entry in directory")
                bname = str(b["name"])
                if bname in _HELD_BACK_BLOCKS or str(b.get("source", "")).startswith(_HELD_BACK_PREFIXES):
                    continue
                self.blocks[bname] = b
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c is not None:
                if not isinstance(c, dict) or "dictionary" not in c:
                    raise PbxError("Malformed PBX 'counts' section in directory")
                try:
                    raw_dict = base64.b64decode(c["dictionary"], validate=True)
                except (TypeError, ValueError, binascii.Error) as exc:
                    raise PbxError(f"Malformed PBX count dictionary base64: {exc}") from exc
                if len(raw_dict) % 4 != 0:
                    raise PbxError(f"PBX count dictionary byte length {len(raw_dict)} is not a multiple of 4")
                d = np.frombuffer(raw_dict, "<f4")
                if d.size > 255:
                    raise PbxError(f"PBX count dictionary length {d.size} exceeds 255")
                self._lut[: d.size] = d
            self._gene_names_cache: list[str] | None = None
            self._gene_ids_cache: list[str] | None = None
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0:
            raise PbxError(f"Invalid PBX fetch range offset={offset} size={size}")
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        try:
            rel_off = int(b["offset"])
            sz = int(b["size"])
            crc = int(b["crc"])
            codec = int(b["codec"])
            raw_sz = int(b["raw"])
            arrays = b["arrays"]
        except (KeyError, TypeError, ValueError) as exc:
            raise PbxError(f"Malformed metadata on block {name!r}: {exc}") from exc
        if rel_off < 0 or sz < 0 or not isinstance(arrays, list):
            raise PbxError(f"Invalid offset/size/arrays on block {name!r}")
        packed = self._fetch(self.data_offset + rel_off, sz)
        if (zlib.crc32(packed) & 0xFFFFFFFF) != crc:
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, codec, raw_sz)
        if not arrays:
            raise PbxError(f"Block {name!r} has empty arrays list")
        out: dict[str, Any] = {}
        for a in arrays:
            if not isinstance(a, dict) or not isinstance(a.get("name"), str):
                raise PbxError(f"Malformed array entry in block {name!r}")
            out[a["name"]] = _decode_array(raw, a)
        return out

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if self._gene_names_cache is None:
            if "gene/name" in self.blocks:
                self._gene_names_cache = list(next(iter(self._read_block("gene/name").values())))
            else:
                self._gene_names_cache = [f"gene_{i}" for i in range(self.n_genes)]
        return list(self._gene_names_cache)

    def gene_ids(self) -> list[str]:
        if self._gene_ids_cache is None:
            if "gene/id" in self.blocks:
                self._gene_ids_cache = list(next(iter(self._read_block("gene/id").values())))
            else:
                self._gene_ids_cache = self.gene_names()
        return list(self._gene_ids_cache)

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            return list(next(iter(self._read_block("cell/barcode").values())))
        return [str(i) for i in range(self.n_cells)]

    def xy(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/xy").values())) if "cell/xy" in self.blocks else None

    def spatial(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/spatial").values())) if "cell/spatial" in self.blocks else None

    def latent(self) -> np.ndarray | None:
        return next(iter(self._read_block("latent").values())) if "latent" in self.blocks else None

    def cell_column(self, name: str) -> Any:
        b = self.blocks[f"cell/{name}"]
        arr = next(iter(self._read_block(b["name"]).values()))
        if "categories" in b:
            return _apply_categories(arr, b["categories"], b["name"])
        return arr

    def _read_gene_shard(self, shard_idx: int) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
        c = self.directory.get("counts")
        if not isinstance(c, dict) or "genes" not in c:
            raise PbxError("PBX file lacks 'counts.genes' shard table")
        t = c["genes"]
        starts, width, codec = _validate_shard_table(t, self.n_genes, "counts.genes")
        if shard_idx < 0 or shard_idx >= len(starts) - 1:
            raise PbxError(f"Gene shard index {shard_idx} out of range [0, {len(starts) - 1})")
        a, b = starts[shard_idx], starts[shard_idx + 1]
        packed = self._fetch(self.data_offset + int(t["offset"][shard_idx]), int(t["size"][shard_idx]))
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][shard_idx]):
            raise PbxError(f"CRC-32 mismatch on gene shard {shard_idx}")
        raw = _decompress(packed, codec, int(t["raw"][shard_idx]))
        sizes, idx, vals = _decode_shard(
            raw, b - a, int(t["values"][shard_idx]), width, self._lut, axis_limit=self.n_cells
        )
        return a, b, sizes, idx, vals

    def resolve_gene_indices(self, genes: Sequence[str | int]) -> list[int]:
        """Resolve gene names, gene IDs, or integer indices to 0-based gene row indices."""
        names = self.gene_names()
        ids = self.gene_ids()
        by_name: dict[str, int] = {}
        for i, nm in enumerate(names):
            by_name.setdefault(nm, i)
        by_id: dict[str, int] = {}
        for i, gid in enumerate(ids):
            by_id.setdefault(gid, i)
        out: list[int] = []
        for g in genes:
            if isinstance(g, (int, np.integer)):
                gi = int(g)
                if gi < 0 or gi >= self.n_genes:
                    raise KeyError(f"Gene index {gi} out of range [0, {self.n_genes})")
                out.append(gi)
            else:
                gs = str(g)
                if gs in by_name:
                    out.append(by_name[gs])
                elif gs in by_id:
                    out.append(by_id[gs])
                else:
                    raise KeyError(f"Gene {gs!r} not found in PBX gene/name or gene/id")
        return out

    def read_gene(self, gene: str | int) -> tuple[np.ndarray, np.ndarray]:
        """Read a single gene's sparse `(cell_indices, values)` directly from its gene shard."""
        gi = self.resolve_gene_indices([gene])[0]
        c = self.directory.get("counts")
        if not c or "genes" not in c:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        starts, _, _ = _validate_shard_table(c["genes"], self.n_genes, "counts.genes")
        shard_idx = int(np.searchsorted(starts, gi, side="right")) - 1
        a, _, sizes, idx, vals = self._read_gene_shard(shard_idx)
        rel = gi - a
        off = int(sizes[:rel].sum(dtype=np.int64))
        cnt = int(sizes[rel])
        return idx[off : off + cnt].copy(), vals[off : off + cnt].copy()

    def read_genes_csr(self, genes: Sequence[str | int]) -> tuple[sparse.csr_matrix, list[int]]:
        """Read a subset of genes directly from deflate-raw gene shards as `(n_cells, len(genes))` CSR."""
        g_indices = self.resolve_gene_indices(genes)
        m = len(g_indices)
        c = self.directory.get("counts")
        if not c or "genes" not in c or m == 0:
            return sparse.csr_matrix((self.n_cells, m), dtype=np.float32), g_indices
        starts, _, _ = _validate_shard_table(c["genes"], self.n_genes, "counts.genes")
        by_shard: dict[int, list[tuple[int, int]]] = {}
        for out_col, gi in enumerate(g_indices):
            si = int(np.searchsorted(starts, gi, side="right")) - 1
            by_shard.setdefault(si, []).append((out_col, gi))
        col_idx_parts: list[np.ndarray] = [np.empty(0, dtype=np.int32)] * m
        col_val_parts: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * m
        for si, items in sorted(by_shard.items()):
            a, _, sizes, idx, vals = self._read_gene_shard(si)
            offsets = np.empty(sizes.size + 1, dtype=np.int64)
            offsets[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=offsets[1:])
            for out_col, gi in items:
                rel = gi - a
                s0, s1 = int(offsets[rel]), int(offsets[rel + 1])
                col_idx_parts[out_col] = idx[s0:s1].copy()
                col_val_parts[out_col] = vals[s0:s1].copy()
        indptr = np.empty(m + 1, dtype=np.int64)
        indptr[0] = 0
        for col, part in enumerate(col_idx_parts):
            indptr[col + 1] = indptr[col] + part.size
        indices = np.concatenate(col_idx_parts) if indptr[-1] else np.empty(0, dtype=np.int32)
        data = np.concatenate(col_val_parts) if indptr[-1] else np.empty(0, dtype=np.float32)
        return sparse.csc_matrix((data, indices, indptr), shape=(self.n_cells, m)).tocsr(), g_indices

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield `(row_start, row_end, indptr, indices, data)` CSR chunks over cells."""
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        starts, width, codec = _validate_shard_table(t, self.n_cells, "counts.cells")
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(
                raw, b - a, int(t["values"][i]), width, self._lut, axis_limit=self.n_genes
            )
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx, vals

    def read_counts_csr(self, *, force_gene_fallback: bool = False) -> sparse.csr_matrix:
        """Return full `(n_cells, n_genes)` float32 `scipy.sparse.csr_matrix`."""
        c = self.directory.get("counts")
        if not c:
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        t_cells = c.get("cells")
        can_use_cells = (
            not force_gene_fallback
            and t_cells is not None
            and isinstance(t_cells, dict)
            and (int(t_cells.get("codec", -1)) != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            starts, _, _ = _validate_shard_table(t_cells, self.n_cells, "counts.cells")
            total_nnz = int(sum(int(v) for v in t_cells["values"]))
            indptr = np.zeros(self.n_cells + 1, dtype=np.int64)
            indices = np.empty(total_nnz, dtype=np.int32)
            data = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = sub_val.size
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                indices[pos : pos + nnz] = sub_idx
                data[pos : pos + nnz] = sub_val
                pos += nnz
            return sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))

        # Pure-stdlib fallback via deflate-raw gene shards (zero external dependencies)
        if "genes" not in c:
            raise PbxError("PBX counts directory lacks both readable cell chunks and gene shards")
        t_genes = c["genes"]
        starts, _, _ = _validate_shard_table(t_genes, self.n_genes, "counts.genes")
        total_nnz = int(sum(int(v) for v in t_genes["values"]))
        g_indptr = np.zeros(self.n_genes + 1, dtype=np.int64)
        g_indices = np.empty(total_nnz, dtype=np.int32)
        g_data = np.empty(total_nnz, dtype=np.float32)
        pos = 0
        for i in range(len(starts) - 1):
            a, b, sizes, idx, vals = self._read_gene_shard(i)
            nnz = vals.size
            np.cumsum(sizes, dtype=np.int64, out=g_indptr[a + 1 : b + 1])
            g_indptr[a + 1 : b + 1] += pos
            g_indices[pos : pos + nnz] = idx
            g_data[pos : pos + nnz] = vals
            pos += nnz
        return sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()

    def to_dict(self, *, load_counts: bool = True, genes: Sequence[str | int] | None = None) -> dict[str, Any]:
        """Return a plain dict `{X, barcodes, obs, var, obsm, uns, shape}` usable without `anndata` or `pandas`."""
        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                obs[col] = _apply_categories(arr, b["categories"], b["name"])
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat

        all_names = self.gene_names()
        all_ids = self.gene_ids()
        svg = self._read_block("gene/svg") if "gene/svg" in self.blocks else None
        svg_cats = self.blocks["gene/svg"].get("categories") if "gene/svg" in self.blocks else None
        detected = next(iter(self._read_block("gene/detected").values())) if "gene/detected" in self.blocks else None

        if svg is not None and ("qval" not in svg or "category" not in svg):
            raise PbxError("Block 'gene/svg' missing required 'qval' or 'category' array")
        if genes is not None:
            if load_counts:
                X, sel = self.read_genes_csr(genes)
            else:
                sel = self.resolve_gene_indices(genes)
                X = None
            sel_arr = np.asarray(sel, dtype=np.intp)
            g_names = [all_names[i] for i in sel]
            g_ids = [all_ids[i] for i in sel]
            var: dict[str, Any] = {"gene_name": g_names, "gene_id": g_ids}
            if detected is not None:
                var["detected"] = detected[sel_arr]
            if svg is not None:
                var["svg_qval"] = svg["qval"][sel_arr]
                cat_arr = svg["category"][sel_arr]
                var["svg_category"] = _apply_categories(cat_arr, svg_cats, "gene/svg") if svg_cats is not None else cat_arr
            shape = (self.n_cells, len(sel))
        else:
            X = self.read_counts_csr() if load_counts else None
            var = {"gene_name": all_names, "gene_id": all_ids}
            if detected is not None:
                var["detected"] = detected
            if svg is not None:
                var["svg_qval"] = svg["qval"]
                cat_arr = svg["category"]
                var["svg_category"] = _apply_categories(cat_arr, svg_cats, "gene/svg") if svg_cats is not None else cat_arr
            shape = (self.n_cells, self.n_genes)

        return {
            "X": X,
            "barcodes": self.barcodes(),
            "obs": obs,
            "var": var,
            "obsm": obsm,
            "uns": {"pbx": dict(self.meta)},
            "shape": shape,
        }

    def to_anndata(self, *, load_counts: bool = True, genes: Sequence[str | int] | None = None):
        """Materialize as an `anndata.AnnData` preserving exact `.pbx` category ordering (requires `anndata`/`pandas`)."""
        import anndata as ad
        import pandas as pd

        obs_df: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                cat_list = _validate_categories_list(b["categories"], b["name"])
                codes = _validate_category_codes(arr, cat_list, b["name"])
                obs_df[col] = pd.Categorical.from_codes(codes, cat_list)
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs_df[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat

        all_names = self.gene_names()
        all_ids = self.gene_ids()
        svg = self._read_block("gene/svg") if "gene/svg" in self.blocks else None
        svg_cats = self.blocks["gene/svg"].get("categories") if "gene/svg" in self.blocks else None
        detected = next(iter(self._read_block("gene/detected").values())) if "gene/detected" in self.blocks else None

        if genes is not None:
            if load_counts:
                X, sel = self.read_genes_csr(genes)
            else:
                sel = self.resolve_gene_indices(genes)
                X = None
            g_names = [all_names[i] for i in sel]
            g_ids = [all_ids[i] for i in sel]
        else:
            X = self.read_counts_csr() if load_counts else None
            sel = None
            g_names, g_ids = all_names, all_ids

        sel_arr = np.asarray(sel, dtype=np.intp) if sel is not None else None
        var_df: dict[str, Any] = {"gene_name": g_names}
        if detected is not None:
            var_df["detected"] = detected[sel_arr] if sel_arr is not None else detected
        if svg is not None:
            if "qval" not in svg or "category" not in svg:
                raise PbxError("Block 'gene/svg' missing required 'qval' or 'category' array")
            var_df["svg_qval"] = svg["qval"][sel_arr] if sel_arr is not None else svg["qval"]
            cat_arr = svg["category"][sel_arr] if sel_arr is not None else svg["category"]
            if svg_cats is not None:
                cat_list = _validate_categories_list(svg_cats, "gene/svg")
                codes = _validate_category_codes(cat_arr, cat_list, "gene/svg")
                var_df["svg_category"] = pd.Categorical.from_codes(codes, cat_list)
            else:
                var_df["svg_category"] = pd.Categorical(cat_arr)

        a = ad.AnnData(
            X=X,
            obs=pd.DataFrame(obs_df, index=pd.Index(self.barcodes(), name="barcode")),
            var=pd.DataFrame(var_df, index=pd.Index(g_ids, name="gene_id")),
            obsm=obsm,
        )
        a.uns["pbx"] = {k: v for k, v in self.meta.items() if isinstance(v, (str, int, float))}
        return a
