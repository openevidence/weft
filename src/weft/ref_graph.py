"""Reference-guided isoform assembler: unified self-calibrated C++20/OpenMP engine.

All BAM, SAM, CRAM, short-read, long-read, hybrid, annotation-guided (-G GTF/GFF3),
reference-only quantification (-e / -A / -B), and single-cell (--umi / --cell-matrix) inputs
execute the single unified C++20/OpenMP engine in `src/weft/csrc/ref_guided/`, with parallel
BGZF BAM decompression, native multi-threaded htslib CRAM/SAM streaming (zero temporary BAM
files on disk), splice/exon/end/ORF calibration, 7-way Walsh half-split replicability learning,
joint EM quantification, and cross-cell bridge phasing.
"""
from __future__ import annotations

import ctypes
import glob
import gzip
import os
import re
import shutil
import tempfile
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import pysam

from .core import _load_c_lib


@dataclass
class AssembledTranscript:
    transcript_id: str
    gene_id: str
    chrom: str
    strand: str
    exons: List[Tuple[int, int]]  # 1-based inclusive [start, end]
    abundance: float
    tpm: float
    delta_mdl: float
    phasing_certified: bool
    n_unphased_bridges: int
    cross_cell_phased: bool = False
    found_again: float = 1.0  # probability that another sample shows it; beside an annotation, that it is real
    reference_id: str = ""    # the annotated transcript with the same introns, if there is one, and its gene
    ref_gene_id: str = ""
    introns_shown: str = ""   # "3/7": beside an annotation, if the molecules show only 3 of its 7 introns
    fpkm: float = 0.0
    est_counts: float = 0.0
    gene_name: str = ""


_HTSLIB_PATH_CACHE: Optional[str] = None


def _find_htslib_path() -> str:
    """Locate pysam's bundled libchtslib shared library for zero-spill native C++ CRAM/SAM streaming."""
    global _HTSLIB_PATH_CACHE
    if _HTSLIB_PATH_CACHE is not None:
        return _HTSLIB_PATH_CACHE
    pdir = os.path.dirname(os.path.abspath(pysam.__file__))
    candidates = sorted(
        glob.glob(os.path.join(pdir, "libchtslib*.so"))
        + glob.glob(os.path.join(pdir, "libchtslib*.dylib"))
        + glob.glob(os.path.join(pdir, "libchtslib*.pyd"))
    )
    _HTSLIB_PATH_CACHE = candidates[0] if candidates else ""
    return _HTSLIB_PATH_CACHE


def _is_cram_file(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"CRAM"
    except OSError:
        return False


def _is_plain_gzip_not_bgzf(path: str) -> bool:
    """Return True iff `path` is gzip-compressed (1f 8b) and NOT BGZF (which htslib faidx can index natively)."""
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(18)
        if len(hdr) < 2 or hdr[:2] != b"\x1f\x8b":
            return False
        # BGZF sets FLG.FEXTRA (bit 2 = 0x04) and carries subfield ID "BC" with SLEN=2
        if len(hdr) >= 16 and (hdr[3] & 0x04) and hdr[12:14] == b"BC" and hdr[14:16] == b"\x02\x00":
            return False
        return True
    except OSError:
        return False


def _preflight_output_path(path: Optional[str], label: str) -> None:
    """Fail fast before running C++ if an output file path's parent directory is missing, not a directory, or unwritable."""
    if not path or path == "-":
        return
    if os.path.isdir(path):
        raise IsADirectoryError(f"{label} path is an existing directory: {path}")
    parent = os.path.dirname(os.path.abspath(path))
    if not os.path.exists(parent):
        raise FileNotFoundError(f"Output directory for {label} does not exist: {parent}")
    if not os.path.isdir(parent):
        raise NotADirectoryError(f"Output parent for {label} is not a directory: {parent}")
    if not os.access(parent, os.W_OK | os.X_OK):
        raise PermissionError(f"Output directory for {label} is not writable: {parent}")


def _parse_gtf_transcripts(gtf_path: str) -> List[AssembledTranscript]:
    tx_map: Dict[str, AssembledTranscript] = {}
    tx_order: List[str] = []
    attr_re = re.compile(r'(\S+)\s+"([^"]*)"')
    with open(gtf_path, "rb") as probe:
        is_gz = probe.read(2) == b"\x1f\x8b"
    opener = gzip.open if is_gz else open
    with opener(gtf_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            feat = cols[2]
            attrs = dict(attr_re.findall(cols[8]))
            tid = attrs.get("transcript_id", "")
            if not tid:
                continue
            if feat == "transcript":
                tx = AssembledTranscript(
                    transcript_id=tid,
                    gene_id=attrs.get("gene_id", ""),
                    chrom=cols[0],
                    strand=cols[6],
                    exons=[],
                    abundance=float(attrs.get("cov", "0.0")),
                    tpm=float(attrs.get("TPM", "0.0")),
                    delta_mdl=float(attrs.get("delta_mdl", "0.0")),
                    phasing_certified=(attrs.get("phasing_certified", "true") == "true"),
                    n_unphased_bridges=int(attrs.get("unphased_bridges", "0")),
                    cross_cell_phased=(attrs.get("cross_cell_phased", "false") == "true"),
                    found_again=float(attrs.get("found_again", "1.0")),
                    reference_id=attrs.get("reference_id", ""),
                    ref_gene_id=attrs.get("ref_gene_id", ""),
                    introns_shown=attrs.get("introns_shown", ""),
                    fpkm=float(attrs.get("FPKM", "0.0")),
                    est_counts=float(attrs.get("est_counts", "0.0")),
                    gene_name=attrs.get("gene_name", "") or attrs.get("ref_gene_name", ""),
                )
                tx_map[tid] = tx
                tx_order.append(tid)
            elif feat == "exon" and tid in tx_map:
                tx_map[tid].exons.append((int(cols[3]), int(cols[4])))
    out = [tx_map[tid] for tid in tx_order]
    for tx in out:
        tx.exons.sort()
    return out


def assemble_reference(
    bam_paths: Union[str, List[str]],
    out_gtf: str,
    ref_fasta: Optional[str] = None,
    out_fasta: Optional[str] = None,
    stranded: str = "auto",
    use_umi: bool = False,
    umi_tag: str = "UB",
    cb_tag: str = "CB",
    guide_gtf: Optional[str] = None,
    out_cell_matrix: Optional[str] = None,
    backend: str = "auto",
    threads: int = 0,
    estimate_only: bool = False,
    out_gene_abund: Optional[str] = None,
    out_ballgown_dir: Optional[str] = None,
) -> List[AssembledTranscript]:
    """Assemble or quantify transcript isoforms from one or more BAM/CRAM/SAM files.

    Parameters
    ----------
    bam_paths : str or list of str
        One or more alignment files (BAM, CRAM, or SAM; short reads, long reads, or mixed hybrid inputs).
    out_gtf : str
        Output GTF path.
    ref_fasta : str, optional
        Reference genome FASTA (plain or gzipped; chromosomes loaded lazily on demand).
    out_fasta : str, optional
        Optional output transcript FASTA (requires `ref_fasta`).
    stranded : {"auto", "forward", "reverse", "unstranded"}
        Library strandedness (default `"auto"`).
    use_umi : bool
        Enable native C++ exact + Hamming-1 splice-compatible UMI collapse and cross-cell bridge phasing.
    umi_tag, cb_tag : str
        BAM tags for UMI and cell barcode (default `"UB"`, `"CB"`).
    guide_gtf : str, optional
        Optional annotation (`-G`, GTF or GFF3, plain or gzipped).
    out_cell_matrix : str, optional
        Optional output TSV path for sparse per-cell isoform counts (`CB`, `transcript_id`, `gene_id`, `count`).
    backend : str
        Kept for API compatibility (`"auto"` / `"cpp"` / `"python"` all execute the unified C++20 reference-guided engine).
    threads : int
        OpenMP / htslib worker thread count (`0` = all available cores).
    estimate_only : bool
        If True (`-e`), quantify only the transcripts present in `guide_gtf` (preserving exact `gene_id`
        and `transcript_id` across samples with zero novel isoform discovery).
    out_gene_abund : str, optional
        Optional path for StringTie-compatible per-gene abundance TSV (`-A`: Coverage, FPKM, TPM, est_counts).
    out_ballgown_dir : str, optional
        Optional output directory for Ballgown / Bioconductor `tximport(type="stringtie")` tables (`-B`).
    """
    bam_list = [bam_paths] if isinstance(bam_paths, str) else list(bam_paths)
    if not bam_list:
        raise ValueError("At least one BAM/SAM/CRAM input path is required.")
    for bp in bam_list:
        if not os.path.exists(bp):
            raise FileNotFoundError(f"Alignment file not found: {bp}")
    if ref_fasta is not None and not os.path.exists(ref_fasta):
        raise FileNotFoundError(f"Reference FASTA not found: {ref_fasta}")
    if guide_gtf is not None and not os.path.exists(guide_gtf):
        raise FileNotFoundError(f"Guide annotation file not found: {guide_gtf}")
    if estimate_only and guide_gtf is None:
        raise ValueError("-e (--estimate-only) requires -G <annotation.gtf|gff3>.")

    s_map = {"auto": 0, "forward": 1, "reverse": 2, "unstranded": 3}
    if stranded not in s_map:
        raise ValueError(f"Invalid stranded={stranded!r}; expected one of {tuple(s_map)}")
    s_code = s_map[stranded]

    # Fail fast before entering C++ if any requested output file's directory is missing or unwritable
    _preflight_output_path(out_gtf, "output GTF")
    _preflight_output_path(out_fasta, "--out-fasta")
    _preflight_output_path(out_gene_abund, "-A gene abundance")
    _preflight_output_path(out_cell_matrix, "--cell-matrix")
    if out_ballgown_dir and os.path.exists(out_ballgown_dir) and not os.path.isdir(out_ballgown_dir):
        raise NotADirectoryError(f"-B Ballgown output path exists and is not a directory: {out_ballgown_dir}")

    lib = _load_c_lib()
    if lib is None:
        raise RuntimeError("Compiled WEFT C++20 extension (`_weft_core`) is required for reference-guided assembly.")

    has_cram = any(_is_cram_file(p) for p in bam_list)
    tmp_ref_dir: Optional[str] = None
    eff_ref = ref_fasta
    try:
        # htslib's CRAM faidx can index uncompressed FASTA and BGZF (.fa.gz from bgzip),
        # but physically cannot index non-BGZF plain gzip (.fa.gz); transparently unpack ONLY that case!
        if has_cram and ref_fasta is not None and _is_plain_gzip_not_bgzf(ref_fasta):
            tmp_ref_dir = tempfile.mkdtemp(prefix="weft_cram_ref_")
            unpacked = os.path.join(tmp_ref_dir, "ref.fa")
            with gzip.open(ref_fasta, "rb") as src_f, open(unpacked, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=1 << 20)
            eff_ref = unpacked

        htslib_path = _find_htslib_path()
        b_enc = [os.fsencode(p) for p in bam_list]
        b_arr = (ctypes.c_char_p * len(b_enc))(*b_enc)
        out_n = ctypes.c_int(0)
        rc = lib.weft_ref_assemble_v2_c(
            int(len(b_enc)),
            b_arr,
            os.fsencode(out_gtf),
            os.fsencode(eff_ref) if eff_ref else b"",
            os.fsencode(out_fasta) if out_fasta else b"",
            int(s_code),
            int(threads),
            int(1 if use_umi else 0),
            umi_tag.encode("utf-8"),
            cb_tag.encode("utf-8"),
            os.fsencode(guide_gtf) if guide_gtf else b"",
            os.fsencode(out_cell_matrix) if out_cell_matrix else b"",
            int(1 if estimate_only else 0),
            os.fsencode(out_gene_abund) if out_gene_abund else b"",
            os.fsencode(out_ballgown_dir) if out_ballgown_dir else b"",
            os.fsencode(htslib_path) if htslib_path else b"",
            ctypes.byref(out_n),
        )
    finally:
        if tmp_ref_dir is not None:
            shutil.rmtree(tmp_ref_dir, ignore_errors=True)

    detail = ""
    if rc != 0 and hasattr(lib, "weft_ref_last_error"):
        raw_err = lib.weft_ref_last_error()
        if raw_err:
            detail = raw_err.decode("utf-8", errors="replace")

    if rc == -7:
        raise ValueError(detail or "Spliced alignments lack strand information (pass --ref, -G, or --stranded forward|reverse).")
    if rc == -2:
        raise FileNotFoundError(detail or "Could not open input alignment file, reference FASTA, or guide annotation.")
    if rc == -3:
        raise OSError(detail or f"Could not write output file: {out_gtf}")
    if rc in (-4, -5, -6):
        if has_cram and ref_fasta is None:
            raise ValueError(
                "CRAM input requires --ref <genome.fa> matching the CRAM reference sequences "
                f"(underlying error: {detail or 'reference not found'})."
            )
        raise OSError(detail or "Truncated, malformed, or unreadable alignment file.")
    if rc != 0:
        raise RuntimeError(detail or f"weft_ref_assemble_v2_c failed with status {rc}")

    if hasattr(lib, "weft_ref_last_warning"):
        raw_w = lib.weft_ref_last_warning()
        if raw_w:
            wmsg = raw_w.decode("utf-8", errors="replace").strip()
            if wmsg:
                warnings.warn(f"WEFT: {wmsg}", RuntimeWarning, stacklevel=2)
    if out_gtf == "-":
        return []
    return _parse_gtf_transcripts(out_gtf)
