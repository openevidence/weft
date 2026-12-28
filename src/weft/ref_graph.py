"""Reference-guided isoform assembler: unified self-calibrated C++20/OpenMP engine.

All BAM, SAM, CRAM, short-read, long-read, hybrid, annotation-guided (-G), and single-cell
(--umi / --cell-matrix) inputs execute the single unified C++20/OpenMP engine in
`src/weft/csrc/ref_guided/`, with parallel BGZF decompression, splice/exon/end/ORF calibration,
7-way Walsh half-split replicability learning, joint EM quantification, and cross-cell bridge phasing.
"""
from __future__ import annotations

import ctypes
import os
import re
import warnings
import tempfile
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
    reference_id: str = ""  # the annotated transcript with the same introns, if there is one, and its gene
    ref_gene_id: str = ""
    introns_shown: str = ""  # "3/7": beside an annotation, if the molecules show only 3 of its 7 introns


def _is_binary_bam(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def _parse_gtf_transcripts(gtf_path: str) -> List[AssembledTranscript]:
    tx_map: Dict[str, AssembledTranscript] = {}
    tx_order: List[str] = []
    attr_re = re.compile(r'(\S+)\s+"([^"]*)"')
    with open(gtf_path) as f:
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
) -> List[AssembledTranscript]:
    """Assemble full-length transcript isoforms from one or more BAM/SAM/CRAM files.

    Parameters
    ----------
    bam_paths : str or list of str
        One or more alignment files (short reads, long reads, or mixed hybrid inputs together).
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
        Optional annotation (`-G`, GTF, plain or gzipped). It tells which transcripts there may be; which of them are
        there, and which others, the reads must tell. Those of the annotation carry its names (`reference_id`).
    out_cell_matrix : str, optional
        Optional output TSV path for sparse per-cell isoform counts (`CB`, `transcript_id`, `gene_id`, `count`).
    backend : str
        Kept for API compatibility (`"auto"` / `"cpp"` / `"python"` all execute the unified C++20 reference-guided engine).
    threads : int
        OpenMP thread count (`0` = all available cores).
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
        raise FileNotFoundError(f"Guide GTF not found: {guide_gtf}")

    s_map = {"auto": 0, "forward": 1, "reverse": 2, "unstranded": 3}
    if stranded not in s_map:
        raise ValueError(f"Invalid stranded={stranded!r}; expected one of {tuple(s_map)}")
    s_code = s_map[stranded]

    lib = _load_c_lib()
    if lib is None:
        raise RuntimeError("Compiled WEFT C++20 extension (`_weft_core`) is required for reference-guided assembly.")

    temp_dir_obj = None
    eff_ref = ref_fasta
    if ref_fasta is not None and _is_binary_bam(ref_fasta):
        # Gzipped reference FASTA (.fa.gz): stream-decompress into temp uncompressed FASTA for .fai indexing
        import gzip
        import shutil
        temp_dir_obj = tempfile.TemporaryDirectory()
        eff_ref = os.path.join(temp_dir_obj.name, "ref.fa")
        with gzip.open(ref_fasta, "rb") as fin, open(eff_ref, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=1 << 20)

    eff_bams = list(bam_list)
    if any(not _is_binary_bam(bp) for bp in bam_list):
        if temp_dir_obj is None:
            temp_dir_obj = tempfile.TemporaryDirectory()
        eff_bams = []
        for idx_b, bp in enumerate(bam_list):
            if _is_binary_bam(bp):
                eff_bams.append(bp)
            else:
                tbam = os.path.join(temp_dir_obj.name, f"conv_{idx_b}.bam")
                mode_in = "rc" if bp.endswith(".cram") else "r"
                kw = {"reference_filename": ref_fasta} if (mode_in == "rc" and ref_fasta) else {}
                try:
                    with pysam.AlignmentFile(bp, mode_in, **kw) as fin, pysam.AlignmentFile(tbam, "wb", header=fin.header) as fout:
                        for aln in fin:
                            fout.write(aln)
                except Exception as exc:
                    temp_dir_obj.cleanup()
                    raise OSError(f"Failed to read alignment file {bp}: {exc}") from exc
                eff_bams.append(tbam)

    try:
        b_enc = [os.fsencode(p) for p in eff_bams]
        b_arr = (ctypes.c_char_p * len(b_enc))(*b_enc)
        out_n = ctypes.c_int(0)
        rc = lib.weft_ref_assemble_c(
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
            ctypes.byref(out_n),
        )
        if rc == -8:
            # Unsorted BAM or cross-BAM @SQ contig-order mismatch detected in Pass 1:
            # align each discordant BAM's own @SQ subset to first-seen global SN order, then coordinate-sort and retry.
            with tempfile.TemporaryDirectory() as sort_td:
                global_rank: Dict[str, int] = {}
                if len(eff_bams) > 1:
                    all_sns = set()
                    for bp in eff_bams:
                        with pysam.AlignmentFile(bp, "rb", check_sq=False) as fin:
                            for sq in fin.header.to_dict().get("SQ", []):
                                all_sns.add(sq["SN"])
                    for idx_sn, sn in enumerate(sorted(all_sns)):
                        global_rank[sn] = idx_sn

                sorted_bams = []
                sort_threads = str(max(1, threads if threads > 0 else 4))
                for idx_s, bp in enumerate(eff_bams):
                    src_for_sort = bp
                    if len(eff_bams) > 1:
                        with pysam.AlignmentFile(bp, "rb", check_sq=False) as fin:
                            hdr_dict = fin.header.to_dict()
                            sq_list = hdr_dict.get("SQ", [])
                            ranks = [global_rank[sq["SN"]] for sq in sq_list]
                            if len(ranks) > 1 and any(ranks[i] > ranks[i + 1] for i in range(len(ranks) - 1)):
                                order = sorted(range(len(sq_list)), key=lambda i: ranks[i])
                                old_to_new = {old_i: new_i for new_i, old_i in enumerate(order)}
                                new_hdr = dict(hdr_dict)
                                new_hdr["SQ"] = [sq_list[old_i] for old_i in order]
                                if "HD" in new_hdr:
                                    new_hdr["HD"] = {**new_hdr["HD"], "SO": "unsorted"}
                                reordered = os.path.join(sort_td, f"reordered_{idx_s}.bam")
                                with pysam.AlignmentFile(reordered, "wb", header=new_hdr) as fout:
                                    for aln in fin.fetch(until_eof=True):
                                        old_tid = aln.reference_id
                                        old_mtid = aln.next_reference_id
                                        if old_tid >= 0:
                                            aln.reference_id = old_to_new[old_tid]
                                        if old_mtid >= 0:
                                            aln.next_reference_id = old_to_new[old_mtid]
                                        fout.write(aln)
                                src_for_sort = reordered
                    sb = os.path.join(sort_td, f"sorted_{idx_s}.bam")
                    pysam.sort("-@", sort_threads, "-o", sb, src_for_sort)
                    sorted_bams.append(sb)
                b_enc2 = [os.fsencode(p) for p in sorted_bams]
                b_arr2 = (ctypes.c_char_p * len(b_enc2))(*b_enc2)
                out_n2 = ctypes.c_int(0)
                rc = lib.weft_ref_assemble_c(
                    int(len(b_enc2)),
                    b_arr2,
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
                    ctypes.byref(out_n2),
                )
    finally:
        if temp_dir_obj is not None:
            temp_dir_obj.cleanup()

    detail = ""
    if rc != 0 and hasattr(lib, "weft_ref_last_error"):
        raw_err = lib.weft_ref_last_error()
        if raw_err:
            detail = raw_err.decode("utf-8", errors="replace")

    if rc == -2:
        raise FileNotFoundError(detail or "Could not open input BAM, reference FASTA, or guide GTF.")
    if rc == -3:
        raise OSError(detail or f"Could not write output file: {out_gtf}")
    if rc in (-4, -5, -6):
        raise OSError(detail or "Truncated, malformed, or unreadable BAM file.")
    if rc != 0:
        raise RuntimeError(detail or f"weft_ref_assemble_c failed with status {rc}")

    if hasattr(lib, "weft_ref_last_warning"):
        raw_w = lib.weft_ref_last_warning()
        if raw_w:
            wmsg = raw_w.decode("utf-8", errors="replace").strip()
            if wmsg:
                warnings.warn(f"WEFT: {wmsg}", RuntimeWarning, stacklevel=2)
    return _parse_gtf_transcripts(out_gtf)
