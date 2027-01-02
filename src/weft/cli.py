"""Command-line interface for WEFT transcriptome assembler."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import gzip
import os
import sys
import time

from . import __version__
from .annotate import annotate_with_parallax
from .denovo_graph import assemble_denovo
from .merge import merge_transcripts
from .pbx import PbxError, PbxReader, pbx_to_cell_matrix_tsv, pseudobulk_from_pbx
from .ref_graph import assemble_reference


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="weft",
        description="WEFT: Unified Adaptive De Novo & Reference-Guided Isoform Transcriptome Assembler",
    )
    p.add_argument("--version", action="version", version=f"weft {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("assemble", help="Assemble isoforms (reference-guided from BAM/CRAM or de novo from FASTQ)")
    a.add_argument("--bam", nargs="+", help="One or more coordinate-sorted BAM/CRAM files (short, long, or hybrid)")
    a.add_argument("--ref", help="Reference genome FASTA (recommended in BAM mode; required for --out-fasta, chimeric fusion/circRNA calling, intron-free stranded auto-detection without -G, and canonical splice-site scoring)")
    a.add_argument("-1", "--r1", nargs="+", help="De novo FASTQ/FASTA reads (R1 or single-end/long reads)")
    a.add_argument("-2", "--r2", nargs="+", help="De novo paired-end R2 FASTQ/FASTA reads")
    a.add_argument("-o", "--output", required=True, help="Output GTF (ref-guided) or FASTA (de novo)")
    a.add_argument("--out-fasta", help="Optional transcript FASTA output in reference-guided mode (requires --ref)")
    a.add_argument("--stranded", choices=["auto", "unstranded", "forward", "reverse"], default="auto")
    a.add_argument("--umi", action="store_true", help="Enable native UMI consensus-union deduplication (UB/RX tags)")
    a.add_argument("-G", "--guide-gtf", default=None, help="Annotation (GTF or GFF3, plain or gzipped): its transcripts are looked for in the reads, and others are reported beside them")
    a.add_argument("-e", "--estimate-only", action="store_true", help="Reference-only quantification mode (requires -G): quantify only annotated transcripts, preserving exact gene_id/transcript_id")
    a.add_argument("-A", "--gene-abund", default=None, help="Optional per-gene abundance TSV output (Coverage, FPKM, TPM, est_counts)")
    a.add_argument("-B", "--ballgown", nargs="?", const="__AUTO__", default=None, help="Optional Ballgown / tximport(type='stringtie') output directory (writes t_data.ctab, e_data.ctab, i_data.ctab, e2t.ctab, i2t.ctab)")
    a.add_argument("-b", "--ballgown-dir", default=None, help="Alias for -B <dir> (Ballgown / tximport output directory)")
    a.add_argument("--cell-matrix", default=None, help="Optional sparse TSV output path for per-cell isoform counts")
    a.add_argument("-t", "--threads", type=int, default=0, help="Worker threads (0 = auto)")
    a.add_argument("--annotate-db", help="Optional protein FASTA database for zero-reference PARALLAX annotation")
    a.add_argument("--annotate-out", help="Output TSV path for PARALLAX annotations")

    m = sub.add_parser("merge", help="Merge per-sample GTF/GFF3 assemblies into a non-redundant cohort transcriptome (stringtie --merge equivalent)")
    m.add_argument("inputs", nargs="+", help="Per-sample GTF/GFF3 files (plain or .gz) or a text manifest listing one path per line")
    m.add_argument("-G", "--guide-gtf", default=None, help="Optional reference annotation (GTF or GFF3, plain or .gz) to preserve and annotate merged transcripts")
    m.add_argument("-o", "--output", required=True, help="Output merged cohort GTF path (auto-gzipped if ending with .gz)")
    m.add_argument("-l", "--label", default="WEFT", help="Gene/transcript ID prefix (default: WEFT)")

    ann = sub.add_parser("annotate", help="Annotate assembled transcripts via PARALLAX")
    ann.add_argument("-i", "--input", required=True, help="Assembled transcript FASTA")
    ann.add_argument("-d", "--db", required=True, help="Target protein FASTA database")
    ann.add_argument("-o", "--output", required=True, help="Output annotation TSV")
    ann.add_argument("--evalue", type=float, default=1e-5, help="E-value threshold")
    ann.add_argument("--top-k", type=int, default=1, help="Top hits per transcript")

    pbx = sub.add_parser("pbx", help="Inspect, convert, or summarize Panbiota (.pbx) single-cell files or URLs")
    pbx_sub = pbx.add_subparsers(dest="pbx_cmd", required=True)

    p_ins = pbx_sub.add_parser("inspect", help="Print .pbx header, metadata, cell columns, and block inventory")
    p_ins.add_argument("source", help="Local .pbx file path or HTTP(S) Range URL")

    p_tsv = pbx_sub.add_parser("to-tsv", help="Export a .pbx file/URL to WEFT sparse --cell-matrix TSV format")
    p_tsv.add_argument("source", help="Local .pbx file path or HTTP(S) Range URL")
    p_tsv.add_argument("-o", "--output", required=True, help="Output sparse TSV path (auto-gzipped when ending with .gz)")
    p_tsv.add_argument("--min-count", type=float, default=0.5, help="Minimum count threshold (default 0.5)")
    p_tsv.add_argument("--genes", nargs="+", default=None, help="Optional subset of gene names or IDs")

    p_pb = pbx_sub.add_parser("pseudobulk", help="Compute per-group pseudobulk sums, detection fractions, and mean log1p expression")
    p_pb.add_argument("source", help="Local .pbx file path or HTTP(S) Range URL")
    p_pb.add_argument("-o", "--output", required=True, help="Output pseudobulk TSV path")
    p_pb.add_argument("--groupby", default="cluster", help="Cell column to group by (default: cluster; or 'all')")
    p_pb.add_argument("--min-count", type=float, default=0.5, help="Detection count threshold (default 0.5)")
    p_pb.add_argument("--genes", nargs="+", default=None, help="Optional subset of gene names or IDs")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()

    if args.cmd == "assemble":
        log_stream = sys.stderr if args.output == "-" else sys.stdout
        if args.bam and (args.r1 or args.r2):
            print("[WEFT] Error: --bam (reference-guided) and -1/-2 (de novo) cannot be combined.", file=sys.stderr)
            return 2
        if args.bam:
            if args.out_fasta and not args.ref:
                print("[WEFT] Error: --out-fasta in reference-guided mode requires --ref <genome.fa>.", file=sys.stderr)
                return 2
            if args.annotate_db and not args.out_fasta:
                print("[WEFT] Error: --annotate-db in reference-guided mode requires --out-fasta and --ref.", file=sys.stderr)
                return 2
            if args.output == "-" and args.ballgown == "__AUTO__" and args.ballgown_dir is None:
                print("[WEFT] Error: -B without a directory path cannot be used with -o - (pass -b <dir>).", file=sys.stderr)
                return 2
            for bp in args.bam:
                if not os.path.exists(bp):
                    print(f"[WEFT] Error: BAM/CRAM file not found: {bp}", file=sys.stderr)
                    return 2
            bg_dir = args.ballgown_dir
            if bg_dir is None and args.ballgown is not None:
                bg_dir = (os.path.dirname(os.path.abspath(args.output)) or ".") if args.ballgown == "__AUTO__" else args.ballgown
            try:
                txs = assemble_reference(
                    bam_paths=args.bam,
                    out_gtf=args.output,
                    ref_fasta=args.ref,
                    out_fasta=args.out_fasta,
                    use_umi=args.umi,
                    stranded=args.stranded,
                    guide_gtf=args.guide_gtf,
                    out_cell_matrix=args.cell_matrix,
                    threads=args.threads,
                    estimate_only=args.estimate_only,
                    out_gene_abund=args.gene_abund,
                    out_ballgown_dir=bg_dir,
                )
            except (OSError, ValueError, FileNotFoundError, RuntimeError) as exc:
                print(f"[WEFT] Error: {exc}", file=sys.stderr)
                return 2
            dt = time.perf_counter() - t0
            if args.output != "-":
                known = len(txs) if args.estimate_only else sum(bool(t.reference_id) for t in txs)
                of = f", {known} of them annotated" if args.guide_gtf else ""
                print(f"[WEFT] Ref-guided assembly complete: {len(txs)} transcripts{of} -> {args.output} ({dt:.2f}s)", file=log_stream)
                if args.guide_gtf and not args.estimate_only and txs and not known:
                    print("[WEFT] Warning: none of the annotated transcripts were found. Are its chromosomes named as in the BAM file?", file=sys.stderr)
            else:
                print(f"[WEFT] Ref-guided assembly complete -> stdout ({dt:.2f}s)", file=sys.stderr)
            if not txs and args.output != "-":
                from .core import _load_c_lib
                lib = _load_c_lib()
                if hasattr(lib, "weft_ref_last_warning"):
                    raw_w = lib.weft_ref_last_warning()
                    if raw_w:
                        wmsg = raw_w.decode("utf-8", errors="replace").strip()
                        if wmsg:
                            print(f"[WEFT] Warning: {wmsg}", file=sys.stderr)
            fa_for_ann = args.out_fasta
        elif args.r1:
            bad_dn = []
            if args.guide_gtf: bad_dn.append("-G/--guide-gtf")
            if args.estimate_only: bad_dn.append("-e/--estimate-only")
            if args.ref: bad_dn.append("--ref")
            if args.out_fasta: bad_dn.append("--out-fasta")
            if args.umi: bad_dn.append("--umi")
            if args.cell_matrix: bad_dn.append("--cell-matrix")
            if args.gene_abund: bad_dn.append("-A/--gene-abund")
            if args.ballgown is not None or args.ballgown_dir: bad_dn.append("-B/-b")
            if bad_dn:
                print(f"[WEFT] Error: reference-guided flag(s) {', '.join(bad_dn)} cannot be used in de novo (-1/-2) mode.", file=sys.stderr)
                return 2
            for fp in args.r1:
                if not os.path.exists(fp):
                    print(f"[WEFT] Error: FASTQ/FASTA file not found: {fp}", file=sys.stderr)
                    return 2
            if args.r2:
                if len(args.r2) != len(args.r1):
                    print("[WEFT] Error: --r1 and --r2 must have the same number of files.", file=sys.stderr)
                    return 2
                for fp in args.r2:
                    if not os.path.exists(fp):
                        print(f"[WEFT] Error: R2 FASTQ/FASTA file not found: {fp}", file=sys.stderr)
                        return 2
            strand_dn = "unstranded" if args.stranded == "auto" else args.stranded
            try:
                res = assemble_denovo(
                    r1_paths=args.r1,
                    out_fasta=args.output,
                    r2_paths=args.r2,
                    threads=args.threads,
                    stranded=strand_dn,
                )
            except (OSError, ValueError, FileNotFoundError, RuntimeError) as exc:
                print(f"[WEFT] Error: {exc}", file=sys.stderr)
                return 2
            dt = time.perf_counter() - t0
            print(
                f"[WEFT] De novo assembly complete: {res.n_transcripts} transcripts "
                f"(k={res.k_used}, eps={res.eps_hat:.4f}, {res.n_unitigs} unitigs, {res.n_loci} loci) "
                f"-> {'stdout' if args.output == '-' else args.output} ({dt:.2f}s)",
                file=log_stream,
            )
            fa_for_ann = args.output
        else:
            print("[WEFT] Error: provide either --bam <file.bam> or -1 <reads.fq>.", file=sys.stderr)
            return 2

        if args.annotate_db:
            if fa_for_ann == "-":
                print("[WEFT] Error: --annotate-db requires a file output path (not -o -).", file=sys.stderr)
                return 2
            ann_out = args.annotate_out or (os.path.splitext(args.output)[0] + ".parallax.tsv")
            try:
                anns = annotate_with_parallax(fa_for_ann, args.annotate_db, out_tsv=ann_out)
            except (OSError, ValueError, FileNotFoundError, RuntimeError) as exc:
                print(f"[WEFT] Error: {exc}", file=sys.stderr)
                return 2
            print(f"[WEFT] PARALLAX annotation complete: {len(anns)} hits -> {ann_out}", file=log_stream)
        return 0

    if args.cmd == "merge":
        try:
            txs = merge_transcripts(
                gtf_paths=args.inputs,
                out_gtf=args.output,
                guide_gtf=args.guide_gtf,
                label=args.label,
            )
        except (OSError, ValueError, FileNotFoundError) as exc:
            print(f"[WEFT] Error: {exc}", file=sys.stderr)
            return 2
        dt = time.perf_counter() - t0
        n_genes = len({t.gene_id for t in txs})
        log_stream = sys.stderr if args.output == "-" else sys.stdout
        print(
            f"[WEFT] Merged {len(txs)} non-redundant transcripts across {n_genes} loci -> "
            f"{'stdout' if args.output == '-' else args.output} ({dt:.2f}s)",
            file=log_stream,
        )
        return 0

    if args.cmd == "annotate":
        anns = annotate_with_parallax(
            args.input, args.db, out_tsv=args.output,
            evalue_cutoff=args.evalue, top_k=args.top_k,
        )
        print(f"[WEFT] Annotated {len(anns)} transcript hits -> {args.output}")
        return 0

    if args.cmd == "pbx":
        try:
            if args.pbx_cmd == "inspect":
                with PbxReader(args.source) as reader:
                    print(f"source: {args.source}")
                    print(f"shape: {reader.n_cells} cells x {reader.n_genes} genes (version={reader.version}, flags={reader.flags})")
                    for k in ("accession", "species", "modality", "matrix", "assay"):
                        if k in reader.meta:
                            print(f"{k}: {reader.meta[k]}")
                    print(f"cell_columns: {', '.join(reader.cell_columns)}")
                    print(f"blocks ({len(reader.blocks)}): {', '.join(sorted(reader.blocks.keys()))}")
                return 0
            if args.pbx_cmd == "to-tsv":
                n_w = pbx_to_cell_matrix_tsv(
                    args.source, args.output, min_count=args.min_count, genes=args.genes
                )
                dt = time.perf_counter() - t0
                log_stream = sys.stderr if args.output == "-" else sys.stdout
                print(
                    f"[WEFT] Exported {n_w} non-zero entries -> {'stdout' if args.output == '-' else args.output} ({dt:.2f}s)",
                    file=log_stream,
                )
                return 0
            if args.pbx_cmd == "pseudobulk":
                if args.output != "-":
                    if os.path.isdir(args.output):
                        raise IsADirectoryError(f"Output path is an existing directory: {args.output}")
                    out_dir = os.path.dirname(os.path.abspath(args.output))
                    if not os.path.exists(out_dir):
                        raise FileNotFoundError(f"Output directory does not exist: {out_dir}")
                res = pseudobulk_from_pbx(
                    args.source, groupby=args.groupby, genes=args.genes, min_count=args.min_count
                )
                cm = (
                    nullcontext(sys.stdout)
                    if args.output == "-"
                    else (
                        gzip.open(args.output, "wt", encoding="utf-8")
                        if args.output.endswith(".gz")
                        else open(args.output, "w", encoding="utf-8")
                    )
                )
                with cm as fh:
                    fh.write("group\tn_cells\tgene_id\tgene_name\tsum\tdetected\tdetect_frac\tmean_log1p_1e4\n")
                    for gi, grp in enumerate(res["groups"]):
                        nc = int(res["n_cells"][gi])
                        for fi, (gid, gnm) in enumerate(zip(res["gene_ids"], res["gene_names"])):
                            fh.write(
                                f"{grp}\t{nc}\t{gid}\t{gnm}\t{res['sum'][gi, fi]:.6g}\t"
                                f"{int(res['detected'][gi, fi])}\t{res['detect_frac'][gi, fi]:.6f}\t"
                                f"{res['mean_log1p_1e4'][gi, fi]:.6f}\n"
                            )
                dt = time.perf_counter() - t0
                log_stream = sys.stderr if args.output == "-" else sys.stdout
                print(
                    f"[WEFT] Wrote pseudobulk ({len(res['groups'])} groups x {len(res['gene_ids'])} genes) -> "
                    f"{'stdout' if args.output == '-' else args.output} ({dt:.2f}s)",
                    file=log_stream,
                )
                return 0
        except (OSError, PbxError, KeyError, ValueError) as exc:
            print(f"[WEFT] Error: {exc}", file=sys.stderr)
            return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
