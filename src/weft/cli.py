"""Command-line interface for WEFT transcriptome assembler."""
from __future__ import annotations
import argparse
import os
import sys
import time

from . import __version__
from .annotate import annotate_with_parallax
from .denovo_graph import assemble_denovo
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
    a.add_argument("--ref", help="Reference genome FASTA (required for --out-fasta in BAM mode; optional otherwise)")
    a.add_argument("-1", "--r1", nargs="+", help="De novo FASTQ/FASTA reads (R1 or single-end/long reads)")
    a.add_argument("-2", "--r2", nargs="+", help="De novo paired-end R2 FASTQ/FASTA reads")
    a.add_argument("-o", "--output", required=True, help="Output GTF (ref-guided) or FASTA (de novo)")
    a.add_argument("--out-fasta", help="Optional transcript FASTA output in reference-guided mode (requires --ref)")
    a.add_argument("--stranded", choices=["auto", "unstranded", "forward", "reverse"], default="auto")
    a.add_argument("--umi", action="store_true", help="Enable native UMI consensus-union deduplication (UB/RX tags)")
    a.add_argument("-G", "--guide-gtf", default=None, help="Annotation (GTF): its transcripts are looked for in the reads, and others are reported beside them")
    a.add_argument("--cell-matrix", default=None, help="Optional sparse TSV output path for per-cell isoform counts")
    a.add_argument("-t", "--threads", type=int, default=0, help="Worker threads (0 = auto)")
    a.add_argument("--annotate-db", help="Optional protein FASTA database for zero-reference PARALLAX annotation")
    a.add_argument("--annotate-out", help="Output TSV path for PARALLAX annotations")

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
        if args.bam:
            if args.out_fasta and not args.ref:
                print("[WEFT] Error: --out-fasta in reference-guided mode requires --ref <genome.fa>.", file=sys.stderr)
                return 2
            if args.annotate_db and not args.out_fasta:
                print("[WEFT] Error: --annotate-db in reference-guided mode requires --out-fasta and --ref.", file=sys.stderr)
                return 2
            for bp in args.bam:
                if not os.path.exists(bp):
                    print(f"[WEFT] Error: BAM/CRAM file not found: {bp}", file=sys.stderr)
                    return 2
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
            )
            except (OSError, ValueError, FileNotFoundError) as exc:
                print(f"[WEFT] Error: {exc}", file=sys.stderr)
                return 2
            dt = time.perf_counter() - t0
            known = sum(bool(t.reference_id) for t in txs)
            of = f", {known} of them annotated" if args.guide_gtf else ""
            print(f"[WEFT] Ref-guided assembly complete: {len(txs)} transcripts{of} -> {args.output} ({dt:.2f}s)")
            if args.guide_gtf and txs and not known:
                print("[WEFT] Warning: none of the annotated transcripts were found. Are its chromosomes named as in the BAM file?", file=sys.stderr)
            if not txs:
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
            res = assemble_denovo(
                r1_paths=args.r1,
                out_fasta=args.output,
                r2_paths=args.r2,
                threads=args.threads,
                stranded=strand_dn,
            )
            dt = time.perf_counter() - t0
            print(
                f"[WEFT] De novo assembly complete: {res.n_transcripts} transcripts "
                f"(k={res.k_used}, eps={res.eps_hat:.4f}, {res.n_unitigs} unitigs, {res.n_loci} loci) "
                f"-> {args.output} ({dt:.2f}s)"
            )
            fa_for_ann = args.output
        else:
            print("[WEFT] Error: provide either --bam <file.bam> or -1 <reads.fq>.", file=sys.stderr)
            return 2

        if args.annotate_db:
            ann_out = args.annotate_out or (os.path.splitext(args.output)[0] + ".parallax.tsv")
            anns = annotate_with_parallax(fa_for_ann, args.annotate_db, out_tsv=ann_out)
            print(f"[WEFT] PARALLAX annotation complete: {len(anns)} hits -> {ann_out}")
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
                print(f"[WEFT] Exported {n_w} non-zero entries -> {args.output} ({dt:.2f}s)")
                return 0
            if args.pbx_cmd == "pseudobulk":
                res = pseudobulk_from_pbx(
                    args.source, groupby=args.groupby, genes=args.genes, min_count=args.min_count
                )
                with open(args.output, "w", encoding="utf-8") as fh:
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
                print(f"[WEFT] Wrote pseudobulk ({len(res['groups'])} groups x {len(res['gene_ids'])} genes) -> {args.output} ({dt:.2f}s)")
                return 0
        except (OSError, PbxError, KeyError, ValueError) as exc:
            print(f"[WEFT] Error: {exc}", file=sys.stderr)
            return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
