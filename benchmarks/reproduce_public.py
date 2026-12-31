#!/usr/bin/env python3
"""Public one-command reproducibility & validation harness for WEFT (`weft-asm`).

Downloads standard public RNA-seq test bundles (IsoQuant Mouse chr9 4Mb short+long+FASTQ
and StringTie 3 Human chr19 short+long) OR runs on user-supplied BAM/FASTA/GTF files,
executes live `weft`, strictly validates GTF/FASTA outputs, computes exact intron-chain
precision/recall/F1 (using `gffcompare` when installed plus a built-in pure-Python exact
intron-chain scorer), compares against `stringtie`/`scallop2` if present on PATH, and
prints a reproducible accuracy, runtime, and peak-RSS table.

Usage:
    pip install weft-asm
    python3 reproduce_public.py
    python3 reproduce_public.py --suite isoquant --threads 4
    python3 reproduce_public.py --bam my_reads.bam --ref genome.fa --gtf truth.gtf
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ISOQUANT_BASE = "https://raw.githubusercontent.com/ablab/IsoQuant/master/isoquant_tests/simple_data"
ISOQUANT_FILES = [
    "chr9.4M.Illumina.bam",
    "chr9.4M.ont.sim.polya.bam",
    "chr9.4M.ont.sim.fq.gz",
    "chr9.4M.fa.gz",
    "chr9.4M.gtf.gz",
]
STRINGTIE_V3_URL = "https://github.com/gpertea/stringtie/raw/test_data/tests_v3.tar.gz"


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "weft-reproduce/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.replace(dest)
    return dest


def gunzip_file(src: Path, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=1 << 20)
    return dst


def run_measured(cmd: list[str], timeout: int = 1800) -> dict:
    """Run command in an isolated Python child so RUSAGE_CHILDREN captures exact Peak RSS."""
    helper = (
        "import subprocess, resource, time, sys\n"
        f"cmd = {cmd!r}\n"
        "t0 = time.perf_counter()\n"
        "p = subprocess.run(cmd)\n"
        "dt = time.perf_counter() - t0\n"
        "ru = resource.getrusage(resource.RUSAGE_CHILDREN)\n"
        "scale = 1024.0 * 1024.0 if sys.platform == 'darwin' else 1024.0\n"
        "print(f'__MEAS__ rc={p.returncode} wall={dt:.3f} rss_mb={ru.ru_maxrss/scale:.2f}', flush=True)\n"
        "sys.exit(p.returncode)\n"
    )
    p = subprocess.run([sys.executable, "-c", helper], capture_output=True, text=True, timeout=timeout)
    wall, rss = 0.0, 0.0
    for line in (p.stdout + "\n" + p.stderr).splitlines():
        if line.startswith("__MEAS__"):
            toks = dict(tok.split("=", 1) for tok in line.split()[1:])
            wall, rss = float(toks["wall"]), float(toks["rss_mb"])
    return {
        "rc": p.returncode,
        "wall_sec": round(wall, 3),
        "peak_rss_mb": round(rss, 2),
        "stderr_tail": p.stderr.strip()[-300:],
    }


def parse_annotation_exons(path: Path) -> tuple[dict[str, tuple[str, str, list[tuple[int, int]]]], dict]:
    """Parse GTF or GFF3 exons and strictly validate GTF records."""
    tx_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    tx_meta: dict[str, tuple[str, str]] = {}
    tx_bounds: dict[str, tuple[int, int]] = {}
    errors: list[str] = []
    attr_gtf = re.compile(r'(\S+)\s+"([^"]*)"')
    is_gff3 = path.suffix.lower() in (".gff", ".gff3")

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) != 9:
                errors.append(f"L{lineno}: expected 9 tab columns, got {len(cols)}")
                continue
            chrom, _src, feat, s_str, e_str, _score, strand, _frame, attr_str = cols
            if re.search(r'"\s*(nan|-?inf)\s*"', attr_str, re.I):
                errors.append(f"L{lineno}: NaN/Inf attribute value")
            try:
                s, e = int(s_str), int(e_str)
            except ValueError:
                errors.append(f"L{lineno}: non-integer coordinates {s_str}..{e_str}")
                continue
            if s < 1 or e < s:
                errors.append(f"L{lineno}: invalid 1-based span {s}..{e}")
            if strand not in ("+", "-", "."):
                errors.append(f"L{lineno}: invalid strand {strand!r}")

            if is_gff3:
                kv = dict(item.split("=", 1) for item in attr_str.split(";") if "=" in item)
                if feat == "exon":
                    for parent in kv.get("Parent", "").split(","):
                        if parent:
                            tx_exons[parent].append((s, e))
                            tx_meta.setdefault(parent, (chrom, strand))
            else:
                attrs = dict(attr_gtf.findall(attr_str))
                tid = attrs.get("transcript_id", "")
                gid = attrs.get("gene_id", "")
                if feat in ("transcript", "exon") and (not tid or not gid):
                    errors.append(f"L{lineno}: missing transcript_id or gene_id")
                    continue
                if feat == "transcript":
                    if tid in tx_bounds:
                        errors.append(f"L{lineno}: duplicate transcript_id {tid}")
                    tx_bounds[tid] = (s, e)
                    tx_meta[tid] = (chrom, strand)
                elif feat == "exon":
                    tx_exons[tid].append((s, e))
                    tx_meta.setdefault(tid, (chrom, strand))

    parsed: dict[str, tuple[str, str, list[tuple[int, int]]]] = {}
    n_single, n_multi = 0, 0
    for tid in set(tx_exons.keys()) | set(tx_bounds.keys()):
        exs = sorted(tx_exons.get(tid, []))
        if not exs:
            errors.append(f"transcript {tid}: 0 exons")
            continue
        if tid in tx_bounds:
            ts, te = tx_bounds[tid]
            if exs[0][0] != ts or exs[-1][1] != te:
                errors.append(f"transcript {tid}: parent span {ts}..{te} != exon union {exs[0][0]}..{exs[-1][1]}")
        for i in range(len(exs) - 1):
            if exs[i][1] >= exs[i + 1][0]:
                errors.append(f"transcript {tid}: overlapping exons {exs[i]} and {exs[i + 1]}")
        chrom, strand = tx_meta[tid]
        parsed[tid] = (chrom, strand, exs)
        if len(exs) == 1:
            n_single += 1
        else:
            n_multi += 1

    return parsed, {
        "n_total_tx": len(parsed),
        "n_multi_exon": n_multi,
        "n_single_exon": n_single,
        "n_spec_errors": len(errors),
        "spec_errors_sample": errors[:5],
    }


def intron_chains(parsed: dict[str, tuple[str, str, list[tuple[int, int]]]]) -> set[tuple]:
    """Extract unique multi-exon exact intron chains: (chrom, strand, ((i1_s, i1_e), ...))."""
    chains: set[tuple] = set()
    for chrom, strand, exs in parsed.values():
        if len(exs) < 2:
            continue
        introns = tuple((exs[i][1] + 1, exs[i + 1][0] - 1) for i in range(len(exs) - 1))
        chains.add((chrom, strand, introns))
    return chains


def score_intron_chains_python(pred_path: Path, ref_path: Path) -> dict:
    """Pure-Python exact intron-chain Sn/Pr/F1 (matches gffcompare intron-chain level)."""
    pred_tx, pred_check = parse_annotation_exons(pred_path)
    ref_tx, _ = parse_annotation_exons(ref_path)
    pred_ic = intron_chains(pred_tx)
    ref_ic = intron_chains(ref_tx)
    # Match strand-aware first; if prediction strand is '.', match either strand as gffcompare does
    ref_unstranded = {(c, ic) for c, _st, ic in ref_ic}
    matched_ref = set()
    matched_pred = 0
    for c, st, ic in pred_ic:
        if (c, st, ic) in ref_ic:
            matched_pred += 1
            matched_ref.add((c, st, ic))
        elif st == "." and (c, ic) in ref_unstranded:
            matched_pred += 1
            for rc, rst, ric in ref_ic:
                if rc == c and ric == ic:
                    matched_ref.add((rc, rst, ric))
    sn = 100.0 * len(matched_ref) / max(len(ref_ic), 1)
    pr = 100.0 * matched_pred / max(len(pred_ic), 1)
    f1 = 2.0 * sn * pr / max(sn + pr, 1e-9)
    return {
        "ref_chains": len(ref_ic),
        "pred_chains": len(pred_ic),
        "matched_chains": len(matched_ref),
        "ic_sn": round(sn, 2),
        "ic_pr": round(pr, 2),
        "ic_f1": round(f1, 2),
        "gtf_check": pred_check,
    }


def score_gffcompare(pred_path: Path, ref_path: Path, prefix: Path) -> dict | None:
    gffcmp = shutil.which("gffcompare")
    if not gffcmp:
        return None
    p = subprocess.run([gffcmp, "-r", str(ref_path), "-o", str(prefix), str(pred_path)], capture_output=True, text=True)
    stats = Path(str(prefix) + ".stats")
    if p.returncode != 0 or not stats.exists():
        return {"error": p.stderr.strip()[-200:]}
    out = {}
    for line in stats.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("Intron chain level:"):
            parts = s.split(":")[1].split("|")
            sn, pr = float(parts[0].strip()), float(parts[1].strip())
            f1 = 2 * sn * pr / max(sn + pr, 1e-9)
            out["gffcompare_ic"] = {"sn": round(sn, 2), "pr": round(pr, 2), "f1": round(f1, 2)}
    return out


def validate_fasta(path: Path) -> dict:
    headers, seqs, bad = [], [], set()
    cur_h, cur_s = None, []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_h is not None:
                    seqs.append("".join(cur_s).upper())
                cur_h = line[1:].split()[0]
                headers.append(cur_h)
                cur_s = []
            else:
                b = re.sub(r"[ACGTNacgtn]", "", line)
                if b:
                    bad.update(b)
                cur_s.append(line)
    if cur_h is not None:
        seqs.append("".join(cur_s).upper())
    lens = sorted(len(s) for s in seqs)
    return {
        "n_contigs": len(seqs),
        "unique_headers": len(headers) == len(set(headers)),
        "dup_seqs": len(seqs) - len(set(seqs)),
        "invalid_chars": sorted(bad),
        "median_len": lens[len(lens) // 2] if lens else 0,
        "max_len": lens[-1] if lens else 0,
    }


def run_benchmark_case(label: str, tool: str, cmd: list[str], out_gtf: Path, truth_gtf: Path, work: Path) -> dict:
    m = run_measured(cmd)
    entry = {"case": label, "tool": tool, "exec": m}
    if m["rc"] == 0 and out_gtf.exists():
        sc = score_intron_chains_python(out_gtf, truth_gtf)
        gc = score_gffcompare(out_gtf, truth_gtf, work / f"gc_{label}_{tool}")
        entry["score"] = sc
        if gc:
            entry["gffcompare"] = gc
    return entry


def run_isoquant_suite(cache: Path, work: Path, weft_bin: str, threads: int) -> list[dict]:
    d = cache / "isoquant_chr9"
    for fn in ISOQUANT_FILES:
        download(f"{ISOQUANT_BASE}/{fn}", d / fn)
    ref_fa = gunzip_file(d / "chr9.4M.fa.gz", work / "chr9.4M.fa")
    truth_gtf = gunzip_file(d / "chr9.4M.gtf.gz", work / "chr9.4M.gtf")
    ill_bam = d / "chr9.4M.Illumina.bam"
    ont_bam = d / "chr9.4M.ont.sim.polya.bam"
    ont_fq = d / "chr9.4M.ont.sim.fq.gz"

    rows = []
    # IsoQuant's simple_data BAMs carry full-genome @SQ lengths (124 Mb) while chr9.4M.fa is a 4 Mb prefix slice;
    # WEFT v0.17.1+ validates FASTA length against aligned read coordinates so --ref chr9.4M.fa works natively.
    # 1. Short-read Illumina PE
    out = work / "iq_ill_weft.gtf"
    rows.append(run_benchmark_case("Mouse_chr9_Illumina", "weft", [weft_bin, "assemble", "--bam", str(ill_bam), "--ref", str(ref_fa), "-o", str(out), "-t", str(threads)], out, truth_gtf, work))
    if shutil.which("stringtie"):
        out = work / "iq_ill_st3.gtf"
        rows.append(run_benchmark_case("Mouse_chr9_Illumina", "stringtie", ["stringtie", str(ill_bam), "-p", str(threads), "-o", str(out)], out, truth_gtf, work))
    if shutil.which("scallop2"):
        out = work / "iq_ill_sc2.gtf"
        rows.append(run_benchmark_case("Mouse_chr9_Illumina", "scallop2", ["scallop2", "-i", str(ill_bam), "-o", str(out)], out, truth_gtf, work))

    # 2. Long-read ONT
    out = work / "iq_ont_weft.gtf"
    rows.append(run_benchmark_case("Mouse_chr9_ONT", "weft", [weft_bin, "assemble", "--bam", str(ont_bam), "--ref", str(ref_fa), "-o", str(out), "-t", str(threads)], out, truth_gtf, work))
    if shutil.which("stringtie"):
        out = work / "iq_ont_st3.gtf"
        rows.append(run_benchmark_case("Mouse_chr9_ONT", "stringtie_-L", ["stringtie", "-L", str(ont_bam), "-p", str(threads), "-o", str(out)], out, truth_gtf, work))

    # 3. Annotation-guided (-G) on Illumina PE & ONT (using gzipped truth GTF)
    out = work / "iq_ill_G_weft.gtf"
    rows.append(run_benchmark_case("Mouse_chr9_Illumina_-G", "weft_-G", [weft_bin, "assemble", "--bam", str(ill_bam), "--ref", str(ref_fa), "-G", str(d / "chr9.4M.gtf.gz"), "-o", str(out), "-t", str(threads)], out, truth_gtf, work))
    out = work / "iq_ont_G_weft.gtf"
    rows.append(run_benchmark_case("Mouse_chr9_ONT_-G", "weft_-G", [weft_bin, "assemble", "--bam", str(ont_bam), "--ref", str(ref_fa), "-G", str(d / "chr9.4M.gtf.gz"), "-o", str(out), "-t", str(threads)], out, truth_gtf, work))

    # 5. De novo ONT long-read assembly
    dn_fa = work / "iq_ont_denovo.fa"
    m_dn = run_measured([weft_bin, "assemble", "-1", str(ont_fq), "-o", str(dn_fa), "-t", str(threads)])
    dn_entry = {"case": "Mouse_chr9_ONT_denovo", "tool": "weft_denovo", "exec": m_dn}
    if m_dn["rc"] == 0 and dn_fa.exists():
        dn_entry["fasta_check"] = validate_fasta(dn_fa)
    rows.append(dn_entry)
    return rows


def run_stringtie_suite(cache: Path, work: Path, weft_bin: str, threads: int) -> list[dict]:
    tgz = download(STRINGTIE_V3_URL, cache / "stringtie_tests_v3.tar.gz")
    ext_dir = work / "st3_data"
    ext_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(ext_dir, filter="data")
    # StringTie v3 Human chr21 PRMT2 locus (short + long + hybrid) with matching chr21 annotation
    mix_short = next(ext_dir.rglob("mix_short.bam"))
    mix_long = next(ext_dir.rglob("mix_long.bam"))
    mix_gff = next(ext_dir.rglob("mix_guides.gff"))

    rows = []
    out = work / "st3_chr21_short_weft.gtf"
    rows.append(run_benchmark_case("Human_chr21_Short", "weft", [weft_bin, "assemble", "--bam", str(mix_short), "-o", str(out), "-t", str(threads)], out, mix_gff, work))
    if shutil.which("stringtie"):
        out = work / "st3_chr21_short_st3.gtf"
        rows.append(run_benchmark_case("Human_chr21_Short", "stringtie", ["stringtie", str(mix_short), "-p", str(threads), "-o", str(out)], out, mix_gff, work))

    out = work / "st3_chr21_long_weft.gtf"
    rows.append(run_benchmark_case("Human_chr21_Long", "weft", [weft_bin, "assemble", "--bam", str(mix_long), "-o", str(out), "-t", str(threads)], out, mix_gff, work))
    if shutil.which("stringtie"):
        out = work / "st3_chr21_long_st3.gtf"
        rows.append(run_benchmark_case("Human_chr21_Long", "stringtie_-L", ["stringtie", "-L", str(mix_long), "-p", str(threads), "-o", str(out)], out, mix_gff, work))

    out = work / "st3_chr21_hyb_weft.gtf"
    rows.append(run_benchmark_case("Human_chr21_Hybrid", "weft", [weft_bin, "assemble", "--bam", str(mix_short), str(mix_long), "-o", str(out), "-t", str(threads)], out, mix_gff, work))
    if shutil.which("stringtie"):
        out = work / "st3_chr21_hyb_st3.gtf"
        rows.append(run_benchmark_case("Human_chr21_Hybrid", "stringtie_--mix", ["stringtie", "--mix", str(mix_short), str(mix_long), "-p", str(threads), "-o", str(out)], out, mix_gff, work))
    return rows


def print_table(rows: list[dict], weft_ver: str) -> None:
    print(f"\n=== WEFT Public Reproducibility & Validation Results ({weft_ver}) ===")
    hdr = f"{'Dataset':24s} {'Tool':16s} {'Tx(ME/SE)':13s} {'IC-Sn':>6s} {'IC-Pr':>6s} {'IC-F1':>6s} {'GTF-Err':>7s} {'Wall(s)':>8s} {'RSS(MB)':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        ex = r["exec"]
        if "score" in r:
            sc = r["score"]
            gc = sc["gtf_check"]
            tx_str = f"{gc['n_total_tx']}({gc['n_multi_exon']}/{gc['n_single_exon']})"
            print(f"{r['case']:24s} {r['tool']:16s} {tx_str:13s} {sc['ic_sn']:6.2f} {sc['ic_pr']:6.2f} {sc['ic_f1']:6.2f} {gc['n_spec_errors']:7d} {ex['wall_sec']:8.3f} {ex['peak_rss_mb']:8.1f}")
        elif "fasta_check" in r:
            fc = r["fasta_check"]
            tx_str = f"{fc['n_contigs']}ctg"
            errs = len(fc["invalid_chars"]) + (0 if fc["unique_headers"] else 1)
            print(f"{r['case']:24s} {r['tool']:16s} {tx_str:13s} {'--':>6s} {'--':>6s} {'--':>6s} {errs:7d} {ex['wall_sec']:8.3f} {ex['peak_rss_mb']:8.1f}")
        else:
            print(f"{r['case']:24s} {r['tool']:16s} {'FAILED rc='+str(ex['rc']):13s} {'--':>6s} {'--':>6s} {'--':>6s} {'--':>7s} {ex['wall_sec']:8.3f} {ex['peak_rss_mb']:8.1f}")


def main() -> int:
    ap = argparse.ArgumentParser(description="One-command public reproducibility & GTF/FASTA validation for WEFT.")
    ap.add_argument("--suite", choices=["all", "isoquant", "stringtie"], default="all", help="Built-in public benchmark suite (default: all)")
    ap.add_argument("--bam", nargs="+", default=None, help="Custom BAM/CRAM file(s) instead of built-in suite")
    ap.add_argument("--ref", default=None, help="Custom reference genome FASTA")
    ap.add_argument("--gtf", default=None, help="Custom truth GTF/GFF3 for scoring")
    ap.add_argument("--guide", default=None, help="Optional -G guide GTF for annotation-guided run")
    ap.add_argument("-t", "--threads", type=int, default=min(4, os.cpu_count() or 1), help="Worker threads (default: min(4, CPUs))")
    ap.add_argument("--cache-dir", default=None, help="Directory to cache downloaded public datasets")
    ap.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    weft_bin = shutil.which("weft") or str(Path(sys.executable).parent / "weft")
    if not Path(weft_bin).exists():
        print("Error: `weft` CLI not found. Install with: pip install weft-asm", file=sys.stderr)
        return 2
    weft_ver = subprocess.run([weft_bin, "--version"], capture_output=True, text=True, check=True).stdout.strip()

    cache = Path(args.cache_dir) if args.cache_dir else Path(tempfile.gettempdir()) / "weft_public_repro_cache"
    cache.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="weft_repro_") as td:
        work = Path(td)
        if args.bam:
            if not args.gtf:
                print("Error: --gtf <truth.gtf> is required with --bam.", file=sys.stderr)
                return 2
            out = work / "custom_weft.gtf"
            cmd = [weft_bin, "assemble", "--bam", *args.bam, "-o", str(out), "-t", str(args.threads)]
            if args.ref:
                cmd += ["--ref", args.ref]
            if args.guide:
                cmd += ["-G", args.guide]
            rows.append(run_benchmark_case("Custom_BAM", "weft", cmd, out, Path(args.gtf), work))
        else:
            if args.suite in ("all", "isoquant"):
                rows.extend(run_isoquant_suite(cache, work, weft_bin, args.threads))
            if args.suite in ("all", "stringtie"):
                rows.extend(run_stringtie_suite(cache, work, weft_bin, args.threads))

    print_table(rows, weft_ver)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"weft_version": weft_ver, "results": rows}, indent=2), encoding="utf-8")
        print(f"Saved JSON report -> {args.json_out}")

    # Fail non-zero if any run crashed or emitted a GTF/FASTA spec error
    bad = [r for r in rows if r["exec"]["rc"] != 0 or r.get("score", {}).get("gtf_check", {}).get("n_spec_errors", 0) > 0]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
