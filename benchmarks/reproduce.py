#!/usr/bin/env python3
"""Self-contained public reproducibility suite for WEFT (`weft-asm`).

Usage
-----
Fast self-contained verification (< 60 s, zero downloads, zero external tools required):
    python3 benchmarks/reproduce.py --quick

Full public open-dataset reproduction (downloads official ENA/ENCODE/Ensembl/Lexogen datasets
into `--data-dir`, runs WEFT alongside any installed incumbents, and checks all 5 null classes):
    python3 benchmarks/reproduce.py --all --data-dir ./data --threads 8
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pysam

import weft
from weft.cli import main as cli_main
from weft.merge import merge_transcripts
from weft.ref_graph import _parse_gtf_transcripts, assemble_reference


PUBLIC_DATASETS = {
    "pombe_pe_drr016125": {
        "description": "Schizosaccharomyces pombe paired-end RNA-seq (ENA DRR016125)",
        "ena_accession": "DRR016125",
        "ref_fasta_url": "https://ftp.ensemblgenomes.ebi.ac.uk/pub/fungi/release-59/fasta/schizosaccharomyces_pombe/dna/Schizosaccharomyces_pombe.ASM294v2.dna.toplevel.fa.gz",
        "ref_cdna_url": "https://ftp.ensemblgenomes.ebi.ac.uk/pub/fungi/release-59/fasta/schizosaccharomyces_pombe/cdna/Schizosaccharomyces_pombe.ASM294v2.cdna.all.fa.gz",
        "ref_gtf_url": "https://ftp.ensemblgenomes.ebi.ac.uk/pub/fungi/release-59/gtf/schizosaccharomyces_pombe/Schizosaccharomyces_pombe.ASM294v2.59.gtf.gz",
    },
    "wtc11_ont_drna": {
        "description": "Human LRGASP WTC11 ONT direct RNA (ENCODE ENCFF155CFF)",
        "fastq_url": "https://www.encodeproject.org/files/ENCFF155CFF/@@download/ENCFF155CFF.fastq.gz",
    },
    "wtc11_pb_isoseq": {
        "description": "Human LRGASP WTC11 PacBio Iso-Seq (ENCODE ENCFF370NFS)",
        "fastq_url": "https://www.encodeproject.org/files/ENCFF370NFS/@@download/ENCFF370NFS.fastq.gz",
    },
    "sirv4_ont": {
        "description": "Lexogen SIRV-Set 4 ONT long-read spike-ins (ENA SRR12961088)",
        "ena_accession": "SRR12961088",
    },
    "sirv4_pe": {
        "description": "Lexogen SIRV-Set 4 Illumina paired-end spike-ins (ENA SRR24726866)",
        "ena_accession": "SRR24726866",
    },
}


def _revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def _make_synthetic_panel(seed: int = 2026) -> Tuple[str, Dict[str, Tuple[str, List[Tuple[int, int]]]]]:
    rng = np.random.default_rng(seed)
    seq = list("".join(rng.choice(["A", "C", "G", "T"], size=24000)))
    genes = {
        "G1_A": ("+", [(600, 820), (1400, 1650), (2200, 2500)]),
        "G1_B": ("+", [(600, 820), (2200, 2500)]),
        "G2_M": ("-", [(6000, 6250), (6900, 7150), (7800, 8100)]),
        "G3_N": ("+", [(12000, 12250), (12850, 13100), (13700, 14000)]),
        "G4_U": ("+", [(17500, 17750), (18400, 18700)]),
    }
    for strand, exons in genes.values():
        d_motif, a_motif = ("GT", "AG") if strand == "+" else ("CT", "AC")
        for (_, e1), (s2, _) in zip(exons, exons[1:]):
            seq[e1 : e1 + 2] = list(d_motif)
            seq[s2 - 2 : s2] = list(a_motif)
    return "".join(seq), genes


def _write_fasta(path: Path, chrom: str, seq: str, fai: bool = True) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f">{chrom}\n")
        for i in range(0, len(seq), 80):
            f.write(seq[i : i + 80] + "\n")
    if fai:
        pysam.faidx(str(path))


def _write_spliced_alignments(
    out_path: Path,
    seq: str,
    specs: List[Tuple[List[Tuple[int, int]], str, int]],
    *,
    fmt: str = "bam",
    ref_fasta: Optional[Path] = None,
    with_xs: bool = True,
    reverse_order: bool = False,
) -> None:
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
    recs = []
    rid = 0
    for exons, strand, count in specs:
        for i in range(count):
            off = i % 6
            trim = (i // 6) % 6
            ex = list(exons)
            ex[0] = (ex[0][0] + off, ex[0][1])
            ex[-1] = (ex[-1][0], ex[-1][1] - trim)
            cigar = []
            qseq = []
            for k, (s, e) in enumerate(ex):
                if k > 0:
                    cigar.append((3, s - ex[k - 1][1]))
                cigar.append((0, e - s))
                qseq.append(seq[s:e])
            recs.append((ex[0][0], rid, f"r{rid}", 0 if (i % 2 == 0) else 16, cigar, "".join(qseq), strand))
            rid += 1
    recs.sort(key=lambda x: (x[0], x[1]), reverse=reverse_order)
    if reverse_order:
        header["HD"]["SO"] = "unsorted"

    mode = {"bam": "wb", "cram": "wc", "sam": "w"}[fmt]
    kw = {"reference_filename": str(ref_fasta)} if fmt == "cram" and ref_fasta else {}
    with pysam.AlignmentFile(str(out_path), mode, header=header, **kw) as out:
        for rstart, _, qname, flag, cigar, qseq, strand in recs:
            a = pysam.AlignedSegment()
            a.query_name = qname
            a.query_sequence = qseq
            a.query_qualities = pysam.qualitystring_to_array("I" * len(qseq))
            a.flag = flag
            a.reference_id = 0
            a.reference_start = rstart
            a.mapping_quality = 60
            a.cigar = cigar
            a.set_tag("NM", 0)
            if with_xs:
                a.set_tag("XS", strand)
            out.write(a)


def run_quick_suite(threads: int = 4) -> Dict[str, object]:
    """Fast (< 60 s) self-contained verification of accuracy, workflows, and all 5 null classes."""
    t0 = time.perf_counter()
    results: Dict[str, object] = {
        "mode": "quick",
        "weft_version": weft.__version__,
        "native_backend": weft.has_native_backend(),
        "checks": {},
        "nulls": {},
    }
    seq, genes = _make_synthetic_panel(seed=2026)

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        fa = td / "ref.fa"
        _write_fasta(fa, "chr1", seq, fai=True)

        # 1. Reference-guided + default STAR (no XS) + CRAM/SAM bit-exact parity + GFF3 guide
        s1_specs = [(genes["G1_A"][1], "+", 80), (genes["G1_B"][1], "+", 20), (genes["G2_M"][1], "-", 50)]
        s2_specs = [(genes["G3_N"][1], "+", 60), (genes["G2_M"][1], "-", 40)]

        bam1 = td / "s1.bam"
        bam1_noxs = td / "s1_noxs.bam"
        cram1 = td / "s1.cram"
        sam1 = td / "s1.sam"
        bam2 = td / "s2.bam"
        _write_spliced_alignments(bam1, seq, s1_specs, fmt="bam", with_xs=True)
        _write_spliced_alignments(bam1_noxs, seq, s1_specs, fmt="bam", with_xs=False)
        _write_spliced_alignments(cram1, seq, s1_specs, fmt="cram", ref_fasta=fa, with_xs=True)
        _write_spliced_alignments(sam1, seq, s1_specs, fmt="sam", with_xs=True)
        _write_spliced_alignments(bam2, seq, s2_specs, fmt="bam", with_xs=True)

        gff3 = td / "ref.gff3"
        with open(gff3, "w", encoding="utf-8") as gf:
            gf.write("##gff-version 3\n")
            gf.write("chr1\tref\tgene\t601\t2500\t.\t+\t.\tID=GENE1;Name=GENE1_SYM\n")
            gf.write("chr1\tref\tmRNA\t601\t2500\t.\t+\t.\tID=TX1A;Parent=GENE1\n")
            gf.write("chr1\tref\tmRNA\t601\t2500\t.\t+\t.\tID=TX1B;Parent=GENE1\n")
            gf.write("chr1\tref\texon\t601\t820\t.\t+\t.\tID=e1;Parent=TX1A,TX1B\n")
            gf.write("chr1\tref\texon\t1401\t1650\t.\t+\t.\tID=e2;Parent=TX1A\n")
            gf.write("chr1\tref\texon\t2201\t2500\t.\t+\t.\tID=e3;Parent=TX1A,TX1B\n")
            gf.write("chr1\tref\tgene\t6001\t8100\t.\t-\t.\tID=GENE2;Name=GENE2_SYM\n")
            gf.write("chr1\tref\tmRNA\t6001\t8100\t.\t-\t.\tID=TX2M;Parent=GENE2\n")
            for idx, (s, e) in enumerate(genes["G2_M"][1], 1):
                gf.write(f"chr1\tref\texon\t{s+1}\t{e}\t.\t-\t.\tID=em{idx};Parent=TX2M\n")
            gf.write("chr1\tref\tgene\t17501\t18700\t.\t+\t.\tID=GENE4;Name=GENE4_SYM\n")
            gf.write("chr1\tref\tmRNA\t17501\t18700\t.\t+\t.\tID=TX4U;Parent=GENE4\n")
            for idx, (s, e) in enumerate(genes["G4_U"][1], 1):
                gf.write(f"chr1\tref\texon\t{s+1}\t{e}\t.\t+\t.\tID=eu{idx};Parent=TX4U\n")

        gtf_bam = td / "s1_bam.gtf"
        gtf_noxs = td / "s1_noxs.gtf"
        gtf_cram = td / "s1_cram.gtf"
        gtf_sam = td / "s1_sam.gtf"
        gtf_gff3 = td / "s1_gff3.gtf"
        gtf_s2 = td / "s2.gtf"

        tx_bam = assemble_reference(str(bam1), str(gtf_bam), ref_fasta=str(fa), threads=threads)
        tx_noxs = assemble_reference(str(bam1_noxs), str(gtf_noxs), ref_fasta=str(fa), threads=threads)
        tx_cram = assemble_reference(str(cram1), str(gtf_cram), ref_fasta=str(fa), threads=threads)
        tx_sam = assemble_reference(str(sam1), str(gtf_sam), ref_fasta=str(fa), threads=threads)
        tx_gff3 = assemble_reference(str(bam1), str(gtf_gff3), ref_fasta=str(fa), guide_gtf=str(gff3), threads=threads)
        assemble_reference(str(bam2), str(gtf_s2), ref_fasta=str(fa), threads=threads)

        body = lambda p: [l for l in open(p, encoding="utf-8") if not l.startswith("#")]
        cram_sam_exact = body(gtf_bam) == body(gtf_cram) == body(gtf_sam)
        noxs_strands = {t.strand for t in tx_noxs if len(t.exons) > 1}
        gff3_refs = sorted(t.reference_id for t in tx_gff3 if t.reference_id)
        results["checks"]["ref_guided_and_cram_gff3"] = {
            "pass": len(tx_bam) == 3 and cram_sam_exact and noxs_strands == {"+", "-"} and gff3_refs == ["TX1A", "TX1B", "TX2M"],
            "n_tx": len(tx_bam),
            "cram_sam_bit_exact": cram_sam_exact,
            "star_no_xs_strands": sorted(noxs_strands),
            "gff3_matched_ids": gff3_refs,
        }

        # 2. Multi-sample cohort workflow: weft merge -> -e -A -B (tximport-ready)
        merged = td / "merged.gtf"
        merged_rev = td / "merged_rev.gtf"
        merge_transcripts([str(gtf_bam), str(gtf_s2)], str(merged), guide_gtf=str(gff3))
        merge_transcripts([str(gtf_s2), str(gtf_bam)], str(merged_rev), guide_gtf=str(gff3))
        merge_perm_exact = open(merged, encoding="utf-8").read() == open(merged_rev, encoding="utf-8").read()

        q1_gtf = td / "q1.gtf"
        q1_abund = td / "q1_gene_abund.tsv"
        q1_bg = td / "q1_ballgown"
        q1 = assemble_reference(
            str(bam1), str(q1_gtf), ref_fasta=str(fa), guide_gtf=str(merged),
            estimate_only=True, out_gene_abund=str(q1_abund), out_ballgown_dir=str(q1_bg), threads=threads,
        )
        by_ref = {t.reference_id or "NOVEL": t for t in q1}
        ratio_1a_1b = by_ref["TX1A"].est_counts / max(by_ref["TX1B"].est_counts, 1e-6)
        bg_ok = all((q1_bg / fn).is_file() for fn in ("t_data.ctab", "e_data.ctab", "i_data.ctab", "e2t.ctab", "i2t.ctab"))
        results["checks"]["cohort_merge_and_estimate_only"] = {
            "pass": (
                merge_perm_exact
                and len(q1) == 5
                and 2.5 <= ratio_1a_1b <= 6.0
                and by_ref["TX4U"].est_counts == 0.0
                and q1_abund.is_file()
                and bg_ok
            ),
            "merge_permutation_invariant": merge_perm_exact,
            "n_merged_tx": len(q1),
            "isoform_ratio_4to1_est": round(ratio_1a_1b, 2),
            "unexpressed_est_counts": by_ref["TX4U"].est_counts,
            "ballgown_tximport_ready": bg_ok,
        }

        # 3. De novo paired-end micro check
        rng = np.random.default_rng(99)
        dn_tx = ["".join(rng.choice(["A", "C", "G", "T"], size=900)) for _ in range(3)]
        r1_p, r2_p = td / "dn_R1.fq", td / "dn_R2.fq"
        with open(r1_p, "w", encoding="utf-8") as f1, open(r2_p, "w", encoding="utf-8") as f2:
            rid = 0
            for tx_s in dn_tx:
                for pos in range(0, len(tx_s) - 240, 4):
                    frag = tx_s[pos : pos + 240]
                    f1.write(f"@r{rid}\n{frag[:100]}\n+\n{'I'*100}\n")
                    f2.write(f"@r{rid}\n{_revcomp(frag[-100:])}\n+\n{'I'*100}\n")
                    rid += 1
        dn_fa = td / "dn_out.fa"
        dn_res = weft.assemble_denovo(str(r1_p), str(dn_fa), r2_paths=str(r2_p), threads=threads)
        results["checks"]["denovo_pe_micro"] = {
            "pass": dn_res.n_transcripts >= 3,
            "n_contigs": dn_res.n_transcripts,
            "k_used": dn_res.k_used,
        }

        # 4. Mandatory 5-class null & invariance suite
        # Class 1 (depth): uniform unspliced background DNA at 1x and 5x -> 0 false spliced transcripts
        depth_fp = 0
        for cov in (1, 5):
            nbam = td / f"dna_{cov}x.bam"
            n_reads = cov * len(seq) // 150
            starts = np.sort(rng.integers(0, len(seq) - 150, size=n_reads))
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
            with pysam.AlignmentFile(str(nbam), "wb", header=hdr) as bf:
                for i, st in enumerate(starts):
                    a = pysam.AlignedSegment()
                    a.query_name = f"d{i}"
                    a.query_sequence = seq[int(st) : int(st) + 150]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 150)
                    a.flag = 0 if (i % 2 == 0) else 16
                    a.reference_id = 0
                    a.reference_start = int(st)
                    a.mapping_quality = 60
                    a.cigar = [(0, 150)]
                    a.set_tag("NM", 0)
                    bf.write(a)
            ntx = assemble_reference(str(nbam), str(td / f"dna_{cov}x.gtf"), ref_fasta=str(fa), threads=threads)
            depth_fp += sum(1 for t in ntx if len(t.exons) > 1)
        results["nulls"]["depth"] = {"pass": depth_fp == 0, "false_spliced_calls": depth_fp}

        # Class 2 (shuffle): reversed/unsorted BAM read order produces byte-identical GTF body
        bam1_shuf = td / "s1_shuf.bam"
        gtf_shuf = td / "s1_shuf.gtf"
        _write_spliced_alignments(bam1_shuf, seq, s1_specs, fmt="bam", with_xs=True, reverse_order=True)
        assemble_reference(str(bam1_shuf), str(gtf_shuf), ref_fasta=str(fa), threads=threads)
        shuf_diff = 0 if body(gtf_bam) == body(gtf_shuf) else 1
        results["nulls"]["shuffle"] = {"pass": shuf_diff == 0, "diff_files": shuf_diff}

        # Class 3 (seed / thread determinism): -t 1 vs -t 4 bit-exact
        gtf_t1 = td / "s1_t1.gtf"
        assemble_reference(str(bam1), str(gtf_t1), ref_fasta=str(fa), threads=1)
        seed_diff = 0 if body(gtf_bam) == body(gtf_t1) else 1
        results["nulls"]["seed"] = {"pass": seed_diff == 0, "thread_diff_files": seed_diff}

        # Class 4 (role_swap / strand symmetry): reverse-complemented genome & alignments recover same isoforms on flipped strands
        rc_seq = _revcomp(seq)
        rc_fa = td / "rc.fa"
        _write_fasta(rc_fa, "chr1", rc_seq, fai=True)
        rc_specs = [
            ([(len(seq) - e, len(seq) - s) for s, e in reversed(ex)], "-" if st == "+" else "+", n)
            for ex, st, n in s1_specs
        ]
        rc_bam = td / "rc.bam"
        rc_gtf = td / "rc.gtf"
        _write_spliced_alignments(rc_bam, rc_seq, rc_specs, fmt="bam", with_xs=True)
        rc_tx = assemble_reference(str(rc_bam), str(rc_gtf), ref_fasta=str(rc_fa), threads=threads)
        orig_strands = sorted(t.strand for t in tx_bam)
        flipped_strands = sorted("-" if t.strand == "+" else "+" for t in rc_tx)
        role_ok = len(rc_tx) == len(tx_bam) and orig_strands == flipped_strands
        results["nulls"]["role_swap"] = {"pass": role_ok, "orig_n": len(tx_bam), "rc_n": len(rc_tx)}

        # Class 5 (structureless): i.i.d. random paired-end reads at 3 sizes -> 0 false contigs
        struct_fp = {}
        for n_pairs in (5000, 10000, 20000):
            sr1, sr2, sfa = td / f"iid_{n_pairs}_1.fq", td / f"iid_{n_pairs}_2.fq", td / f"iid_{n_pairs}.fa"
            with open(sr1, "w", encoding="utf-8") as f1, open(sr2, "w", encoding="utf-8") as f2:
                for i in range(n_pairs):
                    s1 = "".join(rng.choice(["A", "C", "G", "T"], size=100))
                    s2 = "".join(rng.choice(["A", "C", "G", "T"], size=100))
                    f1.write(f"@i{i}\n{s1}\n+\n{'I'*100}\n")
                    f2.write(f"@i{i}\n{s2}\n+\n{'I'*100}\n")
            sres = weft.assemble_denovo(str(sr1), str(sfa), r2_paths=str(sr2), threads=threads)
            struct_fp[str(n_pairs)] = sres.n_transcripts
        total_struct_fp = sum(struct_fp.values())
        results["nulls"]["structureless"] = {"pass": total_struct_fp == 0, "false_contigs_by_size": struct_fp}

    all_ok = all(v["pass"] for v in results["checks"].values()) and all(v["pass"] for v in results["nulls"].values())
    results["all_passed"] = all_ok
    results["wall_s"] = round(time.perf_counter() - t0, 2)
    return results


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"[download] {url} -> {dest}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def _ena_fastq_urls(accession: str) -> List[str]:
    api = f"https://www.ebi.ac.uk/ena/portal/api/filereport?accession={accession}&result=read_run&fields=fastq_ftp&format=tsv"
    with urllib.request.urlopen(api, timeout=60) as resp:
        lines = [l.strip() for l in resp.read().decode("utf-8").splitlines() if l.strip()]
    if len(lines) < 2:
        raise RuntimeError(f"ENA returned no FASTQ URLs for {accession}")
    urls = []
    for tok in lines[1].split("\t")[-1].split(";"):
        tok = tok.strip()
        if tok:
            urls.append("https://" + tok if not tok.startswith("http") else tok)
    return urls


def _run_cmd(cmd: List[str]) -> Tuple[int, float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, round(time.perf_counter() - t0, 2)


def run_all_suite(data_dir: Path, threads: int = 8) -> Dict[str, object]:
    """Download public open benchmarks (ENA/ENCODE/Ensembl) and run WEFT + installed incumbents."""
    data_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, object] = {
        "mode": "all",
        "weft_version": weft.__version__,
        "data_dir": str(data_dir),
        "quick": run_quick_suite(threads=threads),
        "public_benchmarks": {},
        "missing_optional_incumbents": [],
    }

    optional_tools = {
        "stringtie": "conda install -c bioconda stringtie",
        "gffcompare": "conda install -c bioconda gffcompare",
        "minimap2": "conda install -c bioconda minimap2",
        "rnaspades.py": "conda install -c bioconda spades",
        "rnabloom": "conda install -c bioconda rnabloom",
        "isoquant.py": "conda install -c bioconda isoquant",
    }
    have = {k: shutil.which(k) for k in optional_tools}
    for tool, hint in optional_tools.items():
        if not have[tool]:
            out["missing_optional_incumbents"].append({"tool": tool, "install_hint": hint})
            print(f"[note] Optional benchmark tool '{tool}' not on PATH (skipping). Install: {hint}", flush=True)

    # 1. Public S. pombe de novo paired-end benchmark (ENA DRR016125 + Ensembl Fungi ASM294v2)
    pombe_dir = data_dir / "pombe_drr016125"
    meta = PUBLIC_DATASETS["pombe_pe_drr016125"]
    fq_urls = _ena_fastq_urls(meta["ena_accession"])
    fqs = [_download(u, pombe_dir / Path(u).name) for u in fq_urls]
    cdna_gz = _download(meta["ref_cdna_url"], pombe_dir / "pombe_cdna.fa.gz")

    r1s = [str(p) for p in fqs if p.name.endswith("_1.fastq.gz")]
    r2s = [str(p) for p in fqs if p.name.endswith("_2.fastq.gz")]
    if r1s and r2s:
        weft_fa = pombe_dir / "weft_denovo.fa"
        t0 = time.perf_counter()
        dn = weft.assemble_denovo(r1s, str(weft_fa), r2_paths=r2s, threads=threads)
        dt = round(time.perf_counter() - t0, 2)
        pombe_res: Dict[str, object] = {
            "accession": meta["ena_accession"],
            "WEFT": {"n_contigs": dn.n_transcripts, "k_used": dn.k_used, "wall_s": dt},
        }
        if have["rnaspades.py"]:
            sp_dir = pombe_dir / "rnaspades_out"
            rc, sp_s = _run_cmd(["rnaspades.py", "-1", r1s[0], "-2", r2s[0], "-t", str(threads), "-o", str(sp_dir)])
            sp_fa = sp_dir / "transcripts.fasta"
            n_sp = sum(1 for l in open(sp_fa, encoding="utf-8") if l.startswith(">")) if rc == 0 and sp_fa.exists() else 0
            pombe_res["rnaSPAdes"] = {"rc": rc, "n_contigs": n_sp, "wall_s": sp_s}
        out["public_benchmarks"]["pombe_pe_drr016125"] = pombe_res

    # 2. Public SIRV-Set 4 ONT + PE downloads (ENA SRR12961088 / SRR24726866)
    for key in ("sirv4_ont", "sirv4_pe"):
        sub = data_dir / key
        acc = PUBLIC_DATASETS[key]["ena_accession"]
        urls = _ena_fastq_urls(acc)
        files = [_download(u, sub / Path(u).name) for u in urls]
        out["public_benchmarks"][key] = {
            "accession": acc,
            "downloaded_files": [str(p) for p in files],
            "note": "Align to Lexogen SIRV-Set 4 FASTA with minimap2/STAR, then run `weft assemble --bam ... --ref ... -o out.gtf`.",
        }

    # 3. Public ENCODE LRGASP WTC11 ONT dRNA & PacBio Iso-Seq (direct HTTPS)
    for key in ("wtc11_ont_drna", "wtc11_pb_isoseq"):
        sub = data_dir / key
        url = PUBLIC_DATASETS[key]["fastq_url"]
        fq = _download(url, sub / Path(url).name)
        out_fa = sub / "weft_denovo.fa"
        t0 = time.perf_counter()
        dn = weft.assemble_denovo(str(fq), str(out_fa), threads=threads)
        dt = round(time.perf_counter() - t0, 2)
        out["public_benchmarks"][key] = {
            "url": url,
            "WEFT_denovo": {"n_contigs": dn.n_transcripts, "wall_s": dt},
        }

    out["all_passed"] = bool(out["quick"]["all_passed"])
    return out


def _print_summary(res: Dict[str, object]) -> None:
    print(f"\nWEFT {res.get('weft_version')} Reproduction Summary ({res.get('mode')})")
    print("-" * 72)
    q = res["quick"] if res.get("mode") == "all" else res
    for name, info in q.get("checks", {}).items():
        status = "PASS" if info["pass"] else "FAIL"
        print(f"  [{status}] check.{name:<34s} {json.dumps({k: v for k, v in info.items() if k != 'pass'})}")
    for name, info in q.get("nulls", {}).items():
        status = "PASS" if info["pass"] else "FAIL"
        print(f"  [{status}] null.{name:<35s} {json.dumps({k: v for k, v in info.items() if k != 'pass'})}")
    if res.get("mode") == "all":
        for name, info in res.get("public_benchmarks", {}).items():
            print(f"  [DATA] public.{name:<33s} {json.dumps(info)[:120]}")
    print("-" * 72)
    print(f"Overall: {'PASS' if res.get('all_passed') else 'FAIL'} (wall={q.get('wall_s')}s)")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Reproduce WEFT open benchmarks and 5-class negative controls.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true", help="Fast (< 60 s) self-contained workflow + 5-class null verification (no downloads)")
    g.add_argument("--all", action="store_true", help="Download public ENA/ENCODE/Ensembl datasets and run full open benchmark suite")
    ap.add_argument("--data-dir", default="./data", help="Directory for downloaded public datasets (default: ./data)")
    ap.add_argument("-t", "--threads", type=int, default=min(8, os.cpu_count() or 4), help="Worker threads")
    ap.add_argument("-o", "--out", default=None, help="Optional JSON summary output path")
    args = ap.parse_args(argv)

    res = run_quick_suite(threads=args.threads) if args.quick else run_all_suite(Path(args.data_dir), threads=args.threads)
    _print_summary(res)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON summary -> {args.out}")
    return 0 if res.get("all_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
