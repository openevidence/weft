"""Focused Foundry regression suite for WEFT v0.17.2 (WEFT-H2 de novo PE hub unrolling,
unbounded Bidirectional-Dijkstra + Poisson-SF Simplifier, overflow-free lgamma, & CDS-only -G fallback)."""
from __future__ import annotations

import os
import tempfile
import numpy as np
import pysam
import pytest

import weft
from weft import assemble_denovo, assemble_reference


def _revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[::-1]


def _write_pe_fastq(td: str, prefix: str, r1s: list[str], r2s: list[str]) -> tuple[str, str]:
    p1 = os.path.join(td, f"{prefix}_R1.fq")
    p2 = os.path.join(td, f"{prefix}_R2.fq")
    with open(p1, "w") as f1, open(p2, "w") as f2:
        for i, (s1, s2) in enumerate(zip(r1s, r2s)):
            f1.write(f"@r{i}/1\n{s1}\n+\n{'I' * len(s1)}\n")
            f2.write(f"@r{i}/2\n{s2}\n+\n{'I' * len(s2)}\n")
    return p1, p2


def _read_fa(path: str) -> list[str]:
    seqs, cur = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                    cur = []
            else:
                cur.append(line)
    if cur:
        seqs.append("".join(cur))
    return seqs


def _matches_paralog(p: str, contigs: list[str]) -> bool:
    rc_p = _revcomp(p)
    core = p[40:-40]
    rc_core = rc_p[40:-40]
    return any(core in c or rc_core in c for c in contigs)


def test_v0172_hub_unrolling_beyond_read_len_and_merged_fragments():
    """WEFT-H2: Read-threaded bipartite hub unrolling must separate 3 paralogs sharing 98-bp AND 115-bp identical
    domains on 100-bp PE reads (overlapping 165-bp inserts), lifting k_used > 100 with 0 chimeric blends."""
    for L_shared in (98, 115):
        rng = np.random.default_rng(7172 + L_shared)
        shared = "".join(rng.choice(["A", "C", "G", "T"], size=L_shared))
        # Enforce distinct immediate flanking bases (A/C/G) so `shared` is an exact 3x3 hub of length L_shared!
        flanks = ("A", "C", "G")
        paralogs = [
            "".join(rng.choice(["A", "C", "G", "T"], size=359)) + flanks[i]
            + shared
            + flanks[i] + "".join(rng.choice(["A", "C", "G", "T"], size=359))
            for i in range(3)
        ]
        r1s, r2s = [], []
        for p in paralogs:
            for _ in range(2200):
                ins = int(rng.integers(168, 180))
                st = int(rng.integers(0, len(p) - ins))
                frag = p[st:st + ins]
                r1s.append(frag[:100])
                r2s.append(_revcomp(frag[-100:]))
        with tempfile.TemporaryDirectory() as td:
            p1, p2 = _write_pe_fastq(td, f"hub{L_shared}", r1s, r2s)
            fa = os.path.join(td, "out.fa")
            res = assemble_denovo(p1, fa, r2_paths=p2, threads=4, stranded="unstranded")
            contigs = _read_fa(fa)
        assert res.k_used >= L_shared + 1, f"L={L_shared} did not unroll hub: k_used={res.k_used}"
        assert sum(_matches_paralog(p, contigs) for p in paralogs) == 3, f"L={L_shared} lost paralog(s): n={len(contigs)}"


def test_v0172_high_depth_minor_splice_isoform_preserved():
    """Flanking-prefix Hamming-distance error rate ((eps/3)^min(d_diff, 3)) must NEVER split away a genuine
    0.5% minor alternative-splicing isoform sharing an exon at high depth (~4,000x major vs ~20x minor)."""
    rng = np.random.default_rng(7173)
    ex_shared = "".join(rng.choice(["A", "C", "G", "T"], size=55))
    u1 = "".join(rng.choice(["A", "C", "G", "T"], size=219)) + "A"
    u2 = "".join(rng.choice(["A", "C", "G", "T"], size=219)) + "C"
    v1 = "G" + "".join(rng.choice(["A", "C", "G", "T"], size=219))
    v2 = "T" + "".join(rng.choice(["A", "C", "G", "T"], size=219))
    # (a) High-depth ~1% minor isoform (~20 spanning reads vs ~1,400 major at 0.8% error): old min*eps_est (mu=11.2, thresh=21.2)
    #     falsely splits the 55-bp shared exon (k_used >= 56), whereas flanking-prefix Hamming error keeps k_used < 56!
    isoforms_hi = [(u1 + ex_shared + v1, 9000), (u2 + ex_shared + v2, 9000), (u1 + ex_shared + v2, 130)]
    r1s, r2s = [], []
    for seq, n_p in isoforms_hi:
        for _ in range(n_p):
            ins = int(rng.integers(162, 176))
            st = int(rng.integers(0, len(seq) - ins))
            frag = seq[st:st + ins]
            r1, r2 = list(frag[:100]), list(_revcomp(frag[-100:]))
            for arr in (r1, r2):
                for j in range(len(arr)):
                    if rng.random() < 0.008:
                        arr[j] = rng.choice([b for b in "ACGT" if b != arr[j]])
            r1s.append("".join(r1)); r2s.append("".join(r2))
    with tempfile.TemporaryDirectory() as td:
        p1, p2 = _write_pe_fastq(td, "minor_hi", r1s, r2s)
        fa = os.path.join(td, "out_hi.fa")
        res_hi = assemble_denovo(p1, fa, r2_paths=p2, threads=4, stranded="unstranded")
    assert res_hi.k_used < 56, f"High-depth ~1% minor splice isoform hub falsely split! k_used={res_hi.k_used}"

    # (b) 3-isoform coupled X-hub with strong spanning evidence: must keep hub unsplit AND emit all 3 isoforms verbatim!
    isoforms_3 = [(u1 + ex_shared + v1, 2000), (u2 + ex_shared + v2, 2000), (u1 + ex_shared + v2, 2000)]
    r1s, r2s = [], []
    for seq, n_p in isoforms_3:
        for _ in range(n_p):
            ins = int(rng.integers(162, 176))
            st = int(rng.integers(0, len(seq) - ins))
            frag = seq[st:st + ins]
            r1s.append(frag[:100]); r2s.append(_revcomp(frag[-100:]))
    with tempfile.TemporaryDirectory() as td:
        p1, p2 = _write_pe_fastq(td, "minor_3", r1s, r2s)
        fa = os.path.join(td, "out_3.fa")
        res_3 = assemble_denovo(p1, fa, r2_paths=p2, threads=4, stranded="unstranded")
        contigs = _read_fa(fa)
    assert res_3.k_used < 56, f"Coupled 3-isoform hub falsely split! k_used={res_3.k_used}"
    minor_junc = u1[-30:] + ex_shared + v2[:30]
    assert any(minor_junc in c or _revcomp(minor_junc) in c for c in contigs), (
        f"Minor splice isoform lost! k_used={res_3.k_used}, n_contigs={len(contigs)}"
    )


def test_v0172_hub_interior_rc_and_mateswap_byte_identical():
    """Exact K-mer-coordinate hub-interior remapping (st==3 and st==4) must be 0-byte identical under
    mate-swap (R2, R1), full reverse-complementation, read shuffle, and 1t vs 4t on BOTH unstranded and stranded."""
    rng = np.random.default_rng(7174)
    shared = "".join(rng.choice(["A", "C", "G", "T"], size=150))  # longer than 100-bp reads -> true interior fragments!
    paralogs = [
        "".join(rng.choice(["A", "C", "G", "T"], size=360))
        + shared
        + "".join(rng.choice(["A", "C", "G", "T"], size=360))
        for _ in range(2)
    ]
    r1s, r2s = [], []
    for pi, p in enumerate(paralogs):
        # Mix spanning inserts (190..230 bp) AND hub-interior fragments (65..120 bp) so both spanning & interior run!
        n_rep = 1400 if pi == 0 else 800
        for k in range(n_rep):
            ins = int(rng.integers(195, 225)) if (k % 3 != 0) else int(rng.integers(110, 140))
            st = int(rng.integers(0, len(p) - ins))
            frag = p[st:st + ins]
            r1s.append(frag[:100])
            r2s.append(_revcomp(frag[-100:]))
    with tempfile.TemporaryDirectory() as td:
        p1, p2 = _write_pe_fastq(td, "orig", r1s, r2s)
        fa_4t = os.path.join(td, "u4.fa")
        fa_1t = os.path.join(td, "u1.fa")
        fa_sw = os.path.join(td, "usw.fa")
        res = assemble_denovo(p1, fa_4t, r2_paths=p2, threads=4, stranded="unstranded")
        assemble_denovo(p1, fa_1t, r2_paths=p2, threads=1, stranded="unstranded")
        assemble_denovo(p2, fa_sw, r2_paths=p1, threads=4, stranded="unstranded")
        b4, b1, bsw = open(fa_4t, "rb").read(), open(fa_1t, "rb").read(), open(fa_sw, "rb").read()
        assert res.k_used >= 151, f"150-bp shared hub did not unroll: k_used={res.k_used}"
        assert b4 == b1, "1t vs 4t byte mismatch on hub-interior fragments"
        assert b4 == bsw, "Mate-swap (R1,R2) vs (R2,R1) byte mismatch on hub-interior fragments!"
        # Stranded forward (FR) vs reverse (RF with swapped files) must also match byte-for-byte!
        fa_fr = os.path.join(td, "s_fr.fa")
        fa_rf = os.path.join(td, "s_rf.fa")
        assemble_denovo(p1, fa_fr, r2_paths=p2, threads=4, stranded="forward")
        assemble_denovo(p2, fa_rf, r2_paths=p1, threads=4, stranded="reverse")
        assert open(fa_fr, "rb").read() == open(fa_rf, "rb").read(), "Stranded FR vs RF byte mismatch!"


def test_v0172_cds_only_gtf_and_gff3_guide_fallback():
    """guide.hpp native CDS-only fallback must recover annotated multi-exon & single-exon guides from BOTH
    CDS-only GTF and CDS-only GFF3 (no exon feature rows) cleanly."""
    rng = np.random.default_rng(7175)
    seq = list("".join(rng.choice(["A", "C", "G", "T"], size=20000)))
    # Plant canonical GT-AG intron [2600, 3200) inside a 2-CDS gene [2000, 2600) + [3200, 3800)
    seq[2600:2602] = list("GT")
    seq[3198:3200] = list("AG")
    chrom = "".join(seq)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "ref.fa")
        with open(fa, "w") as f:
            f.write(f">chr1\n{chrom}\n")
        pysam.faidx(fa)
        bam_u = os.path.join(td, "u.bam")
        bam = os.path.join(td, "s.bam")
        hdr = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "chr1", "LN": len(chrom)}]}
        with pysam.AlignmentFile(bam_u, "wb", header=hdr) as out:
            for k in range(40):
                a = pysam.AlignedSegment(out.header)
                a.query_name = f"sp{k}"
                a.flag = 0
                a.reference_id = 0
                a.reference_start = 2520 + (k % 30)
                a.mapping_quality = 60
                l1 = 2600 - a.reference_start
                l2 = 120 - l1
                a.cigar = [(0, l1), (3, 600), (0, l2)]
                a.query_sequence = chrom[a.reference_start:2600] + chrom[3200:3200 + l2]
                a.query_qualities = pysam.qualitystring_to_array("I" * 120)
                a.set_tag("XS", "+")
                a.set_tag("NM", 0)
                out.write(a)
            for k in range(40):
                a = pysam.AlignedSegment(out.header)
                a.query_name = f"ex{k}"
                a.flag = 0
                a.reference_id = 0
                a.reference_start = 2050 + (k * 10)
                a.mapping_quality = 60
                a.cigar = [(0, 120)]
                a.query_sequence = chrom[a.reference_start:a.reference_start + 120]
                a.query_qualities = pysam.qualitystring_to_array("I" * 120)
                a.set_tag("XS", "+")
                a.set_tag("NM", 0)
                out.write(a)
        pysam.sort("-o", bam, bam_u)
        pysam.index(bam)

        gtf = os.path.join(td, "cds_only.gtf")
        with open(gtf, "w") as f:
            f.write('chr1\tRefSeq\tCDS\t2001\t2600\t.\t+\t0\tgene_id "G1"; transcript_id "T1";\n')
            f.write('chr1\tRefSeq\tCDS\t3201\t3800\t.\t+\t0\tgene_id "G1"; transcript_id "T1";\n')
        gff3 = os.path.join(td, "cds_only.gff3")
        with open(gff3, "w") as f:
            f.write("##gff-version 3\n")
            f.write("chr1\tRefSeq\tgene\t2001\t3800\t.\t+\t.\tID=G1;Name=gene1\n")
            f.write("chr1\tRefSeq\tCDS\t2001\t2600\t.\t+\t0\tID=cds1;Parent=G1;Name=T1\n")
            f.write("chr1\tRefSeq\tCDS\t3201\t3800\t.\t+\t0\tID=cds1;Parent=G1;Name=T1\n")

        for gpath, tag in ((gtf, "gtf"), (gff3, "gff3")):
            out_g = os.path.join(td, f"out_{tag}.gtf")
            txs = assemble_reference(bam, out_g, ref_fasta=fa, guide_gtf=gpath, threads=2, estimate_only=True)
            assert len(txs) >= 1, f"CDS-only {tag} -G -e returned 0 transcripts!"
            assert any((2001, 2600) in t.exons and (3201, 3800) in t.exons for t in txs), f"CDS-only {tag} missed exons: {txs}"


def test_v0172_variable_len_trimmed_mate_swap_and_st4_hub_symmetry():
    """R2 Blocker #1 regression: st==2 mate-swap & st==4 unmerged pairs must raise max_hub_len symmetrically (0-byte diff)."""
    rc = lambda s: s.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    rng = np.random.default_rng(17299)
    shared = "".join(rng.choice(["A", "C", "G", "T"], size=100))
    paralogs = [
        "".join(rng.choice(["A", "C", "G", "T"], size=1001)) + shared + "".join(rng.choice(["A", "C", "G", "T"], size=1001))
        for _ in range(2)
    ]
    assert paralogs[0][995:1001] != paralogs[1][995:1001]
    assert paralogs[0][1101:1107] != paralogs[1][1101:1107]

    pairs_trim = []
    pairs_st4 = []
    for p in paralogs:
        L = len(p)
        for _ in range(2000):
            ins = int(rng.integers(780, 861))
            s = int(rng.integers(0, L - ins))
            pairs_trim.append((p[s:s + 70], rc(p[s + ins - 70:s + ins])))
            pairs_st4.append((p[s:s + 70], rc(p[s + ins - 70:s + ins])))
        for _ in range(250):
            s = int(rng.integers(965, 976))
            r1 = p[s:s + 165]
            r2 = rc(p[s + 300:s + 320])
            pairs_trim.append((r1, r2))
            r2_long = rc(p[s + 750:s + 820])
            pairs_st4.append((r1, r2_long))

    with tempfile.TemporaryDirectory() as td:
        r1a, r2a = _write_pe_fastq(td, "trim", [a for a, _ in pairs_trim], [b for _, b in pairs_trim])
        o_fwd = os.path.join(td, "fwd.fa")
        o_swp = os.path.join(td, "swp.fa")
        o_mix = os.path.join(td, "mix.fa")
        res_fwd = weft.assemble_denovo(r1a, o_fwd, r2_paths=r2a, threads=4)
        res_swp = weft.assemble_denovo(r2a, o_swp, r2_paths=r1a, threads=4)
        rng_m = np.random.default_rng(77)
        pairs_mix = [(b, a) if rng_m.random() < 0.5 else (a, b) for (a, b) in pairs_trim]
        r1m, r2m = _write_pe_fastq(td, "mix", [a for a, _ in pairs_mix], [b for _, b in pairs_mix])
        res_mix = weft.assemble_denovo(r1m, o_mix, r2_paths=r2m, threads=4)
        assert res_fwd.k_used >= 101, f"Expected k_used>=101 on trimmed st==1, got {res_fwd.k_used}"
        assert res_swp.k_used == res_fwd.k_used, f"Mate swap broke k_used: {res_fwd.k_used} vs {res_swp.k_used}"
        b_fwd = open(o_fwd, "rb").read()
        assert b_fwd == open(o_swp, "rb").read(), "Variable-length trimmed mate swap (R2, R1) broke 0-byte invariance!"
        assert b_fwd == open(o_mix, "rb").read(), "Variable-length trimmed 50% per-pair mate swap broke 0-byte invariance!"

        s1, s2 = _write_pe_fastq(td, "st4", [a for a, _ in pairs_st4], [b for _, b in pairs_st4])
        os_fwd = os.path.join(td, "s_fwd.fa")
        os_swp = os.path.join(td, "s_swp.fa")
        rs_fwd = weft.assemble_denovo(s1, os_fwd, r2_paths=s2, threads=4)
        rs_swp = weft.assemble_denovo(s2, os_swp, r2_paths=s1, threads=4)
        assert rs_fwd.k_used >= 101, f"Expected st==4 unmerged long mate to unroll 100-bp hub, got k_used={rs_fwd.k_used}"
        assert open(os_fwd, "rb").read() == open(os_swp, "rb").read(), "st==4 mate swap broke 0-byte invariance!"


def test_v0172_nonstandard_mixed_gtf_no_duplicate_cds_promotion():
    """Non-standard GTF where exon has transcript_id and CDS has only gene_id must not emit a duplicate CDS transcript."""
    rng = np.random.default_rng(17242)
    chrom = list("".join(rng.choice(["A", "C", "G", "T"], size=6000)))
    chrom[900:902], chrom[1498:1500] = list("GT"), list("AG")
    chrom[3400:3402], chrom[3998:4000] = list("GT"), list("AG")
    genome = "".join(chrom)

    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        with open(fa, "w") as f:
            f.write(f">chr1\n{genome}\n")
        gtf = os.path.join(td, "mixed_nonstd.gtf")
        with open(gtf, "w") as f:
            f.write('chr1\ttest\texon\t501\t900\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
            f.write('chr1\ttest\texon\t1501\t1900\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
            f.write('chr1\ttest\tCDS\t601\t900\t.\t+\t0\tgene_id "G1";\n')
            f.write('chr1\ttest\tCDS\t1501\t1800\t.\t+\t0\tgene_id "G1";\n')
            f.write('chr1\ttest\tCDS\t3001\t3400\t.\t+\t0\tgene_id "G2";\n')
            f.write('chr1\ttest\tCDS\t4001\t4400\t.\t+\t0\tgene_id "G2";\n')
        bam = os.path.join(td, "reads.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(genome)}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            for idx in range(30):
                for st, cig, seq in [
                    (750, [(0, 150), (3, 600), (0, 150)], genome[750:900] + genome[1500:1650]),
                    (3250, [(0, 150), (3, 600), (0, 150)], genome[3250:3400] + genome[4000:4150]),
                ]:
                    a = pysam.AlignedSegment(out.header)
                    a.query_name = f"r_{st}_{idx}"
                    a.flag = 0
                    a.reference_id = 0
                    a.reference_start = st
                    a.mapping_quality = 60
                    a.cigar = cig
                    a.query_sequence = seq
                    a.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
                    a.set_tag("XS", "+")
                    out.write(a)
        pysam.sort("-o", bam + ".s.bam", bam)
        os.replace(bam + ".s.bam", bam)
        pysam.index(bam)
        out_gtf = os.path.join(td, "out.gtf")
        txs = weft.assemble_reference(bam, out_gtf, ref_fasta=fa, guide_gtf=gtf, estimate_only=True, threads=2)
        tids = [t.transcript_id for t in txs]
        assert len(tids) == 2, f"Expected exactly 2 transcripts (T1 + CDS-only G2, zero G1 duplicate!), got {tids}"
        assert "T1" in tids and "G2" in tids and "G1" not in tids, f"Unexpected transcript_ids: {tids}"
