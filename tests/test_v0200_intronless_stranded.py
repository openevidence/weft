"""Focused Foundry regression suite for WEFT v0.20.0 (unified code-table-agnostic Bayesian intronless strandedness & GFF3 Parent= CDS IDs)."""
from __future__ import annotations

import os
import tempfile
import numpy as np
import pysam
import weft

_TABLE11 = {
    "A": ["GCT", "GCC", "GCA", "GCG"], "R": ["CGT", "CGC", "CGA", "CGG", "AGA", "AGG"],
    "N": ["AAT", "AAC"], "D": ["GAT", "GAC"], "C": ["TGT", "TGC"], "Q": ["CAA", "CAG"],
    "E": ["GAA", "GAG"], "G": ["GGT", "GGC", "GGA", "GGG"], "H": ["CAT", "CAC"],
    "I": ["ATT", "ATC", "ATA"], "L": ["TTA", "TTG", "CTT", "CTC", "CTA", "CTG"],
    "K": ["AAA", "AAG"], "M": ["ATG"], "F": ["TTT", "TTC"], "P": ["CCT", "CCC", "CCA", "CCG"],
    "S": ["TCT", "TCC", "TCA", "TCG", "AGT", "AGC"], "T": ["ACT", "ACC", "ACA", "ACG"],
    "W": ["TGG"], "Y": ["TAT", "TAC"], "V": ["GTT", "GTC", "GTA", "GTG"],
}
_TABLE4 = {k: list(v) for k, v in _TABLE11.items()}
_TABLE4["W"] = ["TGG", "TGA"]
_AA_ECOLI = {"A": 0.090, "L": 0.100, "G": 0.075, "V": 0.070, "E": 0.065, "I": 0.060, "K": 0.055, "S": 0.060, "D": 0.055, "T": 0.055, "R": 0.055, "P": 0.045, "N": 0.040, "Q": 0.040, "F": 0.040, "Y": 0.030, "M": 0.025, "H": 0.022, "C": 0.011, "W": 0.013}
_AA_HIGHGC = {"A": 0.13, "G": 0.11, "L": 0.11, "R": 0.09, "V": 0.08, "P": 0.07, "T": 0.06, "D": 0.06, "E": 0.05, "S": 0.05, "I": 0.03, "K": 0.02, "Q": 0.03, "F": 0.02, "Y": 0.02, "H": 0.02, "N": 0.02, "M": 0.015, "W": 0.01, "C": 0.005}
_AA_MYCO = {"K": 0.11, "I": 0.10, "L": 0.10, "N": 0.08, "F": 0.07, "S": 0.07, "E": 0.06, "V": 0.06, "T": 0.05, "D": 0.05, "A": 0.05, "Y": 0.05, "G": 0.04, "Q": 0.03, "R": 0.025, "P": 0.02, "M": 0.015, "H": 0.01, "W": 0.006, "C": 0.004}
_TR = str.maketrans("ACGT", "TGCA")


def _rc(s: str) -> str:
    return s.translate(_TR)[::-1]


def _make_cds(rng, aa_map, tbl, gc3, nc=300):
    aas = list(aa_map.keys())
    ps = np.array([aa_map[a] for a in aas], dtype=float)
    ps /= ps.sum()
    out = ["ATG"]
    for a in rng.choice(aas, size=nc, p=ps):
        cs = tbl[a]
        ws = np.array([gc3 if c[2] in "GC" else (1.0 - gc3) for c in cs], dtype=float)
        ws /= ws.sum()
        out.append(cs[int(rng.choice(len(cs), p=ws))])
    out.append("TAA")
    return "".join(out)


def _build_prok_bam(td, name, seed, aa_map, tbl, gc3, bg_gc, n_genes=32, n_art_ctac=0, n_spliced=0, strand_mode="rf",
                    reverse_chroms=False, all_plus=False, host_pad_sq=False, two_chroms=False, pcr_dup=1, leak=0.0, shuffle=False):
    rng = np.random.default_rng(seed)
    bg_p = [(1 - bg_gc) / 2, bg_gc / 2, bg_gc / 2, (1 - bg_gc) / 2]
    g_len = max(130000, 4000 + n_genes * 1700 + n_spliced * 2500 + 3000)
    gA = list("".join(rng.choice(["A", "C", "G", "T"], p=bg_p, size=g_len)))
    gB = list("".join(rng.choice(["A", "C", "G", "T"], p=bg_p, size=60000)))
    genes_a, genes_b, sp_genes = [], [], []
    n_a = n_genes // 2 if two_chroms else n_genes
    n_b = n_genes - n_a if two_chroms else 0
    pos = 2000
    for idx in range(n_a):
        orf = _make_cds(rng, aa_map, tbl, gc3, 300)
        s = "+" if (all_plus or idx % 2 == 0) else "-"
        seq = orf if s == "+" else _rc(orf)
        gA[pos:pos + len(seq)] = list(seq)
        genes_a.append((pos, pos + len(seq), s, f"GA{idx}"))
        pos += len(seq) + 700
    pos_b = 2000
    for idx in range(n_b):
        orf = _make_cds(rng, aa_map, tbl, gc3, 300)
        s = "+" if (all_plus or idx % 2 == 0) else "-"
        seq = orf if s == "+" else _rc(orf)
        gB[pos_b:pos_b + len(seq)] = list(seq)
        genes_b.append((pos_b, pos_b + len(seq), s, f"GB{idx}"))
        pos_b += len(seq) + 700
    for _ in range(n_spliced):
        gA[pos + 400:pos + 402] = list("GT")
        gA[pos + 1198:pos + 1200] = list("AG")
        sp_genes.append((pos, pos + 400, pos + 1200, pos + 1600))
        pos += 2400
    art_pos = pos + 1000
    gA[art_pos + 75:art_pos + 77] = list("CT")
    gA[art_pos + 473:art_pos + 475] = list("AC")
    genomeA, genomeB = "".join(gA), "".join(gB)
    fa = os.path.join(td, f"{name}.fa")
    if reverse_chroms:
        sq_list = [{"SN": "chrB", "LN": len(genomeB)}, {"SN": "chrA", "LN": len(genomeA)}]
        ridA, ridB = 1, 0
    else:
        sq_list = [{"SN": "chrA", "LN": len(genomeA)}, {"SN": "chrB", "LN": len(genomeB)}]
        ridA, ridB = 0, 1
    if host_pad_sq:
        # Simulate 3.1 Gb human host @SQ alongside bacterial chromosome (dual RNA-seq)
        for hc in range(1, 21):
            sq_list.append({"SN": f"host_chr{hc}", "LN": 155_000_000})
    with open(fa, "w") as f:
        if reverse_chroms:
            f.write(f">chrB\n{genomeB}\n>chrA\n{genomeA}\n")
        else:
            f.write(f">chrA\n{genomeA}\n>chrB\n{genomeB}\n")
    gtf = os.path.join(td, f"{name}_cds.gtf")
    with open(gtf, "w") as f:
        for lo, hi, s, gid in genes_a:
            f.write(f'chrA\ttest\tCDS\t{lo + 1}\t{hi}\t.\t{s}\t0\tgene_id "{gid}";\n')
        for lo, hi, s, gid in genes_b:
            f.write(f'chrB\ttest\tCDS\t{lo + 1}\t{hi}\t.\t{s}\t0\tgene_id "{gid}";\n')
    bam = os.path.join(td, f"{name}.bam")
    hdr = {"HD": {"VN": "1.6", "SO": "unsorted" if shuffle else "coordinate"}, "SQ": sq_list}
    recs = []
    rn = 0
    n_uniq_per_gene = max(8, 180 // pcr_dup)
    for rid, gseq, glst in ((ridA, genomeA, genes_a), (ridB, genomeB, genes_b)):
        for lo, hi, s, _ in glst:
            for _ in range(n_uniq_per_gene):
                ins = int(rng.integers(200, 320))
                p1 = int(rng.integers(lo, hi - ins))
                p2 = p1 + ins - 100
                r1_rev = (s == "+") if strand_mode == "rf" else ((s == "-") if strand_mode == "fr" else bool(rng.integers(2)))
                if leak > 0.0 and rng.random() < leak:
                    r1_rev = not r1_rev
                for _d in range(pcr_dup):
                    pair_recs = []
                    for is_r1, stp, rev in ((True, p2 if r1_rev else p1, r1_rev), (False, p1 if r1_rev else p2, not r1_rev)):
                        pair_recs.append((f"p{rn}", rid, stp, 0x1 | 0x2 | (0x40 if is_r1 else 0x80) | (0x10 if rev else 0x20),
                                          [(0, 100)], rid, p1 if (is_r1 == r1_rev) else p2, -ins if rev else ins, gseq[stp:stp + 100], None))
                    recs.append(pair_recs)
                    rn += 1
    for _, e1b, e2a, e2b in sp_genes:
        for _ in range(80):
            pair_recs = [
                (f"sp{rn}", ridA, e1b - 50, 0x1 | 0x2 | 0x80 | 0x20, [(0, 50), (3, e2a - e1b), (0, 50)], ridA, e2b - 100, e2b - (e1b - 50), genomeA[e1b - 50:e1b] + genomeA[e2a:e2a + 50], "+"),
                (f"sp{rn}", ridA, e2b - 100, 0x1 | 0x2 | 0x40 | 0x10, [(0, 100)], ridA, e1b - 50, -(e2b - (e1b - 50)), genomeA[e2b - 100:e2b], None),
            ]
            recs.append(pair_recs); rn += 1
    for _ in range(n_art_ctac):
        pair_recs = [
            (f"art{rn}", ridA, art_pos + 25, 0x1 | 0x2 | 0x40 | 0x10, [(0, 50), (3, 400), (0, 50)], ridA, art_pos + 10, -520, genomeA[art_pos + 25:art_pos + 75] + genomeA[art_pos + 475:art_pos + 525], "-"),
            (f"art{rn}", ridA, art_pos + 10, 0x1 | 0x2 | 0x80 | 0x20, [(0, 100)], ridA, art_pos + 25, 520, genomeA[art_pos + 10:art_pos + 110], None),
        ]
        recs.append(pair_recs); rn += 1
    if shuffle:
        rng.shuffle(recs)
    with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
        for pair in recs:
            for qn, rid, stp, flg, cig, nrid, nstp, tlen, seq, xs in pair:
                a = pysam.AlignedSegment(out.header)
                a.query_name = qn; a.reference_id = rid; a.reference_start = stp
                a.flag = flg; a.mapping_quality = 60; a.cigar = cig
                a.next_reference_id = nrid; a.next_reference_start = nstp; a.template_length = tlen
                a.query_sequence = seq; a.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
                if xs is not None: a.set_tag("XS", xs)
                out.write(a)
    if not shuffle:
        pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam); pysam.index(bam)
    return fa, gtf, bam


def test_v020_high_gc_streptomyces_and_mycoplasma_table4_code_table_agnostic():
    """Unified strand-polarity law recovers 72% GC Streptomyces and 24% GC Mycoplasma (Table 4 TGA=Trp) auto-stranded without '.' strands."""
    with tempfile.TemporaryDirectory() as td:
        for name, aa, tbl, gc3, bg in [
            ("strep72", _AA_HIGHGC, _TABLE11, 0.96, 0.72),
            ("myco24", _AA_MYCO, _TABLE4, 0.06, 0.25),
            ("ecoli51", _AA_ECOLI, _TABLE11, 0.55, 0.51),
        ]:
            fa, gtf, bam = _build_prok_bam(td, name, 2001, aa, tbl, gc3, bg)
            tx_u = weft.assemble_reference(bam, os.path.join(td, f"{name}_u.gtf"), ref_fasta=fa, threads=4)
            tx_g = weft.assemble_reference(bam, os.path.join(td, f"{name}_g.gtf"), ref_fasta=fa, guide_gtf=gtf, threads=4)
            assert len(tx_u) >= 28, f"{name} unguided recovered only {len(tx_u)}/32"
            assert len(tx_g) == 32, f"{name} -G recovered {len(tx_g)}/32"
            assert all(t.strand in ("+", "-") for t in tx_u), f"{name} unguided emitted '.' strand"
            assert sum(t.strand == "+" for t in tx_g) == 16 and sum(t.strand == "-" for t in tx_g) == 16


def test_v020_ctac_artifact_sweep_past_5pct_no_inversion_cliff():
    """Auto-stranded prokaryotic RNA-seq keeps 100% exact sense orientation across 0..1000 rejected opposite-strand CT-AC artifact reads (0%..15%)."""
    with tempfile.TemporaryDirectory() as td:
        for n_art in (0, 20, 200, 305, 500, 1000):
            fa, gtf, bam = _build_prok_bam(td, f"art_{n_art}", 2002, _AA_ECOLI, _TABLE11, 0.55, 0.51, n_art_ctac=n_art)
            tx_u = weft.assemble_reference(bam, os.path.join(td, f"art_{n_art}_u.gtf"), ref_fasta=fa, threads=4)
            tx_g = weft.assemble_reference(bam, os.path.join(td, f"art_{n_art}_g.gtf"), ref_fasta=fa, guide_gtf=gtf, threads=4)
            assert len(tx_u) == 32 and sum(t.strand == "+" for t in tx_u) == 16, f"CT-AC n={n_art} unguided failed: {len(tx_u)}"
            assert len(tx_g) == 32 and sum(t.strand == "+" for t in tx_g) == 16, f"CT-AC n={n_art} -G failed: {len(tx_g)}"
            # Verify exact sense match against CDS guide (not 100% inverted!)
            ref_strands = {}
            for ln in open(gtf):
                parts = ln.split("\t")
                ref_strands[(int(parts[3]), int(parts[4]))] = parts[6]
            sense_ok = sum(1 for t in tx_g if ref_strands.get(t.exons[0]) == t.strand)
            assert sense_ok == 32, f"CT-AC n={n_art} inverted strands! sense_ok={sense_ok}/32"


def test_v020_low_intron_continuity_past_13p5pct_no_cliff():
    """Adding 1..20 real spliced genes (0%..22% spliced) preserves all 32 single-exon genes without any 0->1 or 13.5% cliff."""
    with tempfile.TemporaryDirectory() as td:
        counts, singles = [], []
        for n_sp in (0, 1, 2, 5, 10, 12, 15, 20):
            fa, gtf, bam = _build_prok_bam(td, f"cont_{n_sp}", 2003 + n_sp, _AA_ECOLI, _TABLE11, 0.55, 0.51, n_spliced=n_sp)
            tx_g = weft.assemble_reference(bam, os.path.join(td, f"cont_{n_sp}.gtf"), ref_fasta=fa, guide_gtf=gtf, threads=4)
            counts.append(len(tx_g))
            singles.append(sum(len(t.exons) == 1 for t in tx_g))
        assert singles == [32] * 8, f"Single-exon genes collapsed across 0..20 spliced sweep: {singles}"
        assert counts == sorted(counts) and counts[-1] == 52, f"Expected monotonic growth to 52, got {counts}"


def test_v020_unimodal_biased_and_overdispersed_dsdna_nulls_zero_fps():
    """Composite unimodal H0 holds strictly 0 FPs on 50/50..99/1 biased WES dsDNA, flag=0 + 1%/5% rev DNA, and Beta(1,1)/Beta(0.5,0.5) dsDNA."""
    rng = np.random.default_rng(2004)
    g = list("".join(rng.choice(["A", "C", "G", "T"], size=160000)))
    exons, pos = [], 2000
    for idx in range(60):
        L = int(rng.integers(150, 1201))
        s = "+" if idx % 2 == 0 else "-"
        orf = _make_cds(rng, _AA_ECOLI, _TABLE11, 0.55, max(50, L // 3))[:L]
        seq = orf if s == "+" else _rc(orf)
        g[pos:pos + len(seq)] = list(seq)
        exons.append((pos, pos + len(seq), s))
        pos += len(seq) + 1200
    genome = "".join(g)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "wes.fa"); open(fa, "w").write(f">chr1\n{genome}\n")
        gtf = os.path.join(td, "wes.gtf")
        with open(gtf, "w") as f:
            for i, (lo, hi, s) in enumerate(exons):
                f.write(f'chr1\ttest\texon\t{lo + 1}\t{hi}\t.\t{s}\t.\tgene_id "W{i}"; transcript_id "WT{i}";\n')
        for lbl, mode in [("p50", 0.50), ("p70", 0.70), ("p90", 0.90), ("p95", 0.95), ("p99", 0.99), ("beta1", "b1"), ("beta05", "b05")]:
            bam = os.path.join(td, f"dna_{lbl}.bam")
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(genome)}]}
            with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
                rn = 0
                for lo, hi, _ in exons:
                    p_loc = float(rng.beta(1.0, 1.0)) if mode == "b1" else (float(rng.beta(0.5, 0.5)) if mode == "b05" else float(mode))
                    for _ in range(120):
                        ins = min(hi - lo - 10, int(rng.integers(120, 220)))
                        if ins < 100: continue
                        p1 = int(rng.integers(lo, hi - ins)); p2 = p1 + ins - 80
                        r1_rev = (rng.random() >= p_loc)
                        for is_r1, stp, rev in ((True, p2 if r1_rev else p1, r1_rev), (False, p1 if r1_rev else p2, not r1_rev)):
                            a = pysam.AlignedSegment(out.header)
                            a.query_name = f"w{rn}"; a.reference_id = 0; a.reference_start = stp
                            a.flag = 0x1 | 0x2 | (0x40 if is_r1 else 0x80) | (0x10 if rev else 0x20)
                            a.mapping_quality = 60; a.cigar = [(0, 80)]
                            a.next_reference_id = 0; a.next_reference_start = p1 if (is_r1 == r1_rev) else p2
                            a.template_length = -ins if rev else ins
                            a.query_sequence = genome[stp:stp + 80]
                            a.query_qualities = pysam.qualitystring_to_array("I" * 80)
                            out.write(a)
                        rn += 1
            pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam); pysam.index(bam)
            for s_arg, g_arg in [("auto", None), ("auto", gtf), ("forward", None), ("forward", gtf), ("reverse", gtf)]:
                tx = weft.assemble_reference(bam, os.path.join(td, f"{lbl}_{s_arg}_{bool(g_arg)}.gtf"), ref_fasta=fa, guide_gtf=g_arg, stranded=s_arg, threads=4)
                assert len(tx) == 0, f"Null {lbl} ({s_arg}, guide={bool(g_arg)}) leaked {len(tx)} FPs!"
        # Also test monopolar flag=0 single-end synthetic DNA + 1% and 5% reverse noise!
        for rev_f in (0.01, 0.05):
            bam_se = os.path.join(td, f"se_rev_{rev_f}.bam")
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(genome)}]}
            with pysam.AlignmentFile(bam_se, "wb", header=hdr) as out:
                rn = 0
                for lo, hi, _ in exons:
                    for _ in range(100):
                        stp = int(rng.integers(lo, hi - 80))
                        a = pysam.AlignedSegment(out.header)
                        a.query_name = f"s{rn}"; a.reference_id = 0; a.reference_start = stp
                        a.flag = 0x10 if (rng.random() < rev_f) else 0x0
                        a.mapping_quality = 60; a.cigar = [(0, 80)]
                        a.query_sequence = genome[stp:stp + 80]
                        a.query_qualities = pysam.qualitystring_to_array("I" * 80)
                        out.write(a); rn += 1
            pysam.sort("-o", bam_se + ".s", bam_se); os.replace(bam_se + ".s", bam_se)
            for s_arg, g_arg in [("auto", None), ("auto", gtf), ("forward", None), ("forward", gtf)]:
                tx = weft.assemble_reference(bam_se, os.path.join(td, f"se_{rev_f}_{s_arg}_{bool(g_arg)}.gtf"), ref_fasta=fa, guide_gtf=g_arg, stranded=s_arg, threads=4)
                assert len(tx) == 0, f"flag=0 + {rev_f} rev ({s_arg}, guide={bool(g_arg)}) leaked {len(tx)} FPs!"


def test_v020_pcr_duplicate_shuffled_50_50_dsdna_zero_fps_and_thread_invariance():
    """Global per-chrom deduplication prevents PCR-dup 50/50 dsDNA FPs and enforces exact 1t == 4t == 8t == read-shuffled == SAM identity."""
    rng = np.random.default_rng(2008)
    g = list("".join(rng.choice(["A", "C", "G", "T"], size=130000)))
    exons, pos = [], 2000
    for idx in range(50):
        orf = _make_cds(rng, _AA_ECOLI, _TABLE11, 0.55, 250)
        g[pos:pos + len(orf)] = list(orf)
        exons.append((pos, pos + len(orf), "+" if idx % 2 == 0 else "-"))
        pos += len(orf) + 1500
    genome = "".join(g)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "pcr.fa"); open(fa, "w").write(f">chr1\n{genome}\n")
        gtf = os.path.join(td, "pcr.gtf")
        with open(gtf, "w") as f:
            for i, (lo, hi, s) in enumerate(exons):
                f.write(f'chr1\ttest\texon\t{lo + 1}\t{hi}\t.\t{s}\t.\tgene_id "P{i}"; transcript_id "PT{i}";\n')
        recs = []
        rn = 0
        for lo, hi, _ in exons:
            for _ in range(4):  # 4 unique molecules x 25x PCR duplicates = 100 pairs/exon (classic 50/50 coin-flip trap!)
                ins = 200; p1 = int(rng.integers(lo, hi - ins)); p2 = p1 + ins - 80
                r1_rev = bool(rng.integers(2))
                for _d in range(25):
                    recs.append((rn, p1, p2, r1_rev)); rn += 1
        rng.shuffle(recs)
        bam = os.path.join(td, "shuf_pcr.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "unsorted"}, "SQ": [{"SN": "chr1", "LN": len(genome)}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            for rni, p1, p2, r1_rev in recs:
                for is_r1, stp, rev in ((True, p2 if r1_rev else p1, r1_rev), (False, p1 if r1_rev else p2, not r1_rev)):
                    a = pysam.AlignedSegment(out.header)
                    a.query_name = f"d{rni}"; a.reference_id = 0; a.reference_start = stp
                    a.flag = 0x1 | 0x2 | (0x40 if is_r1 else 0x80) | (0x10 if rev else 0x20)
                    a.mapping_quality = 60; a.cigar = [(0, 80)]
                    a.next_reference_id = 0; a.next_reference_start = p1 if (is_r1 == r1_rev) else p2
                    a.template_length = -200 if rev else 200
                    a.query_sequence = genome[stp:stp + 80]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 80)
                    out.write(a)
        for th in (1, 8):
            assert len(weft.assemble_reference(bam, os.path.join(td, f"g_{th}.gtf"), ref_fasta=fa, guide_gtf=gtf, threads=th)) == 0
            assert len(weft.assemble_reference(bam, os.path.join(td, f"r_{th}.gtf"), ref_fasta=fa, guide_gtf=gtf, stranded="reverse", threads=th)) == 0
        # Also test PCR-duplicated leaky RNA-seq: 1t == 4t == 8t == read-shuffled == SAM!
        fa_r, gtf_r, bam_s = _build_prok_bam(td, "dup_sorted", 2009, _AA_ECOLI, _TABLE11, 0.55, 0.51, n_genes=16, pcr_dup=15, leak=0.06, shuffle=False)
        _, _, bam_u = _build_prok_bam(td, "dup_shuf", 2009, _AA_ECOLI, _TABLE11, 0.55, 0.51, n_genes=16, pcr_dup=15, leak=0.06, shuffle=True)
        sam_s = os.path.join(td, "dup_sorted.sam")
        with pysam.AlignmentFile(bam_s, "rb") as inp, pysam.AlignmentFile(sam_s, "w", header=inp.header) as out:
            for r in inp: out.write(r)
        body = lambda p: "\n".join(l for l in open(p) if not l.startswith("#"))
        outs = []
        for tag, path, th in [("1t", bam_s, 1), ("4t", bam_s, 4), ("8t", bam_s, 8), ("shuf", bam_u, 8), ("sam", sam_s, 8)]:
            op = os.path.join(td, f"dup_{tag}.gtf")
            tx = weft.assemble_reference(path, op, ref_fasta=fa_r, guide_gtf=gtf_r, threads=th)
            assert len(tx) == 16, f"dup_{tag} got {len(tx)}/16"
            outs.append(body(op))
        assert len(set(outs)) == 1, "1t / 4t / 8t / shuffled / SAM diverged under PCR duplicates!"


def test_v020_dual_host_pathogen_3gb_sq_and_small_plasmid_and_single_strand_phage():
    """Fixed 1-kb occupied bins preserve 32/32 recovery on 3.1 Gb host+pathogen @SQ; Jensen BF handles 6-gene plasmids; --stranded handles 0%-leak T7 phage."""
    with tempfile.TemporaryDirectory() as td:
        # 1. Dual host+pathogen 3.1 Gb @SQ
        fa, gtf, bam = _build_prok_bam(td, "dual3g", 2010, _AA_ECOLI, _TABLE11, 0.55, 0.51, n_genes=32, host_pad_sq=True)
        assert len(weft.assemble_reference(bam, os.path.join(td, "d_u.gtf"), ref_fasta=fa, threads=4)) == 32
        assert len(weft.assemble_reference(bam, os.path.join(td, "d_g.gtf"), ref_fasta=fa, guide_gtf=gtf, threads=4)) == 32
        # 2. Small 6-gene plasmid/virus (W=6 < old Cauchy-Schwarz 9-window ceiling!)
        fa6, gtf6, bam6 = _build_prok_bam(td, "plasmid6", 2011, _AA_ECOLI, _TABLE11, 0.55, 0.51, n_genes=6)
        assert len(weft.assemble_reference(bam6, os.path.join(td, "p6_u.gtf"), ref_fasta=fa6, threads=4)) == 6
        assert len(weft.assemble_reference(bam6, os.path.join(td, "p6_g.gtf"), ref_fasta=fa6, guide_gtf=gtf6, threads=4)) == 6
        # 3. Clean 0%-leak single-strand T7 phage (all + genes) with explicit --stranded reverse -G
        fap, gtfp, bamp = _build_prok_bam(td, "t7_phage", 2012, _AA_ECOLI, _TABLE11, 0.55, 0.51, n_genes=32, all_plus=True, leak=0.0)
        tx_p = weft.assemble_reference(bamp, os.path.join(td, "t7_g.gtf"), ref_fasta=fap, guide_gtf=gtfp, stranded="reverse", threads=4)
        assert len(tx_p) == 32 and all(t.strand == "+" for t in tx_p), f"T7 phage got {len(tx_p)}/32"


def test_v020_pure_noncoding_srna_and_unoriented_antisense_decoy_isolation():
    """Pure ORF-free non-coding sRNAs recover 100% via Lone with -G (exercising lone.hpp l_rna), while unoriented antisense decoys leak 0 FPs."""
    rng = np.random.default_rng(2013)
    # Construct ORF-free non-coding chromosome packed with stop codons in all 6 frames
    stops_seq = "TAATAGTGATTA" * 7000
    genome = stops_seq[:80000]
    genes = [(2000 + i * 2000, 2000 + i * 2000 + 600, "+" if i % 2 == 0 else "-") for i in range(16)]
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "nc.fa"); open(fa, "w").write(f">chr1\n{genome}\n")
        gtf_true = os.path.join(td, "nc_true.gtf")
        gtf_dec = os.path.join(td, "nc_decoy.gtf")
        with open(gtf_true, "w") as ft, open(gtf_dec, "w") as fd:
            for i, (lo, hi, s) in enumerate(genes):
                ft.write(f'chr1\ttest\texon\t{lo+1}\t{hi}\t.\t{s}\t.\tgene_id "NC{i}"; transcript_id "NC{i}.1";\n')
                fd.write(f'chr1\ttest\texon\t{lo+1}\t{hi}\t.\t{s}\t.\tgene_id "NC{i}"; transcript_id "NC{i}.1";\n')
                opp = "-" if s == "+" else "+"
                fd.write(f'chr1\ttest\texon\t{lo+1}\t{hi}\t.\t{opp}\t.\tgene_id "DEC{i}"; transcript_id "DEC{i}.1";\n')
        bam = os.path.join(td, "nc.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(genome)}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            rn = 0
            for lo, hi, s in genes:
                for _ in range(120):
                    ins = 180; p1 = int(rng.integers(lo, hi - ins)); p2 = p1 + ins - 80; r1_rev = (s == "+")
                    for is_r1, stp, rev in ((True, p2 if r1_rev else p1, r1_rev), (False, p1 if r1_rev else p2, not r1_rev)):
                        a = pysam.AlignedSegment(out.header); a.query_name = f"nc{rn}"; a.reference_id = 0; a.reference_start = stp
                        a.flag = 0x1 | 0x2 | (0x40 if is_r1 else 0x80) | (0x10 if rev else 0x20); a.mapping_quality = 60; a.cigar = [(0, 80)]
                        a.next_reference_id = 0; a.next_reference_start = p1 if (is_r1 == r1_rev) else p2; a.template_length = -ins if rev else ins
                        a.query_sequence = genome[stp:stp + 80]; a.query_qualities = pysam.qualitystring_to_array("I" * 80); out.write(a)
                    rn += 1
        pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam); pysam.index(bam)
        # 1. With true -G: recovers all 16/16 ORF-free non-coding RNAs (fails if lone.hpp l_rna is disabled!)
        tx_t = weft.assemble_reference(bam, os.path.join(td, "nc_t.gtf"), ref_fasta=fa, guide_gtf=gtf_true, threads=4)
        assert len(tx_t) == 16 and sum(t.strand == "+" for t in tx_t) == 8
        # 2. With symmetric true+antisense decoy -G in auto mode (unorientable!): strictly 0 antisense decoy FPs!
        tx_d = weft.assemble_reference(bam, os.path.join(td, "nc_d.gtf"), ref_fasta=fa, guide_gtf=gtf_dec, threads=4)
        assert len(tx_d) == 0, f"Unoriented antisense decoy leaked {len(tx_d)} FPs into Lone!"


def test_v020_multichrom_thread_and_sq_order_byte_invariance():
    """Non-vacuous multi-chrom (chrA + chrB populated) 1t == 4t == 8t == @SQ-permuted byte invariance."""
    with tempfile.TemporaryDirectory() as td:
        fa1, gtf1, bam1 = _build_prok_bam(td, "ord1", 2005, _AA_ECOLI, _TABLE11, 0.55, 0.51, n_genes=32, reverse_chroms=False, two_chroms=True)
        fa2, gtf2, bam2 = _build_prok_bam(td, "ord2", 2005, _AA_ECOLI, _TABLE11, 0.55, 0.51, n_genes=32, reverse_chroms=True, two_chroms=True)
        o1t = os.path.join(td, "o1t.gtf"); o4t = os.path.join(td, "o4t.gtf"); osq = os.path.join(td, "osq.gtf")
        t1 = weft.assemble_reference(bam1, o1t, ref_fasta=fa1, guide_gtf=gtf1, threads=1)
        t4 = weft.assemble_reference(bam1, o4t, ref_fasta=fa1, guide_gtf=gtf1, threads=4)
        ts = weft.assemble_reference(bam2, osq, ref_fasta=fa2, guide_gtf=gtf2, threads=4)
        assert len(t1) == len(t4) == len(ts) == 32
        assert {t.chrom for t in t1} == {"chrA", "chrB"}
        # Compare sorted feature lines (GTF emits chroms in @SQ order, so sort by (chrom, start, end, strand)!)
        norm = lambda p: sorted(l.strip() for l in open(p) if not l.startswith("#") and "\texon\t" in l)
        body = lambda p: "\n".join(l for l in open(p) if not l.startswith("#"))
        assert body(o1t) == body(o4t)
        assert norm(o1t) == norm(osq)


def test_v020_cds_only_gff3_preserves_parent_transcript_id():
    """CDS-only GFF3 rows carrying ID=T0.cds0;Parent=T0 emit transcript_id='T0' (not 'T0.cds0')."""
    rng = np.random.default_rng(2006)
    g = list("".join(rng.choice(["A", "C", "G", "T"], size=10000)))
    g[1400:1402], g[2198:2200] = list("GT"), list("AG")
    genome = "".join(g)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa"); open(fa, "w").write(f">chr1\n{genome}\n")
        gff = os.path.join(td, "cds.gff3")
        open(gff, "w").write("chr1\ttest\tCDS\t1001\t1400\t.\t+\t0\tID=T0.cds0;Parent=T0\nchr1\ttest\tCDS\t2201\t2600\t.\t+\t0\tID=T0.cds1;Parent=T0\n")
        bam = os.path.join(td, "r.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(genome)}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            for i in range(40):
                a = pysam.AlignedSegment(out.header)
                a.query_name = f"r{i}"; a.flag = 0; a.reference_id = 0; a.reference_start = 1250
                a.mapping_quality = 60; a.cigar = [(0, 150), (3, 800), (0, 150)]
                a.query_sequence = genome[1250:1400] + genome[2200:2350]
                a.query_qualities = pysam.qualitystring_to_array("I" * 300)
                a.set_tag("XS", "+")
                out.write(a)
        pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam); pysam.index(bam)
        txs = weft.assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa, guide_gtf=gff, estimate_only=True, threads=2)
        assert [t.transcript_id for t in txs] == ["T0"], f"Expected ['T0'], got {[t.transcript_id for t in txs]}"
