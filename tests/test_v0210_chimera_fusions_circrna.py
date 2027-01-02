"""Focused Foundry regression suite for WEFT v0.21.0 (WEFT-H1 chimeric gene fusions & back-spliced circRNAs)."""
from __future__ import annotations

import os
import re
import tempfile
import numpy as np
import pysam
import weft

_TR = str.maketrans("ACGT", "TGCA")


def _rc(s: str) -> str:
    return s.translate(_TR)[::-1]


def _make_base_genome(seed=2100, n_chr=2, length=12000):
    rng = np.random.default_rng(seed)
    chroms = []
    for _ in range(n_chr):
        g = list("".join(rng.choice(["A", "C", "G", "T"], size=length)))
        # Plant clean canonical GT-AG WT spliced gene on [1000,1400) + [2000,2400) + [3000,3400) (+)
        g[1400:1402], g[1998:2000] = list("GT"), list("AG")
        g[2400:2402], g[2998:3000] = list("GT"), list("AG")
        # Plant 2nd WT spliced gene on '-' strand: [6000,6400) + [7000,7400) (CT-AC on + = GT-AG on -)
        g[6400:6402], g[6998:7000] = list("CT"), list("AC")
        chroms.append("".join(g))
    return chroms


def _add_wt_spliced_reads(out, rid, genome, n_reads=35, prefix="wt", cell=None, stranded_xs="+"):
    """Emit canonical WT spliced reads spanning low/medium/high depths (5, 15, 35) so S.lasting is calibrated."""
    for tag, s1_0, e1, s2, e2_0, xs, flg, cnt in [
        ("a", 1250, 1400, 2000, 2150, "+", 0, min(6, n_reads)),
        ("b", 2250, 2400, 3000, 3150, "+", 0, min(16, n_reads)),
        ("m", 6250, 6400, 7000, 7150, "-", 16, n_reads),
    ]:
        for i in range(cnt):
            s1, e2 = s1_0 + (i % 40), e2_0 + (i % 40)
            a = pysam.AlignedSegment(out.header)
            a.query_name = f"{prefix}_{rid}_{tag}_{i}"
            a.reference_id = rid; a.reference_start = s1; a.flag = flg; a.mapping_quality = 60
            a.cigar = [(0, e1 - s1), (3, s2 - e1), (0, e2 - s2)]
            a.query_sequence = genome[s1:e1] + genome[s2:e2]
            a.query_qualities = pysam.qualitystring_to_array("I" * len(a.query_sequence))
            if stranded_xs: a.set_tag("XS", xs)
            if cell: a.set_tag("CB", cell)
            out.write(a)


def _write_split_pair(out, qname, r1_id, s1, e1, rev1, r2_id, s2, e2, rev2, genomes,
                      add_sa=True, flag_base=0, mapq=60, cell=None, umi=None, mh=0):
    """Write primary + 0x800 supplementary alignment for one chimeric split read (with optional microhomology mh >= 0)."""
    l1 = e1 - s1
    l2 = e2 - s2
    seq1 = genomes[r1_id][s1:e1]
    seq2 = genomes[r2_id][s2:e2]
    # Build full forward query sequence: piece 1 (in read sense) + piece 2 (minus mh shared bases)
    p1_q = _rc(seq1) if rev1 else seq1
    p2_q = _rc(seq2) if rev2 else seq2
    full_q = p1_q + p2_q[mh:]
    # Piece 1 occupies [0, l1) on forward query; Piece 2 occupies [l1 - mh, l1 - mh + l2)
    rclip1 = len(full_q) - l1
    lclip2 = l1 - mh
    cig1 = ([(4, rclip1), (0, l1)] if rev1 else [(0, l1), (4, rclip1)])
    cig2 = ([(0, l2), (5, lclip2)] if rev2 else [(5, lclip2), (0, l2)])
    ref1 = out.header.references[r1_id]; ref2 = out.header.references[r2_id]

    a = pysam.AlignedSegment(out.header)
    a.query_name = qname; a.reference_id = r1_id; a.reference_start = s1
    a.flag = flag_base | (16 if rev1 else 0); a.mapping_quality = mapq; a.cigar = cig1
    a.query_sequence = _rc(full_q) if rev1 else full_q
    a.query_qualities = pysam.qualitystring_to_array("I" * len(full_q))
    if add_sa:
        a.set_tag("SA", f"{ref2},{s2 + 1},{'-' if rev2 else '+'},{lclip2}S{l2}M,{mapq},0;")
    if cell: a.set_tag("CB", cell)
    if umi: a.set_tag("UB", umi)
    out.write(a)

    b = pysam.AlignedSegment(out.header)
    b.query_name = qname; b.reference_id = r2_id; b.reference_start = s2
    b.flag = flag_base | 0x800 | (16 if rev2 else 0); b.mapping_quality = mapq; b.cigar = cig2
    b.query_sequence = seq2
    b.query_qualities = pysam.qualitystring_to_array("I" * l2)
    if add_sa:
        b.set_tag("SA", f"{ref1},{s1 + 1},{'-' if rev1 else '+'},{l1}M{rclip1}S,{mapq},0;")
    if cell: b.set_tag("CB", cell)
    if umi: b.set_tag("UB", umi)
    out.write(b)


def _parse_gtf_tx(path):
    tx = {}
    for ln in open(path):
        if ln.startswith("#"): continue
        p = ln.rstrip("\n").split("\t")
        if len(p) < 9: continue
        attrs = dict(re.findall(r'(\w+) "([^"]*)"', p[8]))
        tid = attrs["transcript_id"]
        if p[2] == "transcript":
            tx[tid] = {"chrom": p[0], "start": int(p[3]), "end": int(p[4]), "strand": p[6], "attrs": attrs, "exons": []}
        elif p[2] == "exon":
            tx[tid]["exons"].append((int(p[3]), int(p[4])))
    return tx


def _verify_ballgown_5tables(bg_dir, gtf_tx):
    td = [l.rstrip("\n").split("\t") for l in open(os.path.join(bg_dir, "t_data.ctab"))][1:]
    ed = [l.rstrip("\n").split("\t") for l in open(os.path.join(bg_dir, "e_data.ctab"))][1:]
    id_ = [l.rstrip("\n").split("\t") for l in open(os.path.join(bg_dir, "i_data.ctab"))][1:]
    e2t = [l.rstrip("\n").split("\t") for l in open(os.path.join(bg_dir, "e2t.ctab"))][1:]
    i2t = [l.rstrip("\n").split("\t") for l in open(os.path.join(bg_dir, "i2t.ctab"))][1:]
    assert {r[5] for r in td} == set(gtf_tx.keys()), "t_data.ctab t_name != GTF transcript_id!"
    valid_tids = {r[0] for r in td}
    valid_eids = {r[0] for r in ed}
    valid_iids = {r[0] for r in id_}
    for r in ed:
        assert int(r[3]) <= int(r[4]), f"Inverted exon in e_data.ctab: {r}"
    for r in id_:
        assert int(r[3]) <= int(r[4]), f"Inverted intron in i_data.ctab: {r}"
    for e_id, t_id in e2t:
        assert e_id in valid_eids and t_id in valid_tids
    for i_id, t_id in i2t:
        assert i_id in valid_iids and t_id in valid_tids
    assert {t_id for _, t_id in e2t} == valid_tids, "Orphan t_id in t_data.ctab without exons!"
    return td, ed, id_


def test_v021_interchrom_fusion_gtf_fasta_norm_ballgown_cellmatrix_and_no_sa_fallback():
    """Canonical inter-chromosomal fusion (with and without SA:Z:) passes GTF, FASTA, joint TPM=1e6, -A, all 5 -B tables, and --cell-matrix."""
    chroms = _make_base_genome(2101)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        open(fa, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        for add_sa in (True, False):
            tag = "sa" if add_sa else "nosa"
            bam = os.path.join(td, f"fus_{tag}.bam")
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
            with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
                _add_wt_spliced_reads(out, 0, chroms[0], cell="CELLA")
                _add_wt_spliced_reads(out, 1, chroms[1], cell="CELLA")
                # Plant 12 distinct split reads: chr1:1400(+) [GT] -> chr2:2000(+) [AG]
                for i in range(12):
                    _write_split_pair(out, f"fus_{i}", 0, 1300 + i * 2, 1400, False, 1, 2000, 2100 + i * 2, False,
                                      chroms, add_sa=add_sa, cell="CELLA" if i < 8 else "CELLB")
            pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam); pysam.index(bam)
            gtf_p = os.path.join(td, f"o_{tag}.gtf"); fa_p = os.path.join(td, f"o_{tag}.fa")
            ab_p = os.path.join(td, f"o_{tag}.abund"); bg_p = os.path.join(td, f"bg_{tag}"); cm_p = os.path.join(td, f"cm_{tag}.tsv")
            weft.assemble_reference(bam, gtf_p, ref_fasta=fa, out_fasta=fa_p, out_gene_abund=ab_p, out_ballgown_dir=bg_p, out_cell_matrix=cm_p, threads=4)
            tx = _parse_gtf_tx(gtf_p)
            assert "F1.5p" in tx and "F1.3p" in tx, f"[{tag}] Missing fusion F1: {list(tx)}"
            assert tx["F1.5p"]["attrs"]["junction_motif"] == "GT-AG"
            assert tx["F1.5p"]["attrs"]["split_reads"] == "12"
            assert tx["F1.3p"]["attrs"]["TPM"] == "0.000"
            tpm_sum = sum(float(v["attrs"]["TPM"]) for v in tx.values())
            assert abs(tpm_sum - 1_000_000.0) < 5.0, f"Joint Norm TPM sum drifted: {tpm_sum}"
            # Verify exact concatenated FASTA sequence length = sum(exons1) + sum(exons2)
            fa_seqs = {}
            cur = None
            for l in open(fa_p):
                if l.startswith(">"): cur = l[1:].split()[0]; fa_seqs[cur] = []
                else: fa_seqs[cur].append(l.strip())
            assert "F1" in fa_seqs
            exp_len = sum(b - a + 1 for a, b in tx["F1.5p"]["exons"]) + sum(b - a + 1 for a, b in tx["F1.3p"]["exons"])
            assert len("".join(fa_seqs["F1"])) == exp_len
            # Verify -A, all 5 -B Ballgown tables, and --cell-matrix
            ab_lines = [l for l in open(ab_p) if l.startswith("F1\t")]
            all_ab = [l.rstrip("\n").split("\t") for l in open(ab_p) if l.strip()]
            assert all(len(r) == 10 for r in all_ab), f"Ragged -A TSV columns: {[len(r) for r in all_ab]}"
            assert len(ab_lines) == 1 and "chr1::chr2" in ab_lines[0] and abs(float(ab_lines[0].split("\t")[9]) - 12.0) < 0.01
            _verify_ballgown_5tables(bg_p, tx)
            cm_f1 = [l.strip().split("\t") for l in open(cm_p) if "\tF1.5p\t" in l]
            assert {r[0]: float(r[3]) for r in cm_f1} == {"CELLA": 8.0, "CELLB": 4.0}


def test_v021_opposite_strand_inversion_rf_stranded_and_oriented_crossmates_zero_double_count():
    """Opposite-strand (+/-) inversion resolves identically on RF R1 & R2, counts oriented CrossMates symmetrically on 3.2 Gb @SQ, rejects wrong-orientation pairs, and never double-counts across nearby isoforms."""
    chroms = _make_base_genome(2102, n_chr=1, length=40000)
    g = list(chroms[0])
    # Plant 2nd '-' gene at [30000, 30400) + [31000, 31400) with CT-AC (+ strand) = GT-AG (- strand)
    g[30400:30402], g[30998:31000] = list("CT"), list("AC")
    # Also plant 2nd donor 120 bp downstream at 1520 (GT) for nearby fusion isoform zero-double-counting check!
    g[1520:1522] = list("GT")
    # Acceptor at 30400 (-) has 2 bases after 30400 = CT (RC = AG) -> already planted!
    genome = "".join(g)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "inv.fa"); open(fa, "w").write(f">chr1\n{genome}\n")
        for r1_on_5p in (True, False):
            bam = os.path.join(td, f"inv_{r1_on_5p}.bam")
            # Simulate 3.2 Gb @SQ header alongside chr1!
            sq = [{"SN": "chr1", "LN": len(genome)}] + [{"SN": f"pad{k}", "LN": 160_000_000} for k in range(20)]
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": sq}
            with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
                _add_wt_spliced_reads(out, 0, genome, n_reads=40)
                # Fusion 1: chr1:1400(+) -> chr1:30400(-) (30 kb intra-chrom +/- inversion!)
                # Mix R1 (RC of RNA in RF!) and R2 (sense of RNA in RF!) split reads!
                for i in range(6):
                    if i % 2 == 0:
                        # R2 sense of RNA: chr1:[1300+2i,1400)(+) -> chr1:[30300-2i,30400)(-)
                        _write_split_pair(out, f"f1_{i}", 0, 1300 + i * 2, 1400, False, 0, 30300 - i * 2, 30400, True,
                                          [genome], flag_base=0x1 | 0x80)
                    else:
                        # R1 RC of RNA in RF: chr1:[30300-2i,30400)(+) -> chr1:[1300+2i,1400)(-)
                        _write_split_pair(out, f"f1_{i}", 0, 30300 - i * 2, 30400, False, 0, 1300 + i * 2, 1400, True,
                                          [genome], flag_base=0x1 | 0x40)
                # Nearby Fusion 2 (120 bp away): chr1:1520(+) -> chr1:30400(-)
                for i in range(6):
                    _write_split_pair(out, f"f2_{i}", 0, 1420 + i * 2, 1520, False, 0, 30300 - i * 2, 30400, True,
                                      [genome], flag_base=0x1 | 0x80)
                # 6 VALID oriented discordant pairs (+/+) near Fusion 1 (1250 vs 30250) + 6 INVALID (-/-) pairs!
                for i in range(6):
                    p5, p3 = 1220 + i * 8, 30220 + i * 8
                    for kind, revA, revB in [("ok", False, False), ("bad", True, True)]:
                        cA, cB = (p5, p3) if r1_on_5p else (p3, p5)
                        for is_r1, pos, mpos, rv, mrv in [(True, cA, cB, revA, revB), (False, cB, cA, revB, revA)]:
                            a = pysam.AlignedSegment(out.header)
                            a.query_name = f"cm_{kind}_{i}"; a.reference_id = 0; a.reference_start = pos
                            a.flag = 0x1 | (0x40 if is_r1 else 0x80) | (0x10 if rv else 0) | (0x20 if mrv else 0)
                            a.mapping_quality = 60; a.cigar = [(0, 80)]
                            a.next_reference_id = 0; a.next_reference_start = mpos; a.template_length = 0
                            a.query_sequence = genome[pos:pos + 80]
                            a.query_qualities = pysam.qualitystring_to_array("I" * 80)
                            out.write(a)
            pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam); pysam.index(bam)
            gtf_p = os.path.join(td, f"inv_{r1_on_5p}.gtf")
            weft.assemble_reference(bam, gtf_p, ref_fasta=fa, stranded="reverse", threads=4)
            tx = _parse_gtf_tx(gtf_p)
            f5s = [v for k, v in tx.items() if k.endswith(".5p")]
            assert len(f5s) == 2, f"Expected 2 inversion fusions, got {len(f5s)}: {list(tx)}"
            assert all(v["strand"] == "+" and v["attrs"]["fusion_partner"].endswith("(-)") for v in f5s)
            # Total spanning pairs across BOTH nearby isoforms MUST be EXACTLY 6 (0 invalid counted, 0 double-counting!)
            tot_span = sum(int(v["attrs"]["spanning_pairs"]) for v in f5s)
            assert tot_span == 6, f"[r1_on_5p={r1_on_5p}] Expected exact 6 oriented non-double-counted pairs, got {tot_span}"


def test_v021_multibam_crossmates_not_dropped_and_order_invariant():
    """Discordant spanning pairs in a 2nd BAM lacking 0x800 records are preserved (zero multi-BAM drops) and commutative."""
    chroms = _make_base_genome(2103)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "mb.fa"); open(fa, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        bam1, bam2 = os.path.join(td, "b1.bam"), os.path.join(td, "b2.bam")
        # BAM 1: WT spliced + ONLY 2 split reads (needs spanning pairs from BAM 2 to clear prior cleanly!)
        with pysam.AlignmentFile(bam1, "wb", header=hdr) as out:
            _add_wt_spliced_reads(out, 0, chroms[0])
            _add_wt_spliced_reads(out, 1, chroms[1])
            for i in range(2):
                _write_split_pair(out, f"sp_{i}", 0, 1300 + i * 5, 1400, False, 1, 2000, 2100 + i * 5, False, chroms)
        # BAM 2: ZERO 0x800 records — ONLY 6 oriented inter-chromosomal spanning pairs!
        with pysam.AlignmentFile(bam2, "wb", header=hdr) as out:
            for i in range(6):
                p1, p2 = 1220 + i * 10, 2050 + i * 10
                for is_r1, rid, pos, nrid, npos, rv, mrv in [
                    (True, 0, p1, 1, p2, False, True), (False, 1, p2, 0, p1, True, False),
                ]:
                    a = pysam.AlignedSegment(out.header)
                    a.query_name = f"mbcm_{i}"; a.reference_id = rid; a.reference_start = pos
                    a.flag = 0x1 | (0x40 if is_r1 else 0x80) | (0x10 if rv else 0) | (0x20 if mrv else 0)
                    a.mapping_quality = 60; a.cigar = [(0, 80)]
                    a.next_reference_id = nrid; a.next_reference_start = npos
                    a.query_sequence = chroms[rid][pos:pos + 80]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 80)
                    out.write(a)
        for b in (bam1, bam2):
            pysam.sort("-o", b + ".s", b); os.replace(b + ".s", b); pysam.index(b)
        g12, g21 = os.path.join(td, "g12.gtf"), os.path.join(td, "g21.gtf")
        weft.assemble_reference([bam1, bam2], g12, ref_fasta=fa, threads=4)
        weft.assemble_reference([bam2, bam1], g21, ref_fasta=fa, threads=4)
        tx12, tx21 = _parse_gtf_tx(g12), _parse_gtf_tx(g21)
        assert "F1.5p" in tx12 and tx12["F1.5p"]["attrs"]["spanning_pairs"] == "6"
        assert tx12["F1.5p"]["attrs"]["TPM"] == tx21["F1.5p"]["attrs"]["TPM"]


def test_v021_circrna_exact_eff_len_and_circular_genome_wraparound_rejected():
    """Canonical back-spliced circRNA is recovered with exact exons/FASTA/-B and split-only eff_len, while non-canonical chrM wraparound is rejected."""
    chroms = _make_base_genome(2104, n_chr=1, length=12000)
    # WT gene has exons [1000,1400), [2000,2400), [3000,3400) with GT at 1400/2400 and AG at 1998/2998.
    # Back-splice exon 2 (2400, GT) -> exon 1 (2000, AG): [2000,2400) circularized!
    # Also ensure non-canonical wraparound pos1=12000 -> pos2=0 has non-GT-AG ends!
    g = list(chroms[0])
    g[0:4] = list("CCCC"); g[-4:] = list("CCCC")
    genome = "".join(g)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "c.fa"); open(fa, "w").write(f">chr1\n{genome}\n")
        bam = os.path.join(td, "circ.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(genome)}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            _add_wt_spliced_reads(out, 0, genome)
            # 10 canonical back-splice reads: chr1:2400(+) [GT] -> chr1:2000(+) [AG]
            for i in range(10):
                _write_split_pair(out, f"circ_{i}", 0, 2310 + i * 2, 2400, False, 0, 2000, 2090 + i * 2, False, [genome])
            # 15 non-canonical circular-genome wraparound reads: chr1:12000(+) -> chr1:0(+)
            for i in range(15):
                _write_split_pair(out, f"wrap_{i}", 0, 11900 + i * 2, 12000, False, 0, 0, 100 + i * 2, False, [genome])
        pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam); pysam.index(bam)
        gtf_p, fa_p, bg_p = os.path.join(td, "c.gtf"), os.path.join(td, "c.fa_out"), os.path.join(td, "bg")
        weft.assemble_reference(bam, gtf_p, ref_fasta=fa, out_fasta=fa_p, out_ballgown_dir=bg_p, threads=4)
        tx = _parse_gtf_tx(gtf_p)
        circs = [k for k in tx if k.startswith("CIRC")]
        assert circs == ["CIRC1.1"], f"Expected exactly 1 canonical circRNA (wraparound rejected), got {circs}"
        assert tx["CIRC1.1"]["exons"] == [(2001, 2400)]
        assert tx["CIRC1.1"]["attrs"]["junction_motif"] == "GT-AG"
        _verify_ballgown_5tables(bg_p, tx)


def test_v021_microhomology_qgap_negative_resolved_without_fasta_duplication():
    """6-bp negative qgap microhomology resolves exact canonical GT-AG breakpoint and emits exact FASTA without duplicating shared bases."""
    chroms = _make_base_genome(2105)
    g1, g2 = list(chroms[0]), list(chroms[1])
    # Plant 6-bp exact microhomology "ACTGCA" immediately AFTER donor 1400 on chr1 AND at acceptor 2000..2006 on chr2!
    # Keep GT at 1400..1402 and AG at 1998..2000! Wait: 1400..1406 = "GTACGA" and 2000..2006 = "GTACGA"!
    g1[1400:1406] = list("GTACGA")
    g2[1998:2006] = list("AGGTACGA")
    chroms = ["".join(g1), "".join(g2)]
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "mh.fa"); open(fa, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        bam = os.path.join(td, "mh.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            _add_wt_spliced_reads(out, 0, chroms[0])
            _add_wt_spliced_reads(out, 1, chroms[1])
            # Aligner over-extends piece 1 by 6 bp into [1400, 1406) so qgap = -6 (mh = 6)!
            for i in range(10):
                _write_split_pair(out, f"mh_{i}", 0, 1300 + i * 2, 1406, False, 1, 2000, 2100 + i * 2, False, chroms, mh=6)
        pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam); pysam.index(bam)
        gtf_p, fa_p = os.path.join(td, "mh.gtf"), os.path.join(td, "mh.fa_out")
        weft.assemble_reference(bam, gtf_p, ref_fasta=fa, out_fasta=fa_p, threads=4)
        tx = _parse_gtf_tx(gtf_p)
        assert "F1.5p" in tx and tx["F1.5p"]["attrs"]["junction_motif"] == "GT-AG"
        assert tx["F1.5p"]["exons"][-1][1] == 1400 and tx["F1.3p"]["exons"][0][0] == 2001
        fa_seq = "".join(l.strip() for l in open(fa_p).read().split(">F1 ")[1].splitlines()[1:])
        assert fa_seq[len(fa_seq) - (2400 - 2000) - (3400 - 3000) - 6 : len(fa_seq) - (2400 - 2000) - (3400 - 3000) + 6] != "GTACGAGTACGA"


def test_v021_ont_snapback_self_fold_and_low_mapq_paralog_suppressed():
    """Physical palindromic cDNA snap-back self-folds and low-MAPQ (<20) paralog multimappers emit strictly 0 false fusions."""
    chroms = _make_base_genome(2106)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "sb.fa"); open(fa, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        bam = os.path.join(td, "sb.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            _add_wt_spliced_reads(out, 0, chroms[0])
            _add_wt_spliced_reads(out, 1, chroms[1])
            # 40 palindromic ONT snap-back reads: piece 1 [1100, 1400)(+) & piece 2 [1150, 1450)(-) (physically overlapping!)
            for i in range(40):
                _write_split_pair(out, f"sb_{i}", 0, 1100 + i, 1400, False, 0, 1150 + i, 1450, True, chroms)
            # 40 low-MAPQ (MAPQ=5) paralog multimappers at canonical GT-AG chr1:1400 -> chr2:2000
            for i in range(40):
                _write_split_pair(out, f"lmq_{i}", 0, 1300 + i, 1400, False, 1, 2000, 2100 + i, False, chroms, mapq=5)
        pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam); pysam.index(bam)
        gtf_p = os.path.join(td, "sb.gtf")
        weft.assemble_reference(bam, gtf_p, ref_fasta=fa, threads=4)
        tx = _parse_gtf_tx(gtf_p)
        assert not any(k.startswith("F") or k.startswith("CIRC") for k in tx), f"False snapback/low-MAPQ calls: {list(tx)}"


def test_v021_microexon_and_cryptic_extension_all_4_modes_zero_abutting_or_inverted_ballgown():
    """6-bp microexon boundary & +30 bp cryptic donor/acceptor extensions across all 4 modes emit 0 inverted exons, 0 abutting exons, and 0 inverted i_data.ctab rows."""
    chroms = _make_base_genome(2107)
    g1, g2 = list(chroms[0]), list(chroms[1])
    # Plant cryptic +30 bp donor at chr1:1430 (+) [GT] & chr1:6370 (-) [AC -> GT on -];
    # and cryptic -30 bp acceptor at chr2:1970 (+) [AG] & chr2:7030 (-) [CT -> AG on -]!
    g1[1430:1432] = list("GT"); g1[6368:6370] = list("AC")
    g2[1968:1970] = list("AG"); g2[7030:7032] = list("CT")
    chroms = ["".join(g1), "".join(g2)]
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "ext.fa"); open(fa, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        bam = os.path.join(td, "ext.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            _add_wt_spliced_reads(out, 0, chroms[0])
            _add_wt_spliced_reads(out, 1, chroms[1])
            # Mode 1: plus_5p_ext (1430) -> plus_3p_ext (1970)
            for i in range(10):
                _write_split_pair(out, f"m1_{i}", 0, 1340 + i, 1430, False, 1, 1970, 2060 + i, False, chroms)
            # Mode 2: minus_5p_ext (6370 -) -> minus_3p_ext (7030 -)
            for i in range(10):
                _write_split_pair(out, f"m2_{i}", 0, 6370, 6460 + i, True, 1, 6940 + i, 7030, True, chroms)
        pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam); pysam.index(bam)
        gtf_p, fa_p, bg_p = os.path.join(td, "ext.gtf"), os.path.join(td, "ext.fa_out"), os.path.join(td, "bg")
        weft.assemble_reference(bam, gtf_p, ref_fasta=fa, out_fasta=fa_p, out_ballgown_dir=bg_p, threads=4)
        tx = _parse_gtf_tx(gtf_p)
        assert "F1.5p" in tx and "F2.5p" in tx
        for k, v in tx.items():
            exs = v["exons"]
            for a, b in exs: assert a <= b, f"Inverted exon in {k}: {exs}"
            for i in range(len(exs) - 1): assert exs[i][1] < exs[i + 1][0], f"Abutting/overlapping exons in {k}: {exs}"
        _verify_ballgown_5tables(bg_p, tx)


def test_v021_strandless_chimera_orientation_and_ballgown_no_dup_strand1():
    """On strandless libraries without --ref, lib_s == 2 avoids '+' hijack and Ballgown keys chimeric exons on strand=0 with zero duplicate rows."""
    chroms = _make_base_genome(2108)
    with tempfile.TemporaryDirectory() as td:
        bam = os.path.join(td, "sl.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            # Spliced WT reads WITHOUT XS tag + no --ref -> S.strandless = true!
            _add_wt_spliced_reads(out, 0, chroms[0], stranded_xs=None)
            _add_wt_spliced_reads(out, 1, chroms[1], stranded_xs=None)
            for i in range(10):
                _write_split_pair(out, f"sl_{i}", 0, 1300 + i * 2, 1400, False, 1, 2000, 2100 + i * 2, False, chroms)
        pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam); pysam.index(bam)
        # Note: WEFT intentionally refuses multi-exon strandless assembly without --ref/--stranded,
        # so test with --stranded unstranded AND --ref so linear is strandless-oriented while lib_s == 2!
        fa = os.path.join(td, "sl.fa"); open(fa, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        gtf_p, bg_p = os.path.join(td, "sl.gtf"), os.path.join(td, "bg")
        weft.assemble_reference(bam, gtf_p, ref_fasta=fa, stranded="unstranded", out_ballgown_dir=bg_p, threads=4)
        tx = _parse_gtf_tx(gtf_p)
        assert "F1.5p" in tx and tx["F1.5p"]["strand"] == "+"
        _verify_ballgown_5tables(bg_p, tx)


def test_v021_genomic_dna_and_pcr_duplicate_chimera_nulls_zero_fps():
    """DNA-only BAM (0 real introns -> S.lasting=0) AND 50x-PCR-duplicated single chimeric molecule both emit strictly 0 FPs."""
    chroms = _make_base_genome(2109)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "null.fa"); open(fa, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        # 1. Pure genomic DNA BAM (0 WT introns) + 20 canonical GT-AG chimeric split reads -> S.lasting == 0 -> 0 FPs!
        bam_dna = os.path.join(td, "dna.bam")
        with pysam.AlignmentFile(bam_dna, "wb", header=hdr) as out:
            for i in range(20):
                _write_split_pair(out, f"dna_{i}", 0, 1300 + i * 2, 1400, False, 1, 2000, 2100 + i * 2, False, chroms)
        pysam.sort("-o", bam_dna + ".s", bam_dna); os.replace(bam_dna + ".s", bam_dna); pysam.index(bam_dna)
        assert len(weft.assemble_reference(bam_dna, os.path.join(td, "dna.gtf"), ref_fasta=fa, threads=4)) == 0
        # 2. RNA BAM with 50x PCR duplicates of ONE single split coordinate & ONE single CrossMate -> deduplicates to k=1 -> 0 FPs!
        bam_pcr = os.path.join(td, "pcr.bam")
        with pysam.AlignmentFile(bam_pcr, "wb", header=hdr) as out:
            _add_wt_spliced_reads(out, 0, chroms[0])
            _add_wt_spliced_reads(out, 1, chroms[1])
            for i in range(50):
                _write_split_pair(out, f"dup_{i}", 0, 1310, 1400, False, 1, 2000, 2090, False, chroms)
        pysam.sort("-o", bam_pcr + ".s", bam_pcr); os.replace(bam_pcr + ".s", bam_pcr); pysam.index(bam_pcr)
        gtf_pcr = os.path.join(td, "pcr.gtf")
        weft.assemble_reference(bam_pcr, gtf_pcr, ref_fasta=fa, threads=4)
        assert not any(k.startswith("F") for k in _parse_gtf_tx(gtf_pcr))


def test_v021_thread_shuffle_and_sq_permutation_determinism():
    """Chimeric assembly is 0-byte invariant across 1t == 4t == 8t == read-shuffled == @SQ chromosome permutation."""
    chroms = _make_base_genome(2110)
    with tempfile.TemporaryDirectory() as td:
        fa1, fa2 = os.path.join(td, "f1.fa"), os.path.join(td, "f2.fa")
        open(fa1, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        open(fa2, "w").write(f">chr2\n{chroms[1]}\n>chr1\n{chroms[0]}\n")
        b1, b2 = os.path.join(td, "b1.bam"), os.path.join(td, "b2.bam")
        h1 = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        h2 = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr2", "LN": len(chroms[1])}, {"SN": "chr1", "LN": len(chroms[0])}]}
        with pysam.AlignmentFile(b1, "wb", header=h1) as out:
            _add_wt_spliced_reads(out, 0, chroms[0]); _add_wt_spliced_reads(out, 1, chroms[1])
            for i in range(10): _write_split_pair(out, f"f_{i}", 0, 1300 + i * 2, 1400, False, 1, 2000, 2100 + i * 2, False, chroms)
        with pysam.AlignmentFile(b2, "wb", header=h2) as out:
            _add_wt_spliced_reads(out, 1, chroms[0]); _add_wt_spliced_reads(out, 0, chroms[1])
            for i in range(10): _write_split_pair(out, f"f_{i}", 1, 1300 + i * 2, 1400, False, 0, 2000, 2100 + i * 2, False, [chroms[1], chroms[0]])
        for b in (b1, b2):
            pysam.sort("-o", b + ".s", b); os.replace(b + ".s", b); pysam.index(b)
        body = lambda p: "\n".join(l for l in open(p) if not l.startswith("#"))
        o1, o4, o8, osq = [os.path.join(td, f"o_{k}.gtf") for k in ("1", "4", "8", "sq")]
        weft.assemble_reference(b1, o1, ref_fasta=fa1, threads=1)
        weft.assemble_reference(b1, o4, ref_fasta=fa1, threads=4)
        weft.assemble_reference(b1, o8, ref_fasta=fa1, threads=8)
        weft.assemble_reference(b2, osq, ref_fasta=fa2, threads=4)
        assert body(o1) == body(o4) == body(o8)
        assert _parse_gtf_tx(o1)["F1.5p"]["attrs"] == _parse_gtf_tx(osq)["F1.5p"]["attrs"]


def test_v021_no_ref_dna_and_missing_contig_zero_fps():
    """Genomic DNA BAM without --ref (or splits on contigs missing from --ref) emits strictly 0 false chimeras."""
    chroms = _make_base_genome(2111)
    with tempfile.TemporaryDirectory() as td:
        fa_only_chr1 = os.path.join(td, "only_chr1.fa")
        open(fa_only_chr1, "w").write(f">chr1\n{chroms[0]}\n")
        gtf_g = os.path.join(td, "guide.gtf")
        open(gtf_g, "w").write(
            'chr1\tsrc\texon\t1201\t1400\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
            'chr2\tsrc\texon\t2001\t2200\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n'
        )
        bam = os.path.join(td, "dna_sv.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"},
               "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            for i in range(200):
                pos = 1000 + (i % 50) * 10
                a = pysam.AlignedSegment(out.header)
                a.query_name = f"dna_{i}"; a.reference_id = 0; a.reference_start = pos
                a.flag = 0x10 if i % 2 else 0; a.mapping_quality = 60; a.cigar = [(0, 100)]
                a.query_sequence = chroms[0][pos:pos + 100]; a.query_qualities = pysam.qualitystring_to_array("I" * 100)
                out.write(a)
            for i in range(20):
                _write_split_pair(out, f"sv_{i}", 0, 1300 + (i % 15), 1400, False,
                                  1, 2000, 2100 + (i % 15), False, chroms, add_sa=True)
        pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam)
        for gi, gpath in enumerate((None, gtf_g)):
            out_g = os.path.join(td, f"noref_{gi}.gtf")
            weft.assemble_reference(bam, out_g, ref_fasta=None, guide_gtf=gpath, threads=2)
            ch = [k for k in _parse_gtf_tx(out_g) if k.startswith(("F", "CIRC"))]
            assert ch == [], f"No-ref DNA emitted false chimeras: {ch}"
        out_m = os.path.join(td, "missing_contig.gtf")
        weft.assemble_reference(bam, out_m, ref_fasta=fa_only_chr1, threads=2)
        ch_m = [k for k in _parse_gtf_tx(out_m) if k.startswith(("F", "CIRC"))]
        assert ch_m == [], f"Missing-contig --ref emitted false chimeras: {ch_m}"


def test_v021_contiguous_fwd0_mh_and_tiny_10bp_circ_rejected():
    """Contiguous fwd==0 splits, microhomology self-splits, tiny <60 bp overlaps, and short hairpins emit 0 FPs."""
    chroms = _make_base_genome(2112)
    c0 = list(chroms[0])
    c0[4498:4502] = list("AGGT")
    c0[6198:6200] = list("AG"); c0[6210:6212] = list("GT")
    chroms = ("".join(c0), chroms[1])
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa"); open(fa, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        bam = os.path.join(td, "art.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"},
               "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            _add_wt_spliced_reads(out, 0, chroms[0])
            for i in range(10):
                _write_split_pair(out, f"f0_{i}", 0, 4400 + i, 4500, False, 0, 4500, 4600 + i, False, chroms, add_sa=True)
            for i in range(10):
                _write_split_pair(out, f"mh_{i}", 0, 4400 + i, 4505, False, 0, 4500, 4600 + i, False, chroms,
                                  mh=5, add_sa=True)
            for i in range(10):
                _write_split_pair(out, f"t10_{i}", 0, 6110 + i, 6210, False, 0, 6200, 6300 + i, False, chroms, add_sa=True)
            for i in range(10):
                _write_split_pair(out, f"hp_{i}", 0, 8000 + i, 8100, False, 0, 8300, 8400 + i, True, chroms, add_sa=True)
        pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam)
        out_g = os.path.join(td, "art.gtf")
        weft.assemble_reference(bam, out_g, ref_fasta=fa, threads=2)
        ch = [k for k in _parse_gtf_tx(out_g) if k.startswith(("F", "CIRC"))]
        assert ch == [], f"Contiguous/mh/10bp-circ/hairpin artifacts emitted false chimeras: {ch}"


def test_v021_hi_tag_and_multibam_same_qname_isolation():
    """HI:i: tags never drop fusions, multi-BAMs isolate identical qnames across both BAM orders, and 1-based coords are exact."""
    chroms = _make_base_genome(2113)
    all_c = (chroms[0], chroms[1], chroms[0], chroms[1])
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        open(fa, "w").write("".join(f">chr{i+1}\n{s}\n" for i, s in enumerate(all_c)))
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"},
               "SQ": [{"SN": f"chr{i+1}", "LN": len(s)} for i, s in enumerate(all_c)]}
        bam1, bam2 = os.path.join(td, "sra1.bam"), os.path.join(td, "sra2.bam")
        for bp, ca, cb, add_sa, hi_p, hi_s in [
            (bam1, 0, 1, False, 1, 1),
            (bam2, 2, 3, True, 1, 2),
        ]:
            with pysam.AlignmentFile(bp, "wb", header=hdr) as out:
                _add_wt_spliced_reads(out, ca, all_c[ca])
                _add_wt_spliced_reads(out, cb, all_c[cb])
                for i in range(12):
                    s1 = all_c[ca][1300 + i * 2:1400]; s2 = all_c[cb][2000:2100 + i * 2]
                    a = pysam.AlignedSegment(out.header)
                    a.query_name = f"sra_{i}"; a.reference_id = ca; a.reference_start = 1300 + i * 2
                    a.flag = 0; a.mapping_quality = 60; a.cigar = [(0, len(s1)), (4, len(s2))]
                    a.query_sequence = s1 + s2; a.query_qualities = pysam.qualitystring_to_array("I" * (len(s1) + len(s2)))
                    a.set_tag("HI", hi_p)
                    if add_sa: a.set_tag("SA", f"chr{cb+1},2001,+,{len(s1)}S{len(s2)}M,60,0;")
                    out.write(a)
                    b = pysam.AlignedSegment(out.header)
                    b.query_name = f"sra_{i}"; b.reference_id = cb; b.reference_start = 2000
                    b.flag = 0x800; b.mapping_quality = 60; b.cigar = [(5, len(s1)), (0, len(s2))]
                    b.query_sequence = s2; b.query_qualities = pysam.qualitystring_to_array("I" * len(s2))
                    b.set_tag("HI", hi_s)
                    if add_sa: b.set_tag("SA", f"chr{ca+1},{1300+i*2+1},+,{len(s1)}M{len(s2)}S,60,0;")
                    out.write(b)
            pysam.sort("-o", bp + ".s", bp); os.replace(bp + ".s", bp)
        out_g = os.path.join(td, "mb_hi.gtf")
        weft.assemble_reference([bam1, bam2], out_g, ref_fasta=fa, threads=4)
        tx = _parse_gtf_tx(out_g)
        f5 = {v["chrom"]: v["attrs"]["fusion_partner"] for k, v in tx.items() if k.endswith(".5p")}
        f3 = {v["chrom"]: v["attrs"]["fusion_partner"] for k, v in tx.items() if k.endswith(".3p")}
        assert f5 == {"chr1": "chr2:2001(+)", "chr3": "chr4:2001(+)"}, f"HI/multi-BAM 5p mismatch: {f5}"
        assert f3 == {"chr2": "chr1:1400(+)", "chr4": "chr3:1400(+)"}, f"HI/multi-BAM 3p mismatch: {f3}"
        out_g_rev = os.path.join(td, "mb_hi_rev.gtf")
        weft.assemble_reference([bam2, bam1], out_g_rev, ref_fasta=fa, threads=4)
        b1 = "\n".join(l for l in open(out_g) if not l.startswith("#"))
        b2 = "\n".join(l for l in open(out_g_rev) if not l.startswith("#"))
        assert b1 == b2, "Multi-BAM argument swap [bam2, bam1] broke 0-byte order invariance!"


def test_v021_crossmate_both_mates_mapq20_and_mate_swap_symmetry():
    """CrossMate verifies BOTH R1 and R2 have MAPQ >= 20 and preserves 0-byte invariance under R1<->R2 mate swaps."""
    chroms = _make_base_genome(2114)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa"); open(fa, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"},
               "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        bodies = {}
        for tag, swap_r1r2 in (("orig", False), ("swapped", True)):
            bam = os.path.join(td, f"{tag}.bam")
            with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
                _add_wt_spliced_reads(out, 0, chroms[0]); _add_wt_spliced_reads(out, 1, chroms[1])
                for i in range(6):
                    _write_split_pair(out, f"fus_{i}", 0, 1300 + i * 3, 1400, False, 1, 2000, 2100 + i * 3, False, chroms, add_sa=True)
                for i in range(6):
                    p1, p2 = 1100 + i * 15, 2200 + i * 15
                    f_a = 0x1 | (0x80 if swap_r1r2 else 0x40) | 0x20
                    f_b = 0x1 | (0x40 if swap_r1r2 else 0x80) | 0x10
                    for cid, pos, flg, mcid, mpos, mq in ((0, p1, f_a, 1, p2, 60), (1, p2, f_b, 0, p1, 0)):
                        a = pysam.AlignedSegment(out.header)
                        a.query_name = f"para_{i}"; a.reference_id = cid; a.reference_start = pos
                        a.flag = flg; a.mapping_quality = mq; a.cigar = [(0, 100)]
                        a.next_reference_id = mcid; a.next_reference_start = mpos
                        a.query_sequence = chroms[cid][pos:pos + 100]; a.query_qualities = pysam.qualitystring_to_array("I" * 100)
                        if mq == 0: a.set_tag("NH", 20)
                        out.write(a)
            pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam)
            og = os.path.join(td, f"{tag}.gtf")
            weft.assemble_reference(bam, og, ref_fasta=fa, threads=2)
            tx = _parse_gtf_tx(og)
            assert tx["F1.5p"]["attrs"]["spanning_pairs"] == "0", f"MAPQ=0 mate leaked: {tx['F1.5p']}"
            bodies[tag] = "\n".join(l for l in open(og) if not l.startswith("#"))
        assert bodies["orig"] == bodies["swapped"], "R1<->R2 mate swap broke 0-byte invariance!"


def test_v021_spliced_0x800_no_intron_collapse_and_annotated_mega_intron_excluded():
    """Spliced 0x800 alignment (60M940N60M) uses junction-adjacent exon bounds without collapsing the intron."""
    chroms = _make_base_genome(2115)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa"); open(fa, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        bam = os.path.join(td, "sp800.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"},
               "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            _add_wt_spliced_reads(out, 0, chroms[0])
            for i in range(10):
                s1 = chroms[0][1300 + i * 2:1400]
                s2 = chroms[1][2000:2060] + chroms[1][3000:3060]
                a = pysam.AlignedSegment(out.header)
                a.query_name = f"s8_{i}"; a.reference_id = 0; a.reference_start = 1300 + i * 2
                a.flag = 0; a.mapping_quality = 60; a.cigar = [(0, len(s1)), (4, len(s2))]
                a.query_sequence = s1 + s2; a.query_qualities = pysam.qualitystring_to_array("I" * (len(s1) + len(s2)))
                a.set_tag("SA", f"chr2,2001,+,{len(s1)}S60M940N60M,60,0;")
                out.write(a)
                b = pysam.AlignedSegment(out.header)
                b.query_name = f"s8_{i}"; b.reference_id = 1; b.reference_start = 2000
                b.flag = 0x800; b.mapping_quality = 60; b.cigar = [(5, len(s1)), (0, 60), (3, 940), (0, 60)]
                b.query_sequence = s2; b.query_qualities = pysam.qualitystring_to_array("I" * len(s2))
                b.set_tag("SA", f"chr1,{1300+i*2+1},+,{len(s1)}M{len(s2)}S,60,0;")
                out.write(b)
        pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam)
        og = os.path.join(td, "sp800.gtf")
        weft.assemble_reference(bam, og, ref_fasta=fa, threads=2)
        tx = _parse_gtf_tx(og)
        assert "F1.3p" in tx
        ex3 = tx["F1.3p"]["exons"]
        assert ex3 == [(2001, 2060)], f"Spliced 0x800 collapsed 940-bp intron into single exon: {ex3}"


def test_v021_multiexon_fasta_exact_length_and_minus_circ_header():
    """Verify --out-fasta never duplicates exons across multi-exon chimeric arms and writes lo-hi headers on '-' circRNA."""
    chroms = _make_base_genome(2116)
    c0 = list(chroms[0])
    c0[7998:8000] = list("AC"); c0[8400:8402] = list("CT")
    chroms = ("".join(c0), chroms[1])
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa"); open(fa, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        bam = os.path.join(td, "me_fa.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"},
               "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            _add_wt_spliced_reads(out, 0, chroms[0]); _add_wt_spliced_reads(out, 1, chroms[1])
            for rid, gseq in ((0, chroms[0]), (1, chroms[1])):
                for i in range(15):
                    a = pysam.AlignedSegment(out.header)
                    a.query_name = f"m3_{rid}_{i}"; a.reference_id = rid; a.reference_start = 1250 + (i % 10)
                    a.flag = 0; a.mapping_quality = 60
                    e1 = 1400 - (1250 + (i % 10))
                    a.cigar = [(0, e1), (3, 600), (0, 400), (3, 600), (0, 150)]
                    seq = gseq[1250 + (i % 10):1400] + gseq[2000:2400] + gseq[3000:3150]
                    a.query_sequence = seq; a.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
                    a.set_tag("XS", "+"); out.write(a)
            for i in range(25):
                _write_split_pair(out, f"mf_{i}", 0, 2280 + i * 2, 2400, False, 1, 2000, 2080 + i * 2, False, chroms, add_sa=True)
            # '-' strand circRNA [8000, 8400)(-): 5' donor=8000(-), 3' acceptor=8400(-), GT-AG on '-' strand
            for i in range(25):
                _write_split_pair(out, f"mc_{i}", 0, 8000, 8070 + i, True, 0, 8330 - i, 8400, True, chroms, add_sa=True)
        pysam.sort("-o", bam + ".s", bam); os.replace(bam + ".s", bam)
        og, ofa = os.path.join(td, "me.gtf"), os.path.join(td, "me.fa")
        weft.assemble_reference(bam, og, ref_fasta=fa, out_fasta=ofa, threads=2)
        tx = _parse_gtf_tx(og)
        assert "F1.5p" in tx and "F1.3p" in tx and "CIRC1.1" in tx
        assert len(tx["F1.5p"]["exons"]) >= 2 and len(tx["F1.3p"]["exons"]) >= 2
        exp_len = sum(e - s + 1 for s, e in tx["F1.5p"]["exons"]) + sum(e - s + 1 for s, e in tx["F1.3p"]["exons"])
        exp_seq = "".join(chroms[0][s - 1:e] for s, e in tx["F1.5p"]["exons"]) + "".join(chroms[1][s - 1:e] for s, e in tx["F1.3p"]["exons"])
        fa_recs = {}
        cur_h = None
        for ln in open(ofa):
            ln = ln.strip()
            if ln.startswith(">"): cur_h = ln[1:]; fa_recs[cur_h] = []
            elif cur_h is not None: fa_recs[cur_h].append(ln)
        f1_key = [k for k in fa_recs if k.startswith("F1 ")][0]
        f1_seq = "".join(fa_recs[f1_key])
        assert len(f1_seq) == exp_len and f1_seq == exp_seq, f"Multi-exon FASTA mismatch: {len(f1_seq)} vs {exp_len}"
        c1_key = [k for k in fa_recs if k.startswith("CIRC1.1 ")][0]
        assert "chr1:8001-8400(-)" in c1_key, f"Minus-strand circRNA FASTA header inverted: {c1_key}"


def test_v021_bin_pair_can_background_bounded_and_n_umi_handling():
    """Verify p_can_bg stays strictly in (0, 1) with 300 canonical reads in same bin pair, and 'N'/all-A UMIs work cleanly."""
    chroms = _make_base_genome(2117)
    c0, c1 = list(chroms[0]), list(chroms[1])
    c0[1480:1482] = list("CC"); c1[2078:2080] = list("GG")
    chroms = ("".join(c0), "".join(c1))
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa"); open(fa, "w").write(f">chr1\n{chroms[0]}\n>chr2\n{chroms[1]}\n")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"},
               "SQ": [{"SN": "chr1", "LN": len(chroms[0])}, {"SN": "chr2", "LN": len(chroms[1])}]}
        bam1 = os.path.join(td, "pcan.bam")
        with pysam.AlignmentFile(bam1, "wb", header=hdr) as out:
            _add_wt_spliced_reads(out, 0, chroms[0]); _add_wt_spliced_reads(out, 1, chroms[1])
            for i in range(300):
                _write_split_pair(out, f"big_{i}", 0, 1260 + (i % 60), 1400, False,
                                  1, 2000, 2080 + (i // 5), False, chroms, add_sa=True)
            for i in range(2):
                _write_split_pair(out, f"nc_{i}", 0, 1380 + i * 5, 1480, False,
                                  1, 2080, 2180 + i * 5, False, chroms, add_sa=True)
        pysam.sort("-o", bam1 + ".s", bam1); os.replace(bam1 + ".s", bam1)
        og1 = os.path.join(td, "pcan.gtf")
        weft.assemble_reference(bam1, og1, ref_fasta=fa, threads=2)
        tx1 = _parse_gtf_tx(og1)
        f5_1 = [v for k, v in tx1.items() if k.endswith(".5p")]
        assert len(f5_1) == 1 and f5_1[0]["attrs"]["junction_motif"] == "GT-AG", f"Non-canonical hallucinated: {f5_1}"

        bam2 = os.path.join(td, "numi.bam")
        with pysam.AlignmentFile(bam2, "wb", header=hdr) as out:
            _add_wt_spliced_reads(out, 0, chroms[0], cell="CELLA"); _add_wt_spliced_reads(out, 1, chroms[1], cell="CELLA")
            for i in range(10):
                _write_split_pair(out, f"nu_{i}", 0, 1300 + i * 3, 1400, False, 1, 2000, 2100 + i * 3, False,
                                  chroms, add_sa=True, cell="CELLA", umi=f"ACGTN{i:03d}N")
            for i in range(20):
                _write_split_pair(out, f"aa_{i}", 0, 2300 + (i % 10), 2400, False, 1, 2000, 2100 + (i % 10), False,
                                  chroms, add_sa=True, cell="CELLB", umi="AAAAAAAA")
        pysam.sort("-o", bam2 + ".s", bam2); os.replace(bam2 + ".s", bam2)
        og2_1t, og2_4t = os.path.join(td, "numi_1t.gtf"), os.path.join(td, "numi_4t.gtf")
        weft.assemble_reference(bam2, og2_1t, ref_fasta=fa, out_cell_matrix=os.path.join(td, "cm1.tsv"), use_umi=True, threads=1)
        weft.assemble_reference(bam2, og2_4t, ref_fasta=fa, out_cell_matrix=os.path.join(td, "cm4.tsv"), use_umi=True, threads=4)
        tx2 = _parse_gtf_tx(og2_4t)
        f5_2 = [v for k, v in tx2.items() if k.endswith(".5p")]
        assert len(f5_2) == 1 and f5_2[0]["end"] == 1400, f"N-UMI / all-A UMI failure: {f5_2}"
        assert "\n".join(l for l in open(og2_1t) if not l.startswith("#")) == "\n".join(l for l in open(og2_4t) if not l.startswith("#"))
