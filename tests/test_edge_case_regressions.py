"""Permanent regression tests for bimodal long-read rescue, cross-cell phasing, and UMI branch calibration:
- bimodal long-read residual pass: bimodal long-read de novo error-rate mixtures (residual unclustered pass)
- cross-cell HC3 Wald test: cross-cell bridge phasing under differential expression & ordered cell IDs (global Kazi-Aoual + HC3 Wald)
- NB-Fisher effective sample size: depth-monotone NB Fisher MDL branch test & full-span bulk jackpot preservation
- per-island UMI error collapse: C++ ref-guided UMI error-channel MDL test & birthday-collision multiplicity correction
"""
from __future__ import annotations

import os
import random
import tempfile

import numpy as np
import pysam
import pytest

import weft
from weft import MEU, SegmentDAG, deduplicate_bulk_jackpots, solve_locus

DONOR = "CAGGTAAGT"
ACCEPTOR = "TTTTTCTTTTCCTTTTGCAGG"


def _rc(s: str) -> str:
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _mutate(seq: str, eps: float, rng: np.random.Generator) -> str:
    out, bases = [], "ACGT"
    for ch in seq:
        u = rng.random()
        if u < eps * 0.30:
            continue
        if u < eps * 0.60:
            out.append(bases[int(rng.integers(0, 4))])
            out.append(ch)
        elif u < eps:
            out.append([b for b in bases if b != ch][int(rng.integers(0, 3))])
        else:
            out.append(ch)
    return "".join(out)


def _read_fa(path: str) -> list[str]:
    seqs, cur = [], []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                    cur = []
            else:
                cur.append(line.strip())
    if cur:
        seqs.append("".join(cur))
    return seqs


def _recalled(truths: list[str], asm: list[str]) -> int:
    akm = [
        {a[i:i + 15] for i in range(0, len(a) - 14, 5)}
        | {_rc(a)[i:i + 15] for i in range(0, len(a) - 14, 5)}
        for a in asm
    ]
    hits = 0
    for t in truths:
        tkm = {t[i:i + 15] for i in range(0, len(t) - 14, 5)}
        if any(len(tkm & ak) >= 0.3 * len(tkm) for ak in akm):
            hits += 1
    return hits


def test_lr_bimodal_error_mixture_recovers_noisy_subpopulation_and_stays_invariant():
    """bimodal long-read residual pass: 30% Q12-Q13 noisy subpopulation mixed with 70% clean reads is recovered cleanly."""
    with tempfile.TemporaryDirectory() as td:
        rng = np.random.default_rng(609)
        clean_seqs = ["".join(rng.choice(list("ACGT"), size=1200)) for _ in range(70)]
        noisy_seqs = ["".join(rng.choice(list("ACGT"), size=1200)) for _ in range(30)]
        clean_reads = [(f"c{i}_{r}", _mutate(s, 0.002, rng)) for i, s in enumerate(clean_seqs) for r in range(15)]

        for eps_n in (0.05, 0.07):
            noisy_reads = [(f"n{i}_{r}", _mutate(s, eps_n, rng)) for i, s in enumerate(noisy_seqs) for r in range(15)]
            all_reads = clean_reads + noisy_reads
            fm = os.path.join(td, f"mix_{eps_n}.fa")
            om = os.path.join(td, f"out_{eps_n}.fa")
            with open(fm, "w") as f:
                for nm, sq in all_reads:
                    f.write(f">{nm}\n{sq}\n")
            weft.assemble_denovo(fm, om, threads=2)
            asm = _read_fa(om)
            assert _recalled(clean_seqs, asm) >= 68
            assert _recalled(noisy_seqs, asm) >= 24

            if eps_n == 0.07:
                shuf = list(all_reads)
                random.Random(99).shuffle(shuf)
                fms, oms = os.path.join(td, "mix_shuf.fa"), os.path.join(td, "out_shuf.fa")
                with open(fms, "w") as f:
                    for nm, sq in shuf:
                        f.write(f">{nm}\n{sq}\n")
                weft.assemble_denovo(fms, oms, threads=4)
                assert open(om, "rb").read() == open(oms, "rb").read()


def test_cross_cell_phasing_under_differential_expression_and_ordered_cell_ids():
    """cross-cell HC3 Wald test: C++ BAM --umi and Python cross_cell.py phase cleanly under 5x-10x DE and ordered cells."""
    def slice_read(exons, first, last):
        at, blocks, gone, end = None, [], 0, 0
        for a, b in exons:
            lo, hi = max(first - gone, 0), min(last - gone, b - a)
            gone += b - a
            if lo >= hi:
                continue
            if at is None:
                at = a + lo
            else:
                blocks.append(a + lo - end)
            blocks.append(hi - lo)
            end = a + hi
        return at, blocks

    # Part A: C++ BAM --umi with 5x differential depth (25 vs 5 UMIs/side, equal bulk)
    n_genes = 6
    with tempfile.TemporaryDirectory() as td:
        rng = np.random.default_rng(1015)
        g = rng.choice(list("ACGT"), size=160_000)
        reads_diff = []
        umi_ctr = [0]

        def next_umi():
            umi_ctr[0] += 1
            x = umi_ctr[0]
            return "".join("ACGT"[(x >> (2 * k)) & 3] for k in range(10))

        for gk in range(n_genes):
            base = 5000 + gk * 20000
            e0a, e0b = (base, base + 250), (base + 650, base + 900)
            ebr = (base + 1400, base + 2200)
            e2a, e2b = (base + 2700, base + 2950), (base + 3350, base + 3600)
            for b1, a2 in [(e0a[1], ebr[0]), (e0b[1], ebr[0]), (ebr[1], e2a[0]), (ebr[1], e2b[0])]:
                g[b1 - 3:b1 - 3 + len(DONOR)] = list(DONOR)
                g[a2 - len(ACCEPTOR) + 1:a2 + 1] = list(ACCEPTOR)
            iso_a, iso_b = [e0a, ebr, e2a], [e0b, ebr, e2b]

            def add_cell(cb, lam, p_a):
                for _ in range(max(1, int(rng.poisson(lam)))):
                    iso = iso_a if rng.random() < p_a else iso_b
                    at, bl = slice_read(iso, 50, 350)
                    reads_diff.append((at, bl, cb, next_umi()))
                for _ in range(max(1, int(rng.poisson(lam)))):
                    iso = iso_a if rng.random() < p_a else iso_b
                    at, bl = slice_read(iso, 950, 1250)
                    reads_diff.append((at, bl, cb, next_umi()))
                for _ in range(max(1, lam)):
                    st = int(rng.integers(260, 790))
                    at, bl = slice_read(iso_a, st, st + 250)
                    reads_diff.append((at, bl, cb, next_umi()))

            for ci in range(45):
                add_cell(f"DA_{ci:03d}", 25, 0.85)
            for ci in range(225):
                add_cell(f"DB_{ci:03d}", 5, 0.15)

        seq = "".join(g)
        fa, bam = os.path.join(td, "diff.fa"), os.path.join(td, "diff.bam")
        with open(fa, "w") as f:
            f.write(f">chr1\n{seq}\n")
        pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            for idx, (at, blocks, cb, ub) in sorted(enumerate(reads_diff), key=lambda r: r[1][0]):
                a = pysam.AlignedSegment()
                a.query_name, a.flag, a.reference_id, a.reference_start, a.mapping_quality = f"r{idx}", 0, 0, at, 60
                a.cigar = [(3 if k % 2 else 0, n) for k, n in enumerate(blocks)]
                x, parts = at, []
                for k, n in enumerate(blocks):
                    if k % 2 == 0:
                        parts.append(seq[x:x + n])
                    x += n
                a.query_sequence = "".join(parts)
                a.query_qualities = pysam.qualitystring_to_array("I" * len(a.query_sequence))
                a.set_tag("NM", 0)
                a.set_tag("XS", "+")
                a.set_tag("CB", cb)
                a.set_tag("UB", ub)
                out.write(a)
        tx_d = weft.assemble_reference(bam, os.path.join(td, "diff.gtf"), ref_fasta=fa, use_umi=True, threads=2)
        ph_d = sum(t.cross_cell_phased for t in tx_d) // 2
        assert ph_d == n_genes

    # Part B: Python solve_locus() under 10x diff-depth AND ordered same-depth cells
    dag = SegmentDAG(
        n_nodes=5, lengths=np.array([200.0, 200.0, 1200.0, 200.0, 200.0]),
        edges={0: [2], 1: [2], 2: [3, 4], 3: [], 4: []},
        in_edges={0: [], 1: [], 2: [0, 1], 3: [2], 4: [2]},
        start_nodes={0, 1}, end_nodes={3, 4}, locus_len_bp=2000.0,
    )
    perm = np.random.default_rng(1010).permutation(96)
    meus_ord, meus_diff = [], []
    for idx in range(96):
        is_a = idx < 48
        meus_ord += [
            MEU(path=((0, 2) if is_a else (1, 2)), weight=10.0, cell_id=idx),
            MEU(path=((2, 3) if is_a else (2, 4)), weight=10.0, cell_id=idx),
        ]
        cid = int(perm[idx])
        wd = 40.0 if is_a else 4.0
        meus_diff += [
            MEU(path=((0, 2) if is_a else (1, 2)), weight=wd, cell_id=cid),
            MEU(path=((2, 3) if is_a else (2, 4)), weight=wd, cell_id=cid),
        ]
    assert solve_locus(dag, meus_diff, enable_cross_cell=True).cross_cell_phased is True
    assert solve_locus(dag, meus_ord, enable_cross_cell=True).cross_cell_phased is True


def test_mdl_depth_monotonicity_and_full_length_jackpot_preservation():
    """NB-Fisher effective sample size: NB Fisher MDL stays monotone up to 1M depth and full-length isoforms keep full weight."""
    dag = SegmentDAG(
        n_nodes=4, lengths=np.array([200.0, 200.0, 200.0, 200.0]),
        edges={0: [1, 2], 1: [3], 2: [3], 3: []},
        in_edges={0: [], 1: [0], 2: [0], 3: [1, 2]},
        start_nodes={0}, end_nodes={3},
        locus_len_bp=800.0, eps_hat=0.01, phi_disp=0.05,
    )
    for f in (0.020, 0.021):
        prev = 0
        for N in (5_000, 20_000, 100_000, 1_000_000):
            meus = [MEU(path=(0, 1, 3), weight=(1.0 - f) * N), MEU(path=(0, 2, 3), weight=f * N)]
            sc = solve_locus(dag, meus, backend="cpp", enable_cross_cell=False)
            sp = solve_locus(dag, meus, backend="python", enable_cross_cell=False)
            assert len(sc.paths) == len(sp.paths) == 2
            assert len(sc.paths) >= prev
            prev = len(sc.paths)

    meus_j = [MEU(path=(0, 1, 2), weight=1000.0, start_bp=100, end_bp=1100)] + [
        MEU(path=(0, 1), weight=1.0, start_bp=100 + k * 10, end_bp=300 + k * 10) for k in range(10)
    ]
    out_j = deduplicate_bulk_jackpots(meus_j)
    fl_w = [m.weight for m in out_j if m.path == (0, 1, 2)][0]
    assert fl_w == pytest.approx(1000.0, rel=1e-6)


def test_ref_guided_umi_mdl_preserves_error_free_umis_and_collapses_sequencing_errors():
    """per-island UMI error collapse: Umis::near() preserves 1,500 error-free 8-bp UMIs while collapsing true 1-bp errors."""
    with tempfile.TemporaryDirectory() as td:
        rng = np.random.default_rng(1414)
        g = rng.choice(list("ACGT"), size=30_000)
        ex = [(2000, 2300), (2700, 3000), (3400, 3700)]
        for (a1, b1), (a2, b2) in zip(ex, ex[1:]):
            g[b1 - 3:b1 - 3 + len(DONOR)] = list(DONOR)
            g[a2 - len(ACCEPTOR) + 1:a2 + 1] = list(ACCEPTOR)
        seq = "".join(g)
        fa, bam = os.path.join(td, "u.fa"), os.path.join(td, "u.bam")
        with open(fa, "w") as f:
            f.write(f">chr1\n{seq}\n")
        pysam.faidx(fa)
        umis = set()
        while len(umis) < 1500:
            umis.add("".join(rng.choice(list("ACGT"), size=8)))
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        read_seq = "".join(seq[a:b] for a, b in ex)
        cigar = [(0, 300), (3, 400), (0, 300), (3, 400), (0, 300)]
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            rid = 0
            for u in sorted(umis):
                for _ in range(int(rng.integers(10, 21))):
                    a = pysam.AlignedSegment()
                    a.query_name, a.flag, a.reference_id, a.reference_start, a.mapping_quality = f"r{rid}", 0, 0, 2000, 60
                    a.cigar, a.query_sequence = cigar, read_seq
                    a.query_qualities = pysam.qualitystring_to_array("I" * len(read_seq))
                    a.set_tag("NM", 0)
                    a.set_tag("XS", "+")
                    a.set_tag("CB", "CELL1")
                    a.set_tag("UB", u)
                    out.write(a)
                    rid += 1
        mat = os.path.join(td, "mat.tsv")
        weft.assemble_reference(bam, os.path.join(td, "u.gtf"), ref_fasta=fa, use_umi=True, out_cell_matrix=mat, threads=2)
        cnt = sum(float(ln.strip().split("\t")[3]) for ln in open(mat).readlines()[1:])
        assert 1495.0 <= cnt <= 1525.0

        # True 1-bp UMI sequencing errors (100x parent -> 1x satellite) still collapse cleanly
        bam2 = os.path.join(td, "e.bam")
        parents = ["".join(rng.choice(list("ACGT"), size=10)) for _ in range(40)]
        with pysam.AlignmentFile(bam2, "wb", header=hdr) as out:
            rid = 0
            for u in parents:
                for k in range(100):
                    a = pysam.AlignedSegment()
                    a.query_name, a.flag, a.reference_id, a.reference_start, a.mapping_quality = f"p{rid}", 0, 0, 2000, 60
                    a.cigar = cigar
                    sm = list(read_seq)
                    mut = (k % 2 == 0)
                    if mut:
                        pos = 60 + (rid % 180)
                        sm[pos] = "ACGT"[("ACGT".index(sm[pos]) + 1) % 4]
                    a.query_sequence = "".join(sm)
                    a.query_qualities = pysam.qualitystring_to_array("I" * len(sm))
                    a.set_tag("NM", 1 if mut else 0)
                    a.set_tag("XS", "+")
                    a.set_tag("CB", "CELL1")
                    a.set_tag("UB", u)
                    out.write(a)
                    rid += 1
                for pu in (0, 4, 8):
                    sat = list(u)
                    sat[pu] = "ACGT"[("ACGT".index(sat[pu]) + 1) % 4]
                    a = pysam.AlignedSegment()
                    a.query_name, a.flag, a.reference_id, a.reference_start, a.mapping_quality = f"s{rid}", 0, 0, 2000, 60
                    a.cigar, a.query_sequence = cigar, read_seq
                    a.query_qualities = pysam.qualitystring_to_array("I" * len(read_seq))
                    a.set_tag("NM", 0)
                    a.set_tag("XS", "+")
                    a.set_tag("CB", "CELL1")
                    a.set_tag("UB", "".join(sat))
                    out.write(a)
                    rid += 1
        mat2 = os.path.join(td, "mat2.tsv")
        weft.assemble_reference(bam2, os.path.join(td, "e.gtf"), ref_fasta=fa, use_umi=True, out_cell_matrix=mat2, threads=2)
        cnt2 = sum(float(ln.strip().split("\t")[3]) for ln in open(mat2).readlines()[1:])
        assert 39.0 <= cnt2 <= 43.0


def test_ref_guided_umi_island_scoping_no_multigene_inflation_or_much_cliff():
    """Per-island UMI scoping prevents cross-gene birthday inflation, MUCH Job-split drift, and cross-gene n_tests over-collapse."""
    rng = random.Random(20261227)

    def _run_matrix(n_genes, umis_per_gene, umi_len, copies_per_umi, add_cell2_reads=0, nm_err=False):
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "ref.fa")
            bam = os.path.join(td, "in.bam")
            gtf = os.path.join(td, "out.gtf")
            mat = os.path.join(td, "mat.tsv")
            chr_len = (n_genes + 5) * 6000
            g = list(np.random.default_rng(771).choice(list("ACGT"), size=chr_len))
            for gi in range(n_genes):
                o = 1000 + gi * 6000
                ex = [(o, o + 300), (o + 700, o + 1000), (o + 1400, o + 1700)]
                for (a1, b1), (a2, b2) in zip(ex, ex[1:]):
                    g[b1 - 3:b1 - 3 + len(DONOR)] = list(DONOR)
                    g[a2 - len(ACCEPTOR) + 1:a2 + 1] = list(ACCEPTOR)
            seq = "".join(g)
            with open(fa, "w") as f:
                f.write(f">chr1\n{seq}\n")
            pysam.faidx(fa)
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
            cigar = [(0, 300), (3, 400), (0, 300), (3, 400), (0, 300)]
            recs = []
            rid = 0
            for gi in range(n_genes):
                o = 1000 + gi * 6000
                rseq = seq[o:o + 300] + seq[o + 700:o + 1000] + seq[o + 1400:o + 1700]
                if nm_err and gi == 0:
                    seen_u = set()
                    while len(seen_u) < 10:
                        seen_u.add("".join(rng.choices("ACGT", k=12)))
                    for pi, u in enumerate(sorted(seen_u)):
                        alt = ("C" if u[0] != "C" else "G") + u[1:]
                        for c_i in range(20):
                            recs.append((o, f"g0_p{pi}_{c_i}", rseq, "CELL1", u, 0))
                        mseq = ("A" if rseq[50] != "A" else "T")
                        rseq1 = rseq[:50] + mseq + rseq[51:]
                        for c_i in range(3):
                            recs.append((o, f"g0_a{pi}_{c_i}", rseq1, "CELL1", alt, 1))
                else:
                    used = set()
                    while len(used) < umis_per_gene:
                        used.add("".join(rng.choices("ACGT", k=umi_len)))
                    for u in sorted(used):
                        for _ in range(copies_per_umi):
                            recs.append((o, f"g{gi}_{rid}", rseq, "CELL1", u, 0))
                            rid += 1
            if add_cell2_reads > 0:
                o2 = 1000 + (n_genes // 2) * 6000
                rseq2 = seq[o2:o2 + 300] + seq[o2 + 700:o2 + 1000] + seq[o2 + 1400:o2 + 1700]
                bases4 = "ACGT"
                for k in range(add_cell2_reads):
                    pos2 = o2 + (k % 20)
                    u2 = "".join(bases4[(k >> (2 * j)) & 3] for j in range(umi_len))
                    recs.append((pos2, f"c2_{k}", rseq2, "CELL2", u2, 0))
            recs.sort(key=lambda t: t[0])
            with pysam.AlignmentFile(bam, "wb", header=hdr) as bf:
                for pos, nm_s, s, cb, ub, nm_v in recs:
                    a = pysam.AlignedSegment(bf.header)
                    a.query_name, a.flag, a.reference_id, a.reference_start, a.mapping_quality = nm_s, 0, 0, pos, 60
                    a.cigar = cigar
                    a.query_sequence = s
                    a.query_qualities = pysam.qualitystring_to_array("I" * len(s))
                    a.set_tag("XS", "+")
                    a.set_tag("CB", cb)
                    a.set_tag("UB", ub)
                    a.set_tag("NM", nm_v)
                    bf.write(a)
            weft.assemble_reference(bam, gtf, ref_fasta=fa, use_umi=True, out_cell_matrix=mat, threads=2)
            import re
            tx_pos = {}
            for ln in open(gtf):
                if ln.startswith("#"):
                    continue
                c = ln.split("\t")
                if len(c) > 8 and c[2] == "transcript":
                    m = re.search(r'transcript_id "([^"]+)"', c[8])
                    if m:
                        tx_pos[m.group(1)] = int(c[3])
            tot_c1, g0_c1 = 0.0, 0.0
            for ln in open(mat).readlines()[1:]:
                cb, tid, _gid, val = ln.strip().split("\t")[:4]
                if cb == "CELL1":
                    v = float(val)
                    tot_c1 += v
                    if tx_pos.get(tid, 999999) < 3000:
                        g0_c1 += v
            return tot_c1, g0_c1

    # 1. 120 disjoint genes x 10 6-bp UMIs -> true total 1,200 (must NOT inflate across genes!)
    tot6, g0_6 = _run_matrix(120, 10, 6, 3)
    assert abs(tot6 - 1200.0) <= 25.0 and abs(g0_6 - 10.0) <= 1.0, f"6-bp multi-gene inflation: tot={tot6}, g0={g0_6}"

    # 2. Cross-cell MUCH invariance: adding 270,000 unrelated CELL2 reads (crossing MUCH=262,144) must NOT change CELL1!
    tot_alone, g0_alone = _run_matrix(40, 15, 6, 2, add_cell2_reads=0)
    tot_with2, g0_with2 = _run_matrix(40, 15, 6, 2, add_cell2_reads=270000)
    assert tot_alone == tot_with2 and g0_alone == g0_with2, (
        f"Cross-cell MUCH drift on CELL1: alone=({tot_alone},{g0_alone}) vs with_cell2=({tot_with2},{g0_with2})"
    )

    # 3. Cross-gene n_tests invariance: Gene 0 with 20 true 12-bp Hamming-1 UMIs keeps 20/20 even with 60 other genes!
    _, g0_1 = _run_matrix(1, 20, 12, 3, nm_err=True)
    _, g0_61 = _run_matrix(61, 20, 12, 3, nm_err=True)
    assert g0_1 >= 19.0 and g0_61 >= 19.0, f"Cross-gene n_tests collapse: alone={g0_1} vs with_60_genes={g0_61}"


def test_cross_cell_hc3_collinear_and_rank_deficient_multibranch():
    """Active-subspace HC3 eigendecomposition phases collinear Dp=3,Ds=2 and rank-deficient 3x3 bridges in C++ & Python."""
    # A. Collinear prefix (Dp=3, Ds=2): nodes 0 & 1 co-regulated 50/50 -> suffix 4 vs node 2 -> suffix 5
    dag = SegmentDAG(
        n_nodes=6, lengths=np.array([200.0, 200.0, 200.0, 1200.0, 200.0, 200.0]),
        edges={0: [3], 1: [3], 2: [3], 3: [4, 5], 4: [], 5: []},
        in_edges={0: [], 1: [], 2: [], 3: [0, 1, 2], 4: [3], 5: [3]},
        start_nodes={0, 1, 2}, end_nodes={4, 5}, locus_len_bp=2200.0,
    )
    meus = []
    for cid in range(1, 81):
        if cid <= 40:
            meus.extend([
                MEU(path=(0, 3), weight=10.0, cell_id=cid),
                MEU(path=(1, 3), weight=10.0, cell_id=cid),
                MEU(path=(3, 4), weight=20.0, cell_id=cid),
            ])
        else:
            meus.extend([
                MEU(path=(2, 3), weight=20.0, cell_id=cid),
                MEU(path=(3, 5), weight=20.0, cell_id=cid),
            ])
    for backend in ("python", "cpp"):
        res = solve_locus(dag, meus, backend=backend, enable_cross_cell=True)
        assert res.cross_cell_phased is True, f"Collinear Dp=3,Ds=2 failed on backend={backend}"

    # B. Rank-deficient Sig on 90-cell 3x3 C++ BAM --umi (Type C 100% pure -> 0 variance in iso2 subspace)
    rng = random.Random(20261228)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "ref.fa")
        bam = os.path.join(td, "in.bam")
        gtf = os.path.join(td, "out.gtf")
        gb = list(np.random.default_rng(772).choice(list("ACGT"), size=10000))
        exons = [(500, 750), (950, 1200), (1400, 1650), (2000, 2800), (3300, 3550), (3800, 4050), (4300, 4550)]
        for a, b in exons[:3]:
            gb[b - 3:b - 3 + len(DONOR)] = list(DONOR)
        gb[2000 - len(ACCEPTOR) + 1:2001] = list(ACCEPTOR)
        gb[2800 - 3:2800 - 3 + len(DONOR)] = list(DONOR)
        for a, b in exons[4:]:
            gb[a - len(ACCEPTOR) + 1:a + 1] = list(ACCEPTOR)
        seq = "".join(gb)
        with open(fa, "w") as f:
            f.write(f">chr1\n{seq}\n")
        pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        recs = []
        rid = 0
        for cid in range(90):
            cb = f"C{cid:03d}"
            if cid < 30:
                p_cnts, s_cnts = [18, 2, 0], [18, 2, 0]
            elif cid < 60:
                p_cnts, s_cnts = [2, 18, 0], [2, 18, 0]
            else:
                p_cnts, s_cnts = [0, 0, 20], [0, 0, 20]
            for pi, cnt in enumerate(p_cnts):
                a0, b0 = exons[pi]
                for _ in range(cnt):
                    u = "".join(rng.choices("ACGT", k=12))
                    rseq = seq[a0 + 50:b0] + seq[2000:2100]
                    recs.append((a0 + 50, f"p_{rid}", [(0, b0 - a0 - 50), (3, 2000 - b0), (0, 100)], rseq, cb, u))
                    rid += 1
            for si, cnt in enumerate(s_cnts):
                a1, b1 = exons[4 + si]
                for _ in range(cnt):
                    u = "".join(rng.choices("ACGT", k=12))
                    rseq = seq[2700:2800] + seq[a1:b1 - 50]
                    recs.append((2700, f"s_{rid}", [(0, 100), (3, a1 - 2800), (0, b1 - a1 - 50)], rseq, cb, u))
                    rid += 1
            for k_m in range(20):
                st = 2010 + rng.randint(0, 530)
                rseq = seq[st:st + 250]
                recs.append((st, f"m_{cid}_{k_m}", [(0, 250)], rseq, cb, "".join(rng.choices("ACGT", k=12))))
        recs.sort(key=lambda t: t[0])
        with pysam.AlignmentFile(bam, "wb", header=hdr) as bf:
            for pos, nm_s, cig, s, cb, ub in recs:
                a = pysam.AlignedSegment(bf.header)
                a.query_name, a.flag, a.reference_id, a.reference_start, a.mapping_quality = nm_s, 0, 0, pos, 60
                a.cigar = cig
                a.query_sequence = s
                a.query_qualities = pysam.qualitystring_to_array("I" * len(s))
                a.set_tag("NM", 0)
                a.set_tag("XS", "+")
                a.set_tag("CB", cb)
                a.set_tag("UB", ub)
                bf.write(a)
        txs = weft.assemble_reference(bam, gtf, ref_fasta=fa, use_umi=True, threads=2)
        chains = {tuple(t.exons) for t in txs if len(t.exons) == 3 and t.cross_cell_phased}
        found = 0
        for idx in range(3):
            p_end, s_beg = exons[idx][1], exons[4 + idx][0]
            if any(abs(c[0][1] - p_end) <= 5 and abs(c[2][0] - s_beg) <= 5 for c in chains):
                found += 1
        assert found == 3, f"Rank-deficient 3x3 C++ BAM --umi phased only {found}/3 isoforms: {chains}"


def test_bulk_jackpot_monotone_under_tss_tes_wobble():
    """Adding 1-bp TSS/TES wobble reads to a full-length isoform never triggers a -98% shrinkage cliff."""
    base = [
        MEU(path=(0, 1, 2), weight=998.0, start_bp=100, end_bp=1100),
        MEU(path=(0, 1, 2), weight=1.0, start_bp=101, end_bp=1100),
    ]
    with_wobble = base + [
        MEU(path=(0, 1, 2), weight=1.0, start_bp=102, end_bp=1100),
    ]
    w0 = sum(m.weight for m in deduplicate_bulk_jackpots(base))
    w1 = sum(m.weight for m in deduplicate_bulk_jackpots(with_wobble))
    assert abs(w0 - 999.0) < 1e-6 and abs(w1 - 1000.0) < 1e-6 and w1 > w0, (
        f"Non-monotone TSS/TES wobble cliff: w0={w0}, w1={w1}"
    )


def test_lr_bimodal_clean1pct_noisy7pct_lex_kw_rescue():
    """Bimodal mix at the birthday k floor (1% clean + 7% noisy -> same k=13, denser w=7->5) rescues noisy transcripts."""
    rng = np.random.default_rng(1)
    bases = np.array(list("ACGT"))
    K = 200
    truth = ["".join(rng.choice(bases, int(np.clip(rng.lognormal(7.2, 0.3), 700, 3500)))) for _ in range(K)]
    noisy = set(range(K - 60, K))

    def _err(s, p):
        out = []
        for ch in s:
            u = rng.random()
            if u < p * 0.4:
                out.append("ACGT"[int(rng.integers(4))])
            elif u < p * 0.7:
                continue
            elif u < p:
                out.append(ch + "ACGT"[int(rng.integers(4))])
            else:
                out.append(ch)
        return "".join(out)

    reads = [(_err(truth[k], 0.07 if k in noisy else 0.01), k) for k in range(K) for _ in range(25)]
    rng.shuffle(reads)

    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "mix.fq")
        fa = os.path.join(td, "out.fa")
        with open(fq, "w") as f:
            for i, (s, k) in enumerate(reads):
                q = chr(33 + (12 if k in noisy else 20)) * len(s)
                f.write(f"@r{i}\n{s}\n+\n{q}\n")
        weft.assemble_denovo(fq, fa, threads=4)
        contigs, cur = [], []
        for ln in open(fa):
            if ln.startswith(">"):
                if cur:
                    contigs.append("".join(cur))
                    cur = []
            else:
                cur.append(ln.strip())
        if cur:
            contigs.append("".join(cur))
        assert len(contigs) >= 195, f"Expected ~200 contigs (140 clean + 60 noisy), got {len(contigs)}"
        tr = str.maketrans("ACGT", "TGCA")
        kmers = set()
        for c in contigs:
            rc = c.translate(tr)[::-1]
            for s in (c, rc):
                for j in range(0, len(s) - 17 + 1):
                    kmers.add(s[j:j + 17])
        noisy_hit = 0
        for k in noisy:
            t = truth[k]
            hits = sum(1 for j in range(0, len(t) - 17 + 1, 17) if t[j:j + 17] in kmers)
            if hits >= max(10, (len(t) // 17) // 2):
                noisy_hit += 1
        assert noisy_hit >= 55, f"Expected >=55/60 noisy transcripts rescued at k=13 w=7->5, got {noisy_hit}/60"
