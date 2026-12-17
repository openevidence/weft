"""Regression tests for safety, null calibration, quantification, phasing, and C++/Python parity."""
from __future__ import annotations
import os
import tempfile
import numpy as np
import pysam
import pytest

import weft
from weft import (
    MEU, SegmentDAG, solve_locus, solve_locus_cpp, solve_locus_python,
    umi_consensus_union, deduplicate_bulk_jackpots, assemble_reference, assemble_denovo,
)
from weft.cli import main as cli_main
from weft.cross_cell import refine_unphased_bridges_cross_cell


def _dag(n_nodes, lengths, edges, starts, ends, **kw):
    adj = {i: [] for i in range(n_nodes)}
    in_adj = {i: [] for i in range(n_nodes)}
    for u, v in edges:
        adj[u].append(v)
        in_adj[v].append(u)
    return SegmentDAG(
        n_nodes=n_nodes,
        lengths=np.array(lengths, dtype=float),
        edges=adj,
        in_edges=in_adj,
        start_nodes=set(starts),
        end_nodes=set(ends),
        locus_len_bp=float(sum(lengths)),
        **kw,
    )


def test_cpp_bounds_validation_and_non_topological_dag():
    """Invalid node indices, empty paths, mismatched lengths, and cycles raise ValueError (never segfault);
    non-topological DAGs are canonically reordered and solved cleanly."""
    d = _dag(3, [200, 200, 200], [(0, 1), (1, 2)], {0}, {2})
    with pytest.raises(ValueError):
        solve_locus_cpp(d, [MEU(path=())])
    with pytest.raises(ValueError):
        solve_locus_cpp(d, [MEU(path=(0, 3))])
    with pytest.raises(ValueError):
        solve_locus_cpp(d, [MEU(path=(-5, 1))])
    with pytest.raises(ValueError):
        solve_locus_cpp(d, [MEU(path=(0, 999999))])
    bad_len = SegmentDAG(n_nodes=5, lengths=np.array([200.0]), edges={0: [1]}, in_edges={1: [0]}, start_nodes={0}, end_nodes={1})
    with pytest.raises(ValueError):
        solve_locus_cpp(bad_len, [MEU(path=(0, 1))])
    cyclic = _dag(3, [200, 200, 200], [(0, 1), (1, 2), (2, 0)], {0}, {2})
    with pytest.raises(ValueError):
        solve_locus_cpp(cyclic, [MEU(path=(0, 1, 2), weight=20.0)])

    # Non-topological DAG: 1 -> 0 -> 2
    nt = _dag(3, [200, 200, 200], [(1, 0), (0, 2)], {1}, {2})
    sol_c = solve_locus_cpp(nt, [MEU(path=(1, 0, 2), weight=50.0)])
    sol_p = solve_locus_python(nt, [MEU(path=(1, 0, 2), weight=50.0)])
    assert sol_c.paths == [(1, 0, 2)]
    assert sol_p.paths == [(1, 0, 2)]


def test_full_length_identical_reads_and_quantification_ratio():
    """Identical-endpoint full-length spliced reads are preserved (not collapsed to 1),
    and 2000:200 isoform ratios stay accurate instead of saturating to 10:10."""
    with tempfile.TemporaryDirectory() as td:
        bam = os.path.join(td, "fl.bam")
        ref = os.path.join(td, "ref.fa")
        gtf = os.path.join(td, "out.gtf")
        seq = list("A" * 3000)
        for d in (300, 800):
            seq[d:d + 2] = list("GT")
        for a in (600, 1200):
            seq[a - 2:a] = list("AG")
        with open(ref, "w") as f:
            f.write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(ref)

        header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 3000}]}
        u = bam + ".u.bam"
        with pysam.AlignmentFile(u, "wb", header=header) as out:
            # 200 identical full-length Isoform A reads (exact same start=100, end=1500!)
            for i in range(200):
                a = pysam.AlignedSegment()
                a.query_name = f"flA_{i}"
                a.query_sequence = "A" * 700
                a.flag = 0
                a.reference_id = 0
                a.reference_start = 100
                a.mapping_quality = 60
                a.cigar = [(0, 200), (3, 300), (0, 200), (3, 400), (0, 300)]
                a.query_qualities = pysam.qualitystring_to_array("I" * 700)
                a.set_tag("XS", "+")
                a.set_tag("NM", 0)
                out.write(a)
            # 20 identical full-length Isoform B reads (10:1 ratio!)
            for i in range(20):
                a = pysam.AlignedSegment()
                a.query_name = f"flB_{i}"
                a.query_sequence = "A" * 500
                a.flag = 0
                a.reference_id = 0
                a.reference_start = 100
                a.mapping_quality = 60
                a.cigar = [(0, 200), (3, 900), (0, 300)]
                a.query_qualities = pysam.qualitystring_to_array("I" * 500)
                a.set_tag("XS", "+")
                a.set_tag("NM", 0)
                out.write(a)
        pysam.sort("-o", bam, u)
        pysam.index(bam)
        os.remove(u)

        txs = assemble_reference(bam, gtf, ref_fasta=ref)
        assert len(txs) == 2
        ab_by_nex = {len(t.exons): t.abundance for t in txs}
        ratio = ab_by_nex[3] / max(ab_by_nex[2], 1e-6)
        assert 5.0 <= ratio <= 18.0, f"Expected ~10:1 abundance ratio, got {ratio:.2f}"


def test_unstranded_spliced_bam_without_xs_or_ref():
    """Spliced BAM with no XS/ts tags and ref_fasta=None (default STAR output) assembles cleanly."""
    with tempfile.TemporaryDirectory() as td:
        bam = os.path.join(td, "star_no_xs.bam")
        gtf = os.path.join(td, "out.gtf")
        header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 5000}]}
        u = bam + ".u.bam"
        with pysam.AlignmentFile(u, "wb", header=header) as out:
            for i in range(25):
                off = i % 8
                a = pysam.AlignedSegment()
                a.query_name = f"r_{i}"
                a.query_sequence = "A" * (400 - off)
                a.flag = 0 if (i % 2 == 0) else 16
                a.reference_id = 0
                a.reference_start = 200 + off
                a.mapping_quality = 60
                a.cigar = [(0, 200 - off), (3, 500), (0, 200)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (400 - off))
                a.set_tag("NM", 0)
                out.write(a)
        pysam.sort("-o", bam, u)
        pysam.index(bam)
        os.remove(u)

        txs = assemble_reference(bam, gtf, ref_fasta=None)
        assert len(txs) == 1
        assert len(txs[0].exons) == 2
        assert txs[0].strand == "."


def test_unspliced_background_null_1x_2x_5x():
    """Pure uniform unspliced background at 1x, 2x, 5x on a 1 Mb genome emits 0 false transcripts."""
    rng = np.random.default_rng(1234)
    genome_len = 1_000_000
    for depth in (1, 2, 5):
        n_reads = int(depth * genome_len / 150)
        with tempfile.TemporaryDirectory() as td:
            bam = os.path.join(td, f"bg_{depth}x.bam")
            gtf = os.path.join(td, f"bg_{depth}x.gtf")
            header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": genome_len}]}
            u = bam + ".u.bam"
            starts = np.sort(rng.integers(0, genome_len - 150, size=n_reads))
            with pysam.AlignmentFile(u, "wb", header=header) as out:
                for i, st in enumerate(starts):
                    a = pysam.AlignedSegment()
                    a.query_name = f"bg_{i}"
                    a.query_sequence = "A" * 150
                    a.flag = 0 if (i & 1) == 0 else 16
                    a.reference_id = 0
                    a.reference_start = int(st)
                    a.mapping_quality = 60
                    a.cigar = [(0, 150)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 150)
                    a.set_tag("NM", 0)
                    out.write(a)
            pysam.sort("-o", bam, u)
            pysam.index(bam)
            os.remove(u)
            txs = assemble_reference(bam, gtf, ref_fasta=None)
            assert len(txs) == 0, f"Expected 0 false transcripts at {depth}x uniform background, got {len(txs)}"


def test_bridge_shared_flanking_mate_does_not_certify_and_cross_cell_3iso():
    """A mate pair touching only shared flanking exons (0,6) carries Z_phase^2=0 and must NOT certify bridge 3;
    cross-cell NNLS recovers all 3 isoforms across a 2x2 bridge instead of dropping the 3rd."""
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6)]
    d = _dag(7, [250, 200, 200, 1500, 200, 200, 250], edges, {0}, {6}, eps_hat=0.005)
    meus_base = [MEU(path=(0, 1, 3)), MEU(path=(3, 4, 6)), MEU(path=(0, 2, 3)), MEU(path=(3, 5, 6))] * 50
    # Add shared-flank mate (0,) + (6,) and one-sided mate (1,3) + (6,) -> ZERO phasing information!
    meus_shared = meus_base + [MEU(path=(0,), mate_path=(6,), weight=5.0), MEU(path=(1, 3), mate_path=(6,), weight=5.0)]
    sol = solve_locus(d, meus_shared, enable_cross_cell=False)
    assert 3 in sol.unphased_bridges

    # 3-isoform cross-cell mixture across bridge 3: (0,1,3,4,6), (0,1,3,5,6), (0,2,3,5,6)
    # Row 0 (pre=(0,1,3)) splits 60/40 between suf 4 and suf 5; Row 1 (pre=(0,2,3)) goes 100% to suf 5!
    meus_3 = []
    for cid, p_row0 in enumerate(np.linspace(0.05, 0.95, 25)):
        n_14 = int(round(100 * p_row0 * 0.6))
        n_15 = int(round(100 * p_row0 * 0.4))
        n_25 = int(round(100 * (1.0 - p_row0)))
        meus_3 += [MEU(path=(0, 1, 3), cell_id=cid), MEU(path=(3, 4, 6), cell_id=cid)] * n_14
        meus_3 += [MEU(path=(0, 1, 3), cell_id=cid), MEU(path=(3, 5, 6), cell_id=cid)] * n_15
        meus_3 += [MEU(path=(0, 2, 3), cell_id=cid), MEU(path=(3, 5, 6), cell_id=cid)] * n_25
    sol3 = solve_locus(d, meus_3, enable_cross_cell=True)
    assert set(sol3.paths) == {(0, 1, 3, 4, 6), (0, 1, 3, 5, 6), (0, 2, 3, 5, 6)}
    assert sol3.unphased_bridges == []


def test_umi_incompatible_satellite_never_creates_chimera():
    """Hamming-1 satellite UMI on mutually exclusive exon (0,2,3) must NOT merge into (0,1,3) -> illegal (0,1,2,3)."""
    raw = [
        {"umi": "AAAAAAAA", "path": (0, 1, 3), "cell_id": 0},
        {"umi": "AAAAAAAA", "path": (0, 1, 3), "cell_id": 0},
        {"umi": "AAAAAAAA", "path": (0, 1, 3), "cell_id": 0},
        {"umi": "AAAAAAAC", "path": (0, 2, 3), "cell_id": 0},
    ]
    meus, _ = umi_consensus_union(raw, umi_len=8, eps_umi=0.005)
    paths = {m.path for m in meus}
    assert (0, 1, 2, 3) not in paths
    assert (0, 1, 3) in paths and (0, 2, 3) in paths


def test_denovo_short_tx_in_long_read_mix_and_input_validation():
    """Short 300 bp transcripts survive in a 300 bp + 1500 bp mix; missing FASTQ & mismatched R1/R2 raise clean errors."""
    rng = np.random.default_rng(314)
    bases = np.array(list("ACGT"))
    s_short = "".join(rng.choice(bases, size=300))
    s_long = "".join(rng.choice(bases, size=1500))
    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "mix.fq")
        out_fa = os.path.join(td, "out.fa")
        with open(fq, "w") as f:
            rid = 0
            for _ in range(40):
                f.write(f"@s{rid}\n{s_short}\n+\n{'I'*300}\n"); rid += 1
            for _ in range(60):
                f.write(f"@l{rid}\n{s_long}\n+\n{'I'*1500}\n"); rid += 1
        res = assemble_denovo(fq, out_fa, threads=4, stranded="forward")
        assert res.n_transcripts == 2

        with pytest.raises(FileNotFoundError):
            assemble_denovo(os.path.join(td, "does_not_exist.fq"), out_fa)

        fq2 = os.path.join(td, "short_r2.fq")
        with open(fq2, "w") as f:
            f.write(f"@r0\n{s_short}\n+\n{'I'*300}\n")
        with pytest.raises(ValueError):
            assemble_denovo(fq, out_fa, r2_paths=fq2)

        # CLI validation: --out-fasta without --ref returns non-zero!
        rc = cli_main(["assemble", "--bam", fq, "-o", os.path.join(td, "x.gtf"), "--out-fasta", out_fa])
        assert rc != 0


def test_lam0_normalization_and_300_random_dags_cpp_python_parity():
    """Verify normalized lam0 on dense 30-node chain, >32-isoform star DAG, n_nodes>128 DAG,
    and 300 random DAGs match 100% identically between C++20 and Python reference."""
    # 1. 30-node linear chain with locus_len_bp=600 (previously sum_lam0=10.0 caused paths=[])
    d30 = _dag(30, [200] * 30, [(i, i + 1) for i in range(29)], {0}, {29})
    d30.locus_len_bp = 600.0
    m30 = [MEU(path=(i, i + 1), weight=10.0) for i in range(29)]
    s30_c = solve_locus_cpp(d30, m30)
    s30_p = solve_locus_python(d30, m30)
    assert len(s30_c.paths) == 1 and s30_c.paths == s30_p.paths

    # 2. >32-isoform star DAG (40 isoforms — previously C++ truncated at 32!)
    edges40 = [(0, i) for i in range(1, 41)] + [(i, 41) for i in range(1, 41)]
    d40 = _dag(42, [200] * 42, edges40, {0}, {41})
    m40 = [MEU(path=(0, i, 41), weight=25.0) for i in range(1, 41)]
    s40_c = solve_locus_cpp(d40, m40)
    s40_p = solve_locus_python(d40, m40)
    assert len(s40_c.paths) == 40 and set(s40_c.paths) == set(s40_p.paths)

    # 3. n_nodes > 128 DAG (previously C++ cap=3 dropped an isoform!)
    e140 = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (5, 6), (5, 7), (6, 8), (7, 8)] + [(i, i + 1) for i in range(8, 139)]
    d140 = _dag(140, [200] * 140, e140, {0}, {139})
    m140 = (
        [MEU(path=(0, 1, 3, 4, 5, 6, 8), weight=120.0), MEU(path=(0, 2, 3, 4, 5, 7, 8), weight=120.0)]
        + [MEU(path=(i, i + 1), weight=80.0) for i in range(8, 139)]
    )
    s140_c = solve_locus_cpp(d140, m140)
    s140_p = solve_locus_python(d140, m140)
    assert len(s140_c.paths) == 2 and set(s140_c.paths) == set(s140_p.paths)

    # 4. 300 random DAGs exact-set C++20 vs Python parity fuzz test!
    rng = np.random.default_rng(202604)
    for trial in range(300):
        n = int(rng.integers(3, 14))
        lens = rng.uniform(80.0, 400.0, size=n)
        edges = []
        for u in range(n - 1):
            # Ensure connected DAG
            v_main = u + 1
            edges.append((u, v_main))
            for v in range(u + 2, min(n, u + 5)):
                if rng.random() < 0.35:
                    edges.append((u, v))
        d_r = _dag(n, lens, edges, {0}, {n - 1}, eps_hat=0.005, phi_disp=0.05)
        # Generate 1-3 random valid s->t paths and sample subpaths
        meus = []
        n_iso = int(rng.integers(1, 4))
        for _ in range(n_iso):
            p = [0]
            while p[-1] != n - 1:
                outs = d_r.edges[p[-1]]
                p.append(int(outs[int(rng.integers(0, len(outs)))]))
            p = tuple(p)
            cnt = int(rng.integers(10, 60))
            for _r in range(cnt):
                if len(p) <= 2 or rng.random() < 0.3:
                    meus.append(MEU(path=p, weight=1.0))
                else:
                    L_sub = int(rng.integers(2, min(len(p), 5) + 1))
                    st = int(rng.integers(0, len(p) - L_sub + 1))
                    meus.append(MEU(path=p[st:st + L_sub], weight=1.0))
        sc = solve_locus_cpp(d_r, meus)
        sp = solve_locus_python(d_r, meus)
        assert sc.paths == sp.paths, f"Trial {trial}: C++ {sc.paths} != Python {sp.paths}"
        assert np.allclose(sc.abundances, sp.abundances, rtol=1e-4, atol=1e-4), f"Trial {trial} abund mismatch"
        assert sc.unphased_bridges == sp.unphased_bridges, f"Trial {trial} unphased mismatch"


def test_80_equal_isoform_star_and_60x_long_read_denovo():
    """80 equally-expressed isoforms on a shared repeat star recover all 80 (never pruned by sibling dilution),
    and 60x 1.5-kb 1%-error de novo long reads recover >= 95/100 transcripts via Bloom-aware spectrum eps_hat."""
    edges80 = [(0, i) for i in range(1, 81)] + [(i, 81) for i in range(1, 81)]
    d80 = _dag(82, [200] * 82, edges80, {0}, {81})
    m80 = [MEU(path=(0, i, 81), weight=40.0) for i in range(1, 81)]
    s80_c = solve_locus_cpp(d80, m80)
    s80_p = solve_locus_python(d80, m80)
    assert len(s80_c.paths) == 80 and set(s80_c.paths) == set(s80_p.paths)

    rng = np.random.default_rng(7)
    bases = np.array(list("ACGT"))
    txs = ["".join(rng.choice(bases, size=1500)) for _ in range(100)]
    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "lr60.fq")
        fa = os.path.join(td, "out.fa")
        with open(fq, "w") as f:
            rid = 0
            for seq in txs:
                for _ in range(60):
                    arr = list(seq)
                    for idx_b in range(len(arr)):
                        if rng.random() < 0.01:
                            arr[idx_b] = "ACGT"[("ACGT".index(arr[idx_b]) + int(rng.integers(1, 4))) % 4]
                    f.write(f"@r{rid}\n{''.join(arr)}\n+\n{'I'*len(arr)}\n")
                    rid += 1
        res = assemble_denovo(fq, fa, threads=4, stranded="forward")
        assert res.n_transcripts >= 95, f"Expected >=95/100 at 60x 1% error, got {res.n_transcripts} (eps={res.eps_hat})"


def test_multiseed_random_dag_parity_including_low_weight_branches():
    """Verify exact C++/Python parity across 300 extra random DAGs with unbalanced low-weight branches."""
    for seed in (0, 1, 2026):
        rng = np.random.default_rng(seed)
        for trial in range(100):
            n = int(rng.integers(4, 15))
            lens = rng.uniform(60.0, 350.0, size=n)
            edges = [(u, u + 1) for u in range(n - 1)]
            for u in range(n - 1):
                for v in range(u + 2, min(n, u + 6)):
                    if rng.random() < 0.4:
                        edges.append((u, v))
            d_r = _dag(n, lens, edges, {0}, {n - 1}, eps_hat=0.005, phi_disp=0.05)
            meus = []
            for _ in range(int(rng.integers(2, 6))):
                p = [0]
                while p[-1] != n - 1:
                    outs = d_r.edges[p[-1]]
                    p.append(int(outs[int(rng.integers(0, len(outs)))]))
                p = tuple(p)
                w_iso = float(rng.choice([1.0, 2.0, 5.0, 20.0, 50.0]))
                meus.append(MEU(path=p, weight=w_iso))
                for _sub in range(int(rng.integers(1, 4))):
                    if len(p) >= 3:
                        st = int(rng.integers(0, len(p) - 1))
                        meus.append(MEU(path=p[st:st + 2], weight=float(rng.integers(1, 8))))
            sc = solve_locus_cpp(d_r, meus)
            sp = solve_locus_python(d_r, meus)
            assert sc.paths == sp.paths, f"seed={seed} trial={trial}: C++ {sc.paths} != Py {sp.paths}"
            assert np.allclose(sc.abundances, sp.abundances, rtol=1e-4, atol=1e-4), f"seed={seed} trial={trial} abund"


def test_native_bam_vs_pysam_parity():
    """Verify the native C++20/OpenMP BGZF/BAM front-end matches the pysam fallback on a multi-isoform BAM."""
    with tempfile.TemporaryDirectory() as td:
        bam = os.path.join(td, "par.bam")
        ref = os.path.join(td, "ref.fa")
        gtf_c = os.path.join(td, "cpp.gtf")
        gtf_p = os.path.join(td, "py.gtf")
        seq = list("A" * 3000)
        for d in (300, 800):
            seq[d:d + 2] = list("GT")
        for a in (600, 1200):
            seq[a - 2:a] = list("AG")
        with open(ref, "w") as f:
            f.write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(ref)

        header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 3000}]}
        u = bam + ".u.bam"
        with pysam.AlignmentFile(u, "wb", header=header) as out:
            for i in range(30):
                off = i % 10
                a = pysam.AlignedSegment()
                a.query_name = f"A_{i}"
                a.query_sequence = "A" * (700 - off)
                a.flag = 0
                a.reference_id = 0
                a.reference_start = 100 + off
                a.mapping_quality = 60
                a.cigar = [(0, 200 - off), (3, 300), (0, 200), (3, 400), (0, 300)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (700 - off))
                a.set_tag("XS", "+")
                a.set_tag("NM", 0)
                out.write(a)
            for i in range(15):
                off = i % 10
                a = pysam.AlignedSegment()
                a.query_name = f"B_{i}"
                a.query_sequence = "A" * (500 - off)
                a.flag = 0
                a.reference_id = 0
                a.reference_start = 100 + off
                a.mapping_quality = 60
                a.cigar = [(0, 200 - off), (3, 900), (0, 300)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (500 - off))
                a.set_tag("XS", "+")
                a.set_tag("NM", 0)
                out.write(a)
        pysam.sort("-o", bam, u)
        pysam.index(bam)
        os.remove(u)

        tx_c = assemble_reference(bam, gtf_c, ref_fasta=ref, backend="cpp")
        tx_p = assemble_reference(bam, gtf_p, ref_fasta=ref, backend="python")
        ic_c = {tuple((t.exons[i][1], t.exons[i + 1][0]) for i in range(len(t.exons) - 1)) for t in tx_c}
        ic_p = {tuple((t.exons[i][1], t.exons[i + 1][0]) for i in range(len(t.exons) - 1)) for t in tx_p}
        assert ic_c == ic_p and len(ic_c) == 2


def test_monotone_bulk_duplicate_shrinkage():
    """Smooth monotone shrinkage: increasing identical-coordinate counts NEVER causes a skipping isoform to disappear!"""
    from weft.umi import deduplicate_bulk_jackpots
    weights = []
    for n_dup in (3, 6, 10, 11, 20, 100, 1000):
        meus = [MEU(path=(0, 1, 2), weight=1.0, start_bp=100 + i, end_bp=400 + i) for i in range(40)]
        meus += [MEU(path=(0, 2), weight=1.0, start_bp=100, end_bp=400) for _ in range(n_dup)]
        out = deduplicate_bulk_jackpots(meus)
        w_skip = sum(m.weight for m in out if m.path == (0, 2))
        weights.append(w_skip)
    for i in range(len(weights) - 1):
        assert weights[i] <= weights[i + 1], f"Non-monotone duplicate shrinkage: {weights}"
    assert weights[-1] >= 10.0


def test_truncated_and_malformed_bam_raise_cleanly():
    """Truncated BAM, huge n_ref header, and uint32 block_size=0xFFFFFFFF overflow raise OSError without crashing."""
    import gzip, struct
    with tempfile.TemporaryDirectory() as td:
        bam = os.path.join(td, "ok.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 3000}]}
        with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            for i in range(20):
                a = pysam.AlignedSegment()
                a.query_name = f"r{i}"; a.query_sequence = "A" * 200; a.flag = 0; a.reference_id = 0
                a.reference_start = 100 + i; a.mapping_quality = 60; a.cigar = [(0, 200)]
                a.query_qualities = pysam.qualitystring_to_array("I" * 200); out.write(a)
        raw = open(bam, "rb").read()
        trunc = os.path.join(td, "trunc.bam")
        open(trunc, "wb").write(raw[:len(raw) // 2])
        with pytest.raises(OSError):
            assemble_reference(trunc, os.path.join(td, "t.gtf"), backend="cpp")

        ovf = os.path.join(td, "ovf.bam")
        with gzip.open(ovf, "wb") as gz:
            gz.write(b"BAM\x01" + struct.pack("<IiI", 0, 1, 5) + b"chr1\x00" + struct.pack("<I", 1000))
            gz.write(struct.pack("<I", 0xFFFFFFFF) + b"A" * 20000)
        with pytest.raises(OSError):
            assemble_reference(ovf, os.path.join(td, "o.gtf"), backend="cpp")

        h_nref = os.path.join(td, "huge.bam")
        with gzip.open(h_nref, "wb") as gz:
            gz.write(b"BAM\x01" + struct.pack("<Ii", 0, 1500000000))
        with pytest.raises(OSError):
            assemble_reference(h_nref, os.path.join(td, "h.gtf"), backend="cpp")


def test_bam_xs_z_tag_preserved_and_denovo_1x_gap_bridge():
    """XS:Z:+ string strand tag is preserved by native C++ BAM reader, and de novo 1x gap bridge stitches single-read dips."""
    with tempfile.TemporaryDirectory() as td:
        bam = os.path.join(td, "xsz.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 3000}]}
        u = bam + ".u.bam"
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            for i in range(20):
                a = pysam.AlignedSegment()
                a.query_name = f"r{i}"; off = i % 5; a.query_sequence = "A" * (400 - off); a.flag = 0; a.reference_id = 0; a.reference_start = 100 + off; a.mapping_quality = 60
                a.cigar = [(0, 200 - off), (3, 300), (0, 200)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (400 - off))
                a.set_tag("XS", "+", value_type="Z")
                out.write(a)
        pysam.sort("-o", bam, u); os.remove(u)
        tx_c = assemble_reference(bam, os.path.join(td, "c.gtf"), backend="cpp")
        tx_p = assemble_reference(bam, os.path.join(td, "p.gtf"), backend="python")
        assert len(tx_c) == 1 and tx_c[0].strand == "+"
        assert tx_c[0].strand == tx_p[0].strand and tx_c[0].exons == tx_p[0].exons

        # De novo 1x single-read gap bridge test (1.2 kb transcript, 30x depth, 40-bp interior dip covered by 1 read!)
        rng = np.random.default_rng(123)
        seq = "".join(rng.choice(list("ACGT"), size=1200))
        fq = os.path.join(td, "gap.fq")
        fa = os.path.join(td, "gap.fa")
        with open(fq, "w") as f:
            rid = 0
            for _ in range(120):
                st = int(rng.integers(0, 600 - 150 + 1))
                f.write(f"@L{rid}\n{seq[st:st+150]}\n+\n{'I'*150}\n"); rid += 1
                st2 = int(rng.integers(620, 1200 - 150 + 1))
                f.write(f"@R{rid}\n{seq[st2:st2+150]}\n+\n{'I'*150}\n"); rid += 1
            f.write(f"@BRIDGE1\n{seq[530:680]}\n+\n{'I'*150}\n")
            f.write(f"@BRIDGE2\n{seq[532:682]}\n+\n{'I'*150}\n")
        res = assemble_denovo(fq, fa, threads=2, stranded="forward")
        assert res.n_transcripts == 1, f"Expected 1 stitched transcript across 1x gap, got {res.n_transcripts}"


def test_bam_and_sam_identical_output():
    """BAM and SAM inputs route through the exact same unified C++20 front-end with identical output."""
    with tempfile.TemporaryDirectory() as td:
        bam = os.path.join(td, "in.bam")
        sam = os.path.join(td, "in.sam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 4000}]}
        u = bam + ".u.bam"
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            for i in range(25):
                off = i % 6
                a = pysam.AlignedSegment()
                a.query_name = f"A{i}"; a.query_sequence = "A" * (600 - off); a.flag = 0; a.reference_id = 0
                a.reference_start = 100 + off; a.mapping_quality = 60
                a.cigar = [(0, 200 - off), (3, 300), (0, 200), (3, 400), (0, 200)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (600 - off))
                a.set_tag("XS", "+")
                out.write(a)
            for i in range(12):
                off = i % 6
                a = pysam.AlignedSegment()
                a.query_name = f"B{i}"; a.query_sequence = "A" * (400 - off); a.flag = 0; a.reference_id = 0
                a.reference_start = 100 + off; a.mapping_quality = 60
                a.cigar = [(0, 200 - off), (3, 900), (0, 200)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (400 - off))
                a.set_tag("XS", "+")
                out.write(a)
        pysam.sort("-o", bam, u); os.remove(u)
        with pysam.AlignmentFile(bam, "rb") as fin, pysam.AlignmentFile(sam, "w", header=fin.header) as fout:
            for aln in fin:
                fout.write(aln)
        tb = assemble_reference(bam, os.path.join(td, "b.gtf"))
        ts_o = assemble_reference(sam, os.path.join(td, "s.gtf"))
        assert [(t.chrom, t.strand, t.exons, round(t.abundance, 4)) for t in tb] == [
            (t.chrom, t.strand, t.exons, round(t.abundance, 4)) for t in ts_o
        ]


def test_single_read_chimera_does_not_fuse_and_umi_tagged_parity():
    """1 chimeric read between two unrelated transcripts NEVER fuses them; unique UB-tagged BAM matches untagged BAM."""
    rng = np.random.default_rng(77)
    s1 = "".join(rng.choice(list("ACGT"), size=1000))
    s2 = "".join(rng.choice(list("ACGT"), size=1000))
    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "chim.fq")
        fa = os.path.join(td, "chim.fa")
        with open(fq, "w") as f:
            rid = 0
            for seq in (s1, s2):
                for _ in range(150):
                    st = int(rng.integers(0, 1000 - 150 + 1))
                    f.write(f"@r{rid}\n{seq[st:st+150]}\n+\n{'I'*150}\n"); rid += 1
            # 1 single chimeric read gluing last 75 bp of s1 to first 75 bp of s2
            f.write(f"@CHIM\n{s1[-75:] + s2[:75]}\n+\n{'I'*150}\n")
        res = assemble_denovo(fq, fa, threads=2, stranded="forward")
        assert res.n_transcripts == 2, f"Single chimeric read fused transcripts! Got {res.n_transcripts}"

        # Unique UB-tagged BAM with use_umi=True must produce IDENTICAL structures to untagged BAM!
        bam_u = os.path.join(td, "untagged.bam")
        bam_t = os.path.join(td, "tagged.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 4000}]}
        for path_b, add_ub in ((bam_u, False), (bam_t, True)):
            u = path_b + ".u.bam"
            with pysam.AlignmentFile(u, "wb", header=hdr) as out:
                bases = "ACGT"
                for i in range(30):
                    off = i % 6
                    a = pysam.AlignedSegment()
                    a.query_name = f"r{i}"; a.query_sequence = "A" * (600 - off); a.flag = 0; a.reference_id = 0
                    a.reference_start = 100 + off; a.mapping_quality = 60
                    a.cigar = [(0, 200 - off), (3, 300), (0, 200), (3, 400), (0, 200)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * (600 - off))
                    a.set_tag("XS", "+")
                    if add_ub:
                        # Unique 10-bp UMI with Hamming distance >= 3 between molecules
                        u_seq = "".join(bases[(i // (4 ** d)) % 4] for d in range(5)) * 2
                        a.set_tag("UB", u_seq)
                        a.set_tag("CB", "CELL1")
                    out.write(a)
            pysam.sort("-o", path_b, u); os.remove(u)
        tu = assemble_reference(bam_u, os.path.join(td, "u.gtf"), use_umi=False)
        tt = assemble_reference(bam_t, os.path.join(td, "t.gtf"), use_umi=True)
        assert [(t.chrom, t.strand, t.exons) for t in tu] == [(t.chrom, t.strand, t.exons) for t in tt]


def test_v030_null_calibration_with_2pct_random_splice_gaps():
    """Uniform background (0.5x, 2x, 5x) and 2% random splice gaps (with and without --ref) emit 0 false transcripts."""
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        gseq = "".join(rng.choice(list("ACGT"), size=120000))
        open(fa, "w").write(">chr1\n" + gseq + "\n")
        pysam.faidx(fa)
        for cov, jfrac, use_ref in [(0.5, 0.0, True), (2.0, 0.02, True), (2.0, 0.02, False)]:
            bam = os.path.join(td, f"n_{cov}_{jfrac}_{use_ref}.bam")
            u = bam + ".u.bam"
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 120000}]}
            n_reads = int(cov * 120000 / 150)
            with pysam.AlignmentFile(u, "wb", header=hdr) as out:
                for i in range(n_reads):
                    pos = int(rng.integers(0, 120000 - 1500))
                    a = pysam.AlignedSegment()
                    a.query_name = f"r{i}"; a.query_sequence = gseq[pos:pos+150]; a.flag = 0; a.reference_id = 0
                    a.reference_start = pos; a.mapping_quality = 60
                    if rng.random() < jfrac:
                        a.cigar = [(0, 75), (3, int(rng.integers(80, 800))), (0, 75)]
                    else:
                        a.cigar = [(0, 150)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 150)
                    a.set_tag("NM", 0)
                    out.write(a)
            pysam.sort("-o", bam, u); os.remove(u)
            txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=(fa if use_ref else None))
            assert len(txs) == 0, f"Null cov={cov} jfrac={jfrac} ref={use_ref} emitted {len(txs)} transcripts!"


def test_v030_intronic_overhang_stub_and_kirchhoff_alt_tes():
    """4-bp intronic overhang stubs never fracture a multi-exon gene, and Kirchhoff flow sinks recover internal alt-TES."""
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "ref.fa")
        seq = list("A" * 4000)
        for d in (300, 800, 1300):
            seq[d:d + 2] = list("GT")
        for a in (600, 1100, 1600):
            seq[a - 2:a] = list("AG")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)

        bam = os.path.join(td, "stub.bam")
        u = bam + ".u.bam"
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 4000}]}
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            # 15 long-isoform reads spanning all 3 introns [300,600), [800,1100), [1300,1600)
            for i in range(15):
                off = i % 5
                a = pysam.AlignedSegment()
                a.query_name = f"L{i}"; a.query_sequence = "A" * (800 - off); a.flag = 0; a.reference_id = 0
                a.reference_start = 100 + off; a.mapping_quality = 60
                a.cigar = [(0, 200 - off), (3, 300), (0, 200), (3, 300), (0, 200), (3, 300), (0, 200)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (800 - off))
                a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
            # 50 shorter alt-TES isoform reads stopping at exon 2 (only intron [300,600)!)
            for i in range(50):
                off = i % 5
                a = pysam.AlignedSegment()
                a.query_name = f"S{i}"; a.query_sequence = "A" * (400 - off); a.flag = 0; a.reference_id = 0
                a.reference_start = 100 + off; a.mapping_quality = 60
                a.cigar = [(0, 200 - off), (3, 300), (0, 200)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (400 - off))
                a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
            # 4 noisy reads overhanging 4 bp into intron [300,600) right before acceptor 600 (596..800)!
            for i in range(4):
                a = pysam.AlignedSegment()
                a.query_name = f"OVH{i}"; a.query_sequence = "A" * 204; a.flag = 0; a.reference_id = 0
                a.reference_start = 596; a.mapping_quality = 60; a.cigar = [(0, 204)]
                a.query_qualities = pysam.qualitystring_to_array("I" * 204)
                a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
        pysam.sort("-o", bam, u); os.remove(u)
        txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa)
        chains = {tuple((t.exons[i][1], t.exons[i + 1][0]) for i in range(len(t.exons) - 1)) for t in txs}
        assert ((300, 601), (800, 1101), (1300, 1601)) in chains
        assert ((300, 601),) in chains
        assert len(chains) == 2, f"Expected exact 2 isoforms without stub fracture, got {chains}"


def test_v030_gtag_targeted_splice_gap_null_zero_fps():
    """Uniform 1x/2x/5x background with 0.2% or 2% GT-AG-targeted one-off splice gaps emits strictly 0 transcripts with --ref."""
    rng = np.random.default_rng(123)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        gseq = "".join(rng.choice(list("ACGT"), size=300000))
        open(fa, "w").write(">chr1\n" + gseq + "\n")
        pysam.faidx(fa)
        # Pre-index GT and AG coordinates so every injected spurious splice gap lands on exact genomic GT..AG!
        gts = [i for i in range(100, 298000) if gseq[i:i + 2] == "GT"]
        ags = [i + 2 for i in range(100, 298000) if gseq[i:i + 2] == "AG"]
        ags_arr = np.array(ags, dtype=np.int64)
        for cov, jfrac in [(2.0, 0.02), (5.0, 0.02), (5.0, 0.002)]:
            bam = os.path.join(td, f"gt_{cov}_{jfrac}.bam")
            u = bam + ".u.bam"
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 300000}]}
            n_reads = int(cov * 300000 / 100)
            with pysam.AlignmentFile(u, "wb", header=hdr) as out:
                for i in range(n_reads):
                    a = pysam.AlignedSegment()
                    a.query_name = f"r{i}"; a.flag = 0; a.reference_id = 0; a.mapping_quality = 60
                    if rng.random() < jfrac:
                        d = gts[int(rng.integers(0, len(gts)))]
                        idx = int(np.searchsorted(ags_arr, d + 80))
                        if idx < len(ags_arr) and ags_arr[idx] - d < 1200:
                            ac = int(ags_arr[idx])
                            a.reference_start = d - 50
                            a.query_sequence = gseq[d - 50:d] + gseq[ac:ac + 50]
                            a.cigar = [(0, 50), (3, ac - d), (0, 50)]
                        else:
                            pos = int(rng.integers(0, 300000 - 200))
                            a.reference_start = pos; a.query_sequence = gseq[pos:pos + 100]; a.cigar = [(0, 100)]
                    else:
                        pos = int(rng.integers(0, 300000 - 200))
                        a.reference_start = pos; a.query_sequence = gseq[pos:pos + 100]; a.cigar = [(0, 100)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 100)
                    a.set_tag("NM", 0); out.write(a)
            pysam.sort("-o", bam, u); os.remove(u)
            txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa)
            assert len(txs) == 0, f"GT-AG-targeted null cov={cov} jfrac={jfrac} emitted {len(txs)} false transcripts!"


def test_v030_steep_3p_bias_no_false_internal_start():
    """A single-isoform 8-exon gene with a 1.5-kb internal exon under steep 3' bias (half-life 462 bp & 346 bp) emits 1 intact transcript."""
    for exl in ([200, 200, 1500, 200, 200, 200, 200, 300], [300, 1500, 300]):
        _check_3p_bias_layout(exl)


def _check_3p_bias_layout(exl):
    inl = 300
    ex = []
    pos = 100
    for L in exl:
        ex.append((pos, pos + L))
        pos += L + inl
    TL = sum(exl)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "ref.fa")
        seq = list("A" * (pos + 200))
        for i in range(len(ex) - 1):
            d, a = ex[i][1], ex[i + 1][0]
            seq[d:d + 2] = list("GT")
            seq[a - 2:a] = list("AG")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)

        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": pos + 200}]}
        for g in (0.0015, 0.0020):
            w = np.exp(-g * (TL - 100 - np.arange(TL - 99)))
            w /= w.sum()
            for seed in range(10):
                rng = np.random.default_rng(seed)
                u = os.path.join(td, f"u_{g}_{seed}.bam")
                bam = os.path.join(td, f"b_{g}_{seed}.bam")
                starts = rng.choice(TL - 99, size=3000, p=w)
                read_starts = []
                with pysam.AlignmentFile(u, "wb", header=hdr) as out:
                    for i, t0 in enumerate(starts):
                        t = int(t0); cig = []; st = None; rem = 100; acc = 0
                        for j, (a_e, b_e) in enumerate(ex):
                            el = b_e - a_e
                            if t >= acc + el:
                                acc += el; continue
                            off = t - acc; take = min(rem, el - off)
                            if st is None: st = a_e + off
                            cig.append((0, take)); rem -= take; t += take; acc += el
                            if rem == 0: break
                            cig.append((3, ex[j + 1][0] - b_e))
                        read_starts.append(st)
                        a = pysam.AlignedSegment()
                        a.query_name = f"r{i}"; a.query_sequence = "A" * 100; a.flag = 0; a.reference_id = 0
                        a.reference_start = st; a.mapping_quality = 60; a.cigar = cig
                        a.query_qualities = pysam.qualitystring_to_array("I" * 100)
                        a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
                pysam.sort("-o", bam, u); os.remove(u)
                first_cov = min(j for j, (a_e, b_e) in enumerate(ex) if sum(1 for rs in read_starts if a_e <= rs < b_e) >= 3)
                full = len(ex) - first_cov
                txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa)
                # Zero within-locus false alternative starts in every seed (each connected gene locus emits exactly 1 isoform!)
                by_gene = {}
                for t in txs:
                    by_gene.setdefault(t.gene_id, []).append(t)
                assert all(len(v) == 1 for v in by_gene.values()), (
                    f"False internal start/split at g={g} seed={seed}: got {[(t.gene_id, len(t.exons), round(t.abundance)) for t in txs]}"
                )
                if g <= 0.0015:
                    assert len(txs) == 1 and len(txs[0].exons) >= full - 1, (
                        f"Truncated at g={g} seed={seed}: got {[(len(t.exons), round(t.abundance)) for t in txs]} (expected 1 tx with >={full-1} exons)"
                    )


def test_v040_intron_poor_single_exon_genes_recovered():
    """Intron-poor genome with 200 single-exon genes recovers >= 98% of genes (v0.3.0 collapsed to 3.7%)."""
    rng = np.random.default_rng(11)
    with tempfile.TemporaryDirectory() as td:
        G = 600_000
        gseq = "".join(rng.choice(list("ACGT"), size=G))
        fa = os.path.join(td, "g.fa")
        open(fa, "w").write(">chr1\n" + gseq + "\n")
        pysam.faidx(fa)
        u = os.path.join(td, "u.bam")
        bam = os.path.join(td, "se.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": G}]}
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            rid = 0
            for gi in range(200):
                gs = gi * 3000 + 200
                for _ in range(120):
                    pos = gs + int(rng.integers(0, 700))
                    a = pysam.AlignedSegment()
                    a.query_name = f"r{rid}"; a.query_sequence = gseq[pos:pos+100]; a.flag = 0; a.reference_id = 0
                    a.reference_start = pos; a.mapping_quality = 60; a.cigar = [(0, 100)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 100); a.set_tag("NM", 0); out.write(a); rid += 1
        pysam.sort("-o", bam, u); os.remove(u)
        txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=4)
        assert len(txs) >= 195, f"Expected >= 195/200 single-exon genes, got {len(txs)}"


def test_v040_one_chimeric_read_does_not_collapse_loci():
    """One chimeric read spanning 400 genes splits cleanly back into 400 independent loci (never capped at 256)."""
    with tempfile.TemporaryDirectory() as td:
        G = 1_200_000
        seq = list("A" * G)
        for gi in range(400):
            base = gi * 3000 + 100
            seq[base+200:base+202] = list("GT")
            seq[base+598:base+600] = list("AG")
        fa = os.path.join(td, "g400.fa")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)
        u = os.path.join(td, "u.bam")
        bam = os.path.join(td, "c400.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": G}]}
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            for gi in range(400):
                base = gi * 3000 + 100
                for j in range(10):
                    off = j % 5
                    a = pysam.AlignedSegment()
                    a.query_name = f"g{gi}_{j}"; a.query_sequence = "A" * (300 - off); a.flag = 0; a.reference_id = 0
                    a.reference_start = base + off; a.mapping_quality = 60
                    a.cigar = [(0, 200 - off), (3, 400), (0, 100)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * (300 - off))
                    a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
            ch = pysam.AlignedSegment()
            ch.query_name = "CHIM"; ch.query_sequence = "A" * 200; ch.flag = 0; ch.reference_id = 0
            ch.reference_start = 100; ch.mapping_quality = 60
            ch.cigar = [(0, 100), (3, 399 * 3000), (0, 100)]
            ch.query_qualities = pysam.qualitystring_to_array("I" * 200)
            ch.set_tag("XS", "+"); ch.set_tag("NM", 0); out.write(ch)
        pysam.sort("-o", bam, u); os.remove(u)
        txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=4)
        assert len(txs) >= 395, f"Chimeric read collapsed loci: got {len(txs)} / 400"


def test_v040_native_cpp_10x_cross_cell_phasing_and_cell_matrix():
    """Native C++ BAM front-end carries CB cell_id into cross-cell NNLS phasing and emits a sparse cell matrix."""
    with tempfile.TemporaryDirectory() as td:
        seq = list("A" * 6000)
        for d, a_p in [(300, 1000), (700, 1000), (1800, 2100), (1800, 2600)]:
            seq[d:d+2] = list("GT"); seq[a_p-2:a_p] = list("AG")
        fa = os.path.join(td, "sc.fa")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)
        u = os.path.join(td, "u.bam")
        bam = os.path.join(td, "sc.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 6000}]}
        bases = "ACGT"
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            rid = 0
            for ci in range(20):
                cb = f"CELL{ci:04d}ACGTACGT"
                is_a = (ci < 10)
                for _ in range(25):
                    a = pysam.AlignedSegment()
                    a.query_name = f"u{rid}"; a.query_sequence = "A" * 160; a.flag = 0; a.reference_id = 0; a.mapping_quality = 60
                    if is_a:
                        a.reference_start = 220; a.cigar = [(0, 80), (3, 700), (0, 80)]
                    else:
                        a.reference_start = 620; a.cigar = [(0, 80), (3, 300), (0, 80)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 160)
                    a.set_tag("XS", "+"); a.set_tag("NM", 0); a.set_tag("CB", cb)
                    a.set_tag("UB", "".join(bases[((rid * 13 + d) >> (2 * (d % 4))) & 3] for d in range(10)))
                    out.write(a); rid += 1
                    b = pysam.AlignedSegment()
                    b.query_name = f"d{rid}"; b.query_sequence = "A" * 160; b.flag = 0; b.reference_id = 0; b.mapping_quality = 60
                    b.reference_start = 1720; b.cigar = [(0, 80), (3, 300 if is_a else 800), (0, 80)]
                    b.query_qualities = pysam.qualitystring_to_array("I" * 160)
                    b.set_tag("XS", "+"); b.set_tag("NM", 0); b.set_tag("CB", cb)
                    b.set_tag("UB", "".join(bases[((rid * 17 + d) >> (2 * (d % 4))) & 3] for d in range(10)))
                    out.write(b); rid += 1
                for off_e2 in range(1040, 1660, 60):
                    m = pysam.AlignedSegment()
                    m.query_name = f"m{rid}"; m.query_sequence = "A" * 120; m.flag = 0; m.reference_id = 0; m.mapping_quality = 60
                    m.reference_start = off_e2; m.cigar = [(0, 120)]
                    m.query_qualities = pysam.qualitystring_to_array("I" * 120)
                    m.set_tag("XS", "+"); m.set_tag("NM", 0); m.set_tag("CB", cb)
                    m.set_tag("UB", "".join(bases[((rid * 19 + d) >> (2 * (d % 4))) & 3] for d in range(10)))
                    out.write(m); rid += 1
        pysam.sort("-o", bam, u); os.remove(u)
        cm_tsv = os.path.join(td, "cell_mat.tsv")
        txs = assemble_reference(bam, os.path.join(td, "sc.gtf"), ref_fasta=fa, use_umi=True, out_cell_matrix=cm_tsv)
        assert len(txs) == 2
        assert all(t.cross_cell_phased and t.phasing_certified for t in txs)
        assert len(open(cm_tsv).readlines()) > 20


def test_v040_direct_rna_u_bases_depth_invariant_k_and_noisy_long_read_guard():
    """Direct RNA U bases assemble cleanly, k is invariant to sequencing depth, and >5%-error long reads raise ValueError."""
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as td:
        seq_u = "".join(rng.choice(list("ACGU"), size=800))
        fq_u = os.path.join(td, "u.fq")
        with open(fq_u, "w") as f:
            for i in range(200):
                st = int(rng.integers(0, 800 - 150 + 1))
                f.write(f"@r{i}\n{seq_u[st:st+150]}\n+\n{'I'*150}\n")
        res_u = assemble_denovo(fq_u, os.path.join(td, "u.fa"), threads=2, stranded="forward")
        assert res_u.n_transcripts == 1

        txs = ["".join(rng.choice(list("ACGT"), size=1000)) for _ in range(15)]
        ks = []
        for depth in (40, 160):
            fq_d = os.path.join(td, f"d{depth}.fq")
            with open(fq_d, "w") as f:
                rid = 0
                for t in txs:
                    for _ in range(depth):
                        st = int(rng.integers(0, 1000 - 150 + 1))
                        f.write(f"@r{rid}\n{t[st:st+150]}\n+\n{'I'*150}\n"); rid += 1
            ks.append(assemble_denovo(fq_d, os.path.join(td, f"d{depth}.fa"), threads=2, stranded="forward").k_used)
        assert ks[0] == ks[1], f"k drifted with depth: {ks}"

        fq_n = os.path.join(td, "noisy.fq")
        with open(fq_n, "w") as f:
            for i in range(100):
                s = list(txs[0])
                for p in range(len(s)):
                    if rng.random() < 0.10:
                        s[p] = rng.choice([b for b in "ACGT" if b != s[p]])
                f.write(f"@ont{i}\n{''.join(s)}\n+\n{'I'*len(s)}\n")
        with pytest.raises(ValueError, match="noisy long reads"):
            assemble_denovo(fq_n, os.path.join(td, "n.fa"), threads=2, stranded="forward")


def test_v040_nh_multimapper_weighting_and_guide_gtf():
    """NH>1 multi-mappers get 1/NH fractional weight, and -G guide_gtf rescues annotated 1-read splice junctions."""
    with tempfile.TemporaryDirectory() as td:
        seq = list("A" * 3000)
        seq[300:302] = list("GT"); seq[598:600] = list("AG")
        # Use a rare U12 AT-AC intron for intron 2 so unguided singleton rescue leaves it to -G annotation guidance
        seq[900:902] = list("AT"); seq[1198:1200] = list("AC")
        fa = os.path.join(td, "g.fa")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)
        guide = os.path.join(td, "guide.gtf")
        with open(guide, "w") as gf:
            gf.write('chr1\tref\texon\t101\t300\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
            gf.write('chr1\tref\texon\t601\t900\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
            gf.write('chr1\tref\texon\t1201\t1500\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')

        # 1. Guide GTF test: 3-exon gene where intron 1 has 10 reads & intron 2 has 1 annotated read -> -G rescues full 3-exon tx!
        u = os.path.join(td, "u.bam")
        bam = os.path.join(td, "g1.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 3000}]}
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            for i in range(10):
                off = i % 5
                a = pysam.AlignedSegment()
                a.query_name = f"s1_{i}"; a.query_sequence = "A" * (450 - off); a.flag = 0; a.reference_id = 0
                a.reference_start = 100 + off; a.mapping_quality = 60; a.cigar = [(0, 200 - off), (3, 300), (0, 250)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (450 - off)); a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
            a2 = pysam.AlignedSegment()
            a2.query_name = "s2_0"; a2.query_sequence = "A" * 200; a2.flag = 0; a2.reference_id = 0
            a2.reference_start = 800; a2.mapping_quality = 60; a2.cigar = [(0, 100), (3, 300), (0, 100)]
            a2.query_qualities = pysam.qualitystring_to_array("I" * 200); a2.set_tag("XS", "+"); a2.set_tag("NM", 0); out.write(a2)
            for i in range(4):
                r = pysam.AlignedSegment()
                r.query_name = f"e3_{i}"; r.query_sequence = "A" * 150; r.flag = 0; r.reference_id = 0
                r.reference_start = 1220 + i * 5; r.mapping_quality = 60; r.cigar = [(0, 150)]
                r.query_qualities = pysam.qualitystring_to_array("I" * 150); r.set_tag("XS", "+"); r.set_tag("NM", 0); out.write(r)
        pysam.sort("-o", bam, u); os.remove(u)
        txs_raw = assemble_reference(bam, os.path.join(td, "or.gtf"), ref_fasta=fa)
        txs_g = assemble_reference(bam, os.path.join(td, "og.gtf"), ref_fasta=fa, guide_gtf=guide)
        assert not any(len(t.exons) == 3 for t in txs_raw)
        assert any(len(t.exons) == 3 for t in txs_g), f"Guide GTF failed to rescue annotated intron: {txs_g}"

        # 2. NH=10 multi-mapper fractional weighting: 20 reads with NH=10 should have ~2.0 abundance (not 20.0!)
        bam_nh = os.path.join(td, "nh.bam")
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            for i in range(40):
                off = i % 5
                a = pysam.AlignedSegment()
                a.query_name = f"nh{i}"; a.query_sequence = "A" * (300 - off); a.flag = 0; a.reference_id = 0
                a.reference_start = 100 + off; a.mapping_quality = 3
                a.cigar = [(0, 200 - off), (3, 300), (0, 100)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (300 - off))
                a.set_tag("XS", "+"); a.set_tag("NM", 0); a.set_tag("NH", 10); out.write(a)
        pysam.sort("-o", bam_nh, u); os.remove(u)
        txs_nh = assemble_reference(bam_nh, os.path.join(td, "onh.gtf"), ref_fasta=fa)
        assert len(txs_nh) == 1 and 3.0 <= txs_nh[0].abundance <= 5.0, f"Expected ~4.0 abundance (40/10), got {txs_nh}"


def test_v040_partial_carpet_and_multichrom_empty_scaffold_nulls_zero_fps():
    """Local flanking background gives strictly 0 FPs on partial 45% carpet AND multi-chrom empty-scaffold 5x nulls."""
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        # 1. Partial 45% carpet at 1x, 2x, 5x on 1 Mb chrom
        G = 1_000_000
        fa = os.path.join(td, "g.fa")
        open(fa, "w").write(">chr1\n" + "".join(rng.choice(list("ACGT"), size=G)) + "\n")
        pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": G}]}
        for cov in (1, 2, 5):
            u, b = os.path.join(td, f"u{cov}.bam"), os.path.join(td, f"b{cov}.bam")
            n_r = int(450_000 * cov / 100)
            with pysam.AlignmentFile(u, "wb", header=hdr) as out:
                for i in range(n_r):
                    pos = int(rng.integers(0, 450_000 - 100))
                    a = pysam.AlignedSegment()
                    a.query_name = f"p{i}"; a.query_sequence = "A" * 100; a.flag = 0; a.reference_id = 0
                    a.reference_start = pos; a.mapping_quality = 60; a.cigar = [(0, 100)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 100); a.set_tag("NM", 0); out.write(a)
            pysam.sort("-o", b, u); os.remove(u)
            txs = assemble_reference(b, os.path.join(td, f"o{cov}.gtf"), ref_fasta=fa)
            assert len(txs) == 0, f"Partial 45% carpet cov={cov}x emitted {len(txs)} FPs!"

        # 2. Multi-chrom header (empty 20 Mb chr1 + 200 kb 5x uniform chr2)
        hdr2 = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 20_000_000}, {"SN": "chr2", "LN": 200_000}]}
        u2, b2 = os.path.join(td, "um.bam"), os.path.join(td, "bm.bam")
        with pysam.AlignmentFile(u2, "wb", header=hdr2) as out:
            for i in range(10_000):
                pos = int(rng.integers(0, 200_000 - 100))
                a = pysam.AlignedSegment()
                a.query_name = f"m{i}"; a.query_sequence = "A" * 100; a.flag = 0; a.reference_id = 1
                a.reference_start = pos; a.mapping_quality = 60; a.cigar = [(0, 100)]
                a.query_qualities = pysam.qualitystring_to_array("I" * 100); a.set_tag("NM", 0); out.write(a)
        pysam.sort("-o", b2, u2); os.remove(u2)
        txs2 = assemble_reference(b2, os.path.join(td, "om.gtf"))
        assert len(txs2) == 0, f"Multi-chrom empty-scaffold 5x null emitted {len(txs2)} FPs!"


def test_v040_unsorted_queryname_bam_and_gzipped_fasta_and_cli_flags():
    """Queryname-sorted BAM, .fa.gz reference FASTA, adjacent-N CIGAR, and CLI -G / --cell-matrix all work cleanly."""
    import gzip
    import subprocess
    import sys
    with tempfile.TemporaryDirectory() as td:
        seq = list("A" * 5000)
        seq[300:302] = list("GT"); seq[598:600] = list("AG")
        fa_gz = os.path.join(td, "ref.fa.gz")
        with gzip.open(fa_gz, "wt") as gz:
            gz.write(">chr1\n" + "".join(seq) + "\n>chr2\n" + "".join(seq) + "\n")
        guide = os.path.join(td, "guide.gtf")
        with open(guide, "w") as gf:
            gf.write('chr1\tref\texon\t101\t300\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
            gf.write('chr1\tref\texon\t601\t900\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
        hdr = {"HD": {"VN": "1.6", "SO": "queryname"}, "SQ": [{"SN": "chr1", "LN": 5000}, {"SN": "chr2", "LN": 5000}]}
        qbam = os.path.join(td, "qname.bam")
        with pysam.AlignmentFile(qbam, "wb", header=hdr) as out:
            for i in range(20):
                for cid in (1, 0):  # intentionally unsorted chrom order!
                    off = i % 5
                    a = pysam.AlignedSegment()
                    a.query_name = f"q{i:03d}_{cid}"; a.query_sequence = "A" * (300 - off); a.flag = 0; a.reference_id = cid
                    a.reference_start = 100 + off; a.mapping_quality = 60
                    a.cigar = [(0, 200 - off), (3, 150), (3, 150), (0, 100)] if i == 0 else [(0, 200 - off), (3, 300), (0, 100)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * (300 - off))
                    a.set_tag("XS", "+"); a.set_tag("NM", 0); a.set_tag("CB", "CELL0001")
                    out.write(a)
        ogtf = os.path.join(td, "out.gtf")
        ofa = os.path.join(td, "out.fa")
        ocm = os.path.join(td, "cells.tsv")
        proc = subprocess.run(
            [sys.executable, "-m", "weft.cli", "assemble", "--bam", qbam, "--ref", fa_gz,
             "-G", guide, "--out-fasta", ofa, "--cell-matrix", ocm, "-o", ogtf],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
        assert os.path.getsize(ofa) > 100, "Gzipped FASTA produced empty --out-fasta!"
        assert len(open(ocm).readlines()) >= 3, "Missing cell-matrix rows!"
        txs = assemble_reference(qbam, ogtf, ref_fasta=fa_gz)
        assert len(txs) == 2 and {t.chrom for t in txs} == {"chr1", "chr2"}


def test_v040_unique_ids_after_chimera_split_1200_genes_and_single_exon_parity():
    """1,200 genes + chimeric read yields strictly unique transcript_ids (0 collisions), and single-exon C++/Py parity holds."""
    # 1. Single-exon phi_bg=0.10 C++ vs Python parity check
    d = SegmentDAG(n_nodes=1, lengths=np.array([500.0]), edges={0: []}, in_edges={0: []},
                   start_nodes={0}, end_nodes={0}, n_loci_genome=100, locus_len_bp=500.0,
                   bg_density_per_bp=0.01, eps_hat=0.005, phi_disp=0.05)
    ms = [MEU(path=(0,), weight=35.0)]
    sc, sp = solve_locus_cpp(d, ms), solve_locus_python(d, ms)
    assert sc.paths == sp.paths and abs(sc.delta_mdl - sp.delta_mdl) < 1e-4

    # 2. 1,200 genes + chimeric read -> 1,200 strictly unique transcript_ids!
    with tempfile.TemporaryDirectory() as td:
        G = 3_600_000
        seq = list("A" * G)
        for gi in range(1200):
            base = gi * 3000 + 100
            seq[base+200:base+202] = list("GT"); seq[base+598:base+600] = list("AG")
        fa = os.path.join(td, "g1200.fa")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)
        u, bam = os.path.join(td, "u.bam"), os.path.join(td, "b.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": G}]}
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            for gi in range(1200):
                base = gi * 3000 + 100
                for j in range(6):
                    off = j % 3
                    a = pysam.AlignedSegment()
                    a.query_name = f"g{gi}_{j}"; a.query_sequence = "A" * (300 - off); a.flag = 0; a.reference_id = 0
                    a.reference_start = base + off; a.mapping_quality = 60
                    a.cigar = [(0, 200 - off), (3, 400), (0, 100)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * (300 - off))
                    a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
            ch = pysam.AlignedSegment()
            ch.query_name = "CHIM"; ch.query_sequence = "A" * 200; ch.flag = 0; ch.reference_id = 0
            ch.reference_start = 100; ch.mapping_quality = 60; ch.cigar = [(0, 100), (3, 3000), (0, 100)]
            ch.query_qualities = pysam.qualitystring_to_array("I" * 200); ch.set_tag("XS", "+"); ch.set_tag("NM", 0); out.write(ch)
        pysam.sort("-o", bam, u); os.remove(u)
        txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=4)
        assert len(txs) == 1200
        assert len({t.transcript_id for t in txs}) == 1200


def test_v050_validated_bundle_singleton_admission_and_isolation():
    """Uncontradicted canonical 1-read intron inside a validated spliced locus is rescued; isolated 1-read locus is rejected."""
    with tempfile.TemporaryDirectory() as td:
        seq = list("A" * 3000)
        seq[300:302] = list("GT"); seq[598:600] = list("AG")
        seq[900:902] = list("GT"); seq[1198:1200] = list("AG")
        fa = os.path.join(td, "g.fa")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 3000}]}
        u = os.path.join(td, "u.bam"); b1 = os.path.join(td, "b1.bam")
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            for i in range(10):
                off = i % 5
                a = pysam.AlignedSegment()
                a.query_name = f"s1_{i}"; a.query_sequence = "A" * (450 - off); a.flag = 0; a.reference_id = 0
                a.reference_start = 100 + off; a.mapping_quality = 60; a.cigar = [(0, 200 - off), (3, 300), (0, 250)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (450 - off)); a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
            a2 = pysam.AlignedSegment()
            a2.query_name = "s2_0"; a2.query_sequence = "A" * 200; a2.flag = 0; a2.reference_id = 0
            a2.reference_start = 800; a2.mapping_quality = 60; a2.cigar = [(0, 100), (3, 300), (0, 100)]
            a2.query_qualities = pysam.qualitystring_to_array("I" * 200); a2.set_tag("XS", "+"); a2.set_tag("NM", 0); out.write(a2)
            for i in range(4):
                r = pysam.AlignedSegment()
                r.query_name = f"e3_{i}"; r.query_sequence = "A" * 150; r.flag = 0; r.reference_id = 0
                r.reference_start = 1220 + i * 5; r.mapping_quality = 60; r.cigar = [(0, 150)]
                r.query_qualities = pysam.qualitystring_to_array("I" * 150); r.set_tag("XS", "+"); r.set_tag("NM", 0); out.write(r)
        pysam.sort("-o", b1, u); os.remove(u)
        txs1 = assemble_reference(b1, os.path.join(td, "o1.gtf"), ref_fasta=fa)
        assert any(len(t.exons) == 3 for t in txs1), f"Expected 3-exon rescued transcript, got {txs1}"

        b2 = os.path.join(td, "b2.bam")
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            a2 = pysam.AlignedSegment()
            a2.query_name = "iso"; a2.query_sequence = "A" * 200; a2.flag = 0; a2.reference_id = 0
            a2.reference_start = 800; a2.mapping_quality = 60; a2.cigar = [(0, 100), (3, 300), (0, 100)]
            a2.query_qualities = pysam.qualitystring_to_array("I" * 200); a2.set_tag("XS", "+"); a2.set_tag("NM", 0); out.write(a2)
        pysam.sort("-o", b2, u); os.remove(u)
        assert assemble_reference(b2, os.path.join(td, "o2.gtf"), ref_fasta=fa) == []


def test_v050_oneoff_gtag_targeted_null_zero_fps():
    """One-off GT-AG-targeted splice-gap nulls (1x and 5x depth, 2% gap rate) emit strictly 0 false transcripts."""
    rng = np.random.default_rng(202605)
    with tempfile.TemporaryDirectory() as td:
        G = 100_000
        seq = "".join(rng.choice(list("ACGT"), size=G))
        gts = [i for i in range(200, G - 1000) if seq[i:i + 2] == "GT"]
        ags = {i for i in range(300, G - 200) if seq[i - 2:i] == "AG"}
        pairs = []
        for g in gts:
            for d in range(80, 500):
                if (g + d) in ags:
                    pairs.append((g, g + d)); break
        rng.shuffle(pairs)
        fa = os.path.join(td, "n.fa"); open(fa, "w").write(">chrN\n" + seq + "\n"); pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrN", "LN": G}]}
        for depth in (1.0, 5.0):
            u = os.path.join(td, "u.bam"); bam = os.path.join(td, "b.bam")
            pi = 0
            with pysam.AlignmentFile(u, "wb", header=hdr) as out:
                for i in range(int(depth * G / 100)):
                    a = pysam.AlignedSegment()
                    a.query_name = f"r{i}"; a.flag = 0; a.reference_id = 0; a.mapping_quality = 60
                    if rng.random() < 0.02 and pi < len(pairs):
                        gs, ge = pairs[pi]; pi += 1
                        a.reference_start = gs - 50; a.cigar = [(0, 50), (3, ge - gs), (0, 50)]
                        a.query_sequence = seq[gs - 50:gs] + seq[ge:ge + 50]; a.set_tag("XS", "+")
                    else:
                        st = int(rng.integers(0, G - 100))
                        a.reference_start = st; a.cigar = [(0, 100)]; a.query_sequence = seq[st:st + 100]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 100); a.set_tag("NM", 0); out.write(a)
            pysam.sort("-o", bam, u); os.remove(u)
            txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=2)
            assert len(txs) == 0, f"GT-AG null depth={depth}x emitted {len(txs)} FPs"


def test_v050_sparse_cross_cell_poisson_phasing_u2_and_null4():
    """Joint Poisson-Multinomial EM phases a 2x2 bridge at U=2 UMIs/side (Uniform p_i, 200 cells) and abstains on null4."""
    rng = np.random.default_rng(77)
    with tempfile.TemporaryDirectory() as td:
        seq = list("A" * 4000)
        for d, a in [(300, 1000), (700, 1000), (2000, 2300), (2000, 2800)]:
            seq[d:d + 2] = list("GT"); seq[a - 2:a] = list("AG")
        fa = os.path.join(td, "b.fa"); open(fa, "w").write(">chr1\n" + "".join(seq) + "\n"); pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 4000}]}
        bases = "ACGT"
        for is_null in (False, True):
            u = os.path.join(td, "u.bam"); bam = os.path.join(td, "b.bam")
            with pysam.AlignmentFile(u, "wb", header=hdr) as out:
                rid = 0
                for ci in range(200):
                    cb = f"C{ci:06d}ACGTAC"
                    p1 = rng.uniform(0.0, 1.0)
                    for _ in range(2):
                        is_a = rng.random() < p1
                        a = pysam.AlignedSegment()
                        a.query_name = f"u{rid}"; a.query_sequence = "A" * 160; a.flag = 0; a.reference_id = 0; a.mapping_quality = 60
                        a.reference_start = 220 if is_a else 620; a.cigar = [(0, 80), (3, 700 if is_a else 300), (0, 80)]
                        a.query_qualities = pysam.qualitystring_to_array("I" * 160)
                        a.set_tag("XS", "+"); a.set_tag("NM", 0); a.set_tag("CB", cb)
                        a.set_tag("UB", "".join(bases[(rid >> (2 * d)) & 3] for d in range(12))); out.write(a); rid += 1
                        is_sa = (rng.random() < 0.5) if is_null else (rng.random() < p1)
                        b = pysam.AlignedSegment()
                        b.query_name = f"d{rid}"; b.query_sequence = "A" * 160; b.flag = 0; b.reference_id = 0; b.mapping_quality = 60
                        b.reference_start = 1920; b.cigar = [(0, 80), (3, 300 if is_sa else 800), (0, 80)]
                        b.query_qualities = pysam.qualitystring_to_array("I" * 160)
                        b.set_tag("XS", "+"); b.set_tag("NM", 0); b.set_tag("CB", cb)
                        b.set_tag("UB", "".join(bases[(rid >> (2 * d)) & 3] for d in range(12))); out.write(b); rid += 1
                for off in range(1050, 1900, 60):
                    for k in range(3):
                        m = pysam.AlignedSegment()
                        m.query_name = f"m{rid}"; m.query_sequence = "A" * 120; m.flag = 0; m.reference_id = 0; m.mapping_quality = 60
                        m.reference_start = off + k; m.cigar = [(0, 120)]
                        m.query_qualities = pysam.qualitystring_to_array("I" * 120)
                        m.set_tag("XS", "+"); m.set_tag("NM", 0); out.write(m); rid += 1
            pysam.sort("-o", bam, u); os.remove(u)
            txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa, use_umi=True, threads=2)
            if is_null:
                assert not any(t.cross_cell_phased for t in txs), "Falsely phased independent 4-isoform null!"
            else:
                assert any(t.cross_cell_phased for t in txs), "Failed to phase U=2 bridge!"
                chains = {tuple((t.exons[i][1], t.exons[i + 1][0]) for i in range(len(t.exons) - 1)) for t in txs}
                assert chains == {((300, 1001), (2000, 2301)), ((700, 1001), (2000, 2801))}


def test_v050_mapq0_ambiguous_multimapper_suppressed():
    """MAPQ=0 ambiguous alignments (without NH tag) receive 0 Phred mapping weight."""
    with tempfile.TemporaryDirectory() as td:
        seq = list("A" * 2000)
        seq[300:302] = list("GT"); seq[598:600] = list("AG")
        fa = os.path.join(td, "g.fa"); open(fa, "w").write(">chr1\n" + "".join(seq) + "\n"); pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 2000}]}
        u = os.path.join(td, "u.bam"); bam = os.path.join(td, "mq0.bam")
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            for i in range(30):
                a = pysam.AlignedSegment()
                a.query_name = f"r{i}"; a.query_sequence = "A" * 200; a.flag = 0; a.reference_id = 0
                a.reference_start = 200; a.mapping_quality = 0; a.cigar = [(0, 100), (3, 300), (0, 100)]
                a.query_qualities = pysam.qualitystring_to_array("I" * 200)
                a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
        pysam.sort("-o", bam, u); os.remove(u)
        assert assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa) == []


def test_v050_singleton_admission_planted_gene_in_gtag_null():
    """Planting a real 2-exon gene inside a 2% one-off GT-AG null (1x and 5x) produces 0 false spliced transcripts."""
    rng = np.random.default_rng(1001)
    with tempfile.TemporaryDirectory() as td:
        G = 100_000
        seq = list(rng.choice(list("ACGT"), size=G))
        seq[50300:50302] = list("GT"); seq[50798:50800] = list("AG")
        seq_s = "".join(seq)
        gts = [i for i in range(200, G - 1000) if not (49000 < i < 52000) and seq_s[i:i + 2] == "GT"]
        ags = {i for i in range(300, G - 200) if seq_s[i - 2:i] == "AG"}
        pairs = []
        for g in gts:
            for d in range(80, 500):
                if (g + d) in ags:
                    pairs.append((g, g + d)); break
        rng.shuffle(pairs)
        fa = os.path.join(td, "n.fa"); open(fa, "w").write(">chrN\n" + seq_s + "\n"); pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrN", "LN": G}]}
        for depth in (1.0, 5.0):
            u = os.path.join(td, "u.bam"); bam = os.path.join(td, "b.bam")
            pi = 0
            with pysam.AlignmentFile(u, "wb", header=hdr) as out:
                for i in range(int(depth * G / 100)):
                    a = pysam.AlignedSegment()
                    a.query_name = f"r{i}"; a.flag = 0; a.reference_id = 0; a.mapping_quality = 60
                    if rng.random() < 0.02 and pi < len(pairs):
                        gs, ge = pairs[pi]; pi += 1
                        a.reference_start = gs - 50; a.cigar = [(0, 50), (3, ge - gs), (0, 50)]
                        a.query_sequence = seq_s[gs - 50:gs] + seq_s[ge:ge + 50]; a.set_tag("XS", "+")
                    else:
                        st = int(rng.integers(0, G - 100))
                        a.reference_start = st; a.cigar = [(0, 100)]; a.query_sequence = seq_s[st:st + 100]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 100); a.set_tag("NM", 0); out.write(a)
                for i in range(12):
                    off = (i % 6) * 10
                    a = pysam.AlignedSegment()
                    a.query_name = f"g{i}"; a.flag = 0; a.reference_id = 0; a.mapping_quality = 60
                    a.reference_start = 50100 + off; a.cigar = [(0, 200 - off), (3, 500), (0, 200)]
                    a.query_sequence = "A" * (400 - off); a.query_qualities = pysam.qualitystring_to_array("I" * (400 - off))
                    a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
            pysam.sort("-o", bam, u); os.remove(u)
            txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=2)
            fp_spliced = [t for t in txs if len(t.exons) > 1 and tuple((t.exons[i][1], t.exons[i + 1][0]) for i in range(len(t.exons) - 1)) != ((50300, 50801),)]
            assert len(fp_spliced) == 0, f"Planted-gene GT-AG null depth={depth}x emitted {len(fp_spliced)} false spliced txs"


def test_v050_depth_heterogeneous_cross_cell_null_calibrated():
    """Depth-heterogeneous independent null (Pareto depth, independent p,q ~ U(0,1), 200 cells) stays calibrated (<= 2/40)."""
    bases = "ACGT"
    fp = 0
    with tempfile.TemporaryDirectory() as td:
        seq = list("A" * 4000)
        for d, a in [(300, 1000), (700, 1000), (2000, 2300), (2000, 2800)]:
            seq[d:d + 2] = list("GT"); seq[a - 2:a] = list("AG")
        fa = os.path.join(td, "b.fa"); open(fa, "w").write(">chr1\n" + "".join(seq) + "\n"); pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 4000}]}
        for seed in range(40):
            rng = np.random.default_rng(9000 + seed)
            u = os.path.join(td, "u.bam"); bam = os.path.join(td, "b.bam")
            with pysam.AlignmentFile(u, "wb", header=hdr) as out:
                rid = 0
                for ci in range(200):
                    cb = f"C{ci:06d}ACGTAC"
                    dep = min(1 + int(rng.pareto(1.2) * 2), 60)
                    p = rng.uniform(); q = rng.uniform()
                    for _ in range(dep):
                        is_a = rng.random() < p
                        a = pysam.AlignedSegment()
                        a.query_name = f"u{rid}"; a.query_sequence = "A" * 160; a.flag = 0; a.reference_id = 0; a.mapping_quality = 60
                        a.reference_start = 220 if is_a else 620; a.cigar = [(0, 80), (3, 700 if is_a else 300), (0, 80)]
                        a.query_qualities = pysam.qualitystring_to_array("I" * 160)
                        a.set_tag("XS", "+"); a.set_tag("NM", 0); a.set_tag("CB", cb)
                        a.set_tag("UB", "".join(bases[(rid >> (2 * d2)) & 3] for d2 in range(12))); out.write(a); rid += 1
                    for _ in range(dep):
                        is_sa = rng.random() < q
                        b = pysam.AlignedSegment()
                        b.query_name = f"d{rid}"; b.query_sequence = "A" * 160; b.flag = 0; b.reference_id = 0; b.mapping_quality = 60
                        b.reference_start = 1920; b.cigar = [(0, 80), (3, 300 if is_sa else 800), (0, 80)]
                        b.query_qualities = pysam.qualitystring_to_array("I" * 160)
                        b.set_tag("XS", "+"); b.set_tag("NM", 0); b.set_tag("CB", cb)
                        b.set_tag("UB", "".join(bases[(rid >> (2 * d2)) & 3] for d2 in range(12))); out.write(b); rid += 1
                for off in range(1050, 1900, 60):
                    for k in range(3):
                        m = pysam.AlignedSegment()
                        m.query_name = f"m{rid}"; m.query_sequence = "A" * 120; m.flag = 0; m.reference_id = 0; m.mapping_quality = 60
                        m.reference_start = off + k; m.cigar = [(0, 120)]
                        m.query_qualities = pysam.qualitystring_to_array("I" * 120)
                        m.set_tag("XS", "+"); m.set_tag("NM", 0); out.write(m); rid += 1
            pysam.sort("-o", bam, u); os.remove(u)
            txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa, use_umi=True, threads=2)
            if any(t.cross_cell_phased for t in txs):
                fp += 1
    assert fp <= 2, f"Depth-heterogeneous independent null falsely phased {fp}/40 (expected <= 2)"


def test_v050_low_cov_zero_repeat_hifi_not_refused():
    """200 error-free 1.5-kb reads seen once each (0 repeated k-mers) are never falsely refused as noisy."""
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "hifi.fq")
        with open(fq, "w") as f:
            for i in range(200):
                s = "".join(rng.choice(list("ACGT"), size=1500))
                f.write(f"@r{i}\n{s}\n+\n{'I' * 1500}\n")
        res = assemble_denovo(fq, os.path.join(td, "o.fa"), threads=2, stranded="forward")
        assert res.n_transcripts == 0


def test_multi_bam_discordant_sq_contig_order_matches_aligned_headers():
    """Valid coordinate-sorted multi-BAM inputs with discordant @SQ contig orders (including paired-end
    RNEXT and a partial dictionary with an extra contig) must assemble identically to aligned headers."""
    def write_sorted_bam(path, sq_order, specs):
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": c, "LN": 5000} for c in sq_order]}
        tid_of = {c: i for i, c in enumerate(sq_order)}
        recs = []
        for chrom, prefix, paired, n_reads in specs:
            tid = tid_of[chrom]
            for i in range(n_reads):
                off = i % 5
                if paired:
                    r1 = pysam.AlignedSegment()
                    r1.query_name = f"{prefix}_{chrom}_{i}"
                    r1.query_sequence = "A" * (200 - off)
                    r1.flag = 0x1 | 0x2 | 0x20 | 0x40
                    r1.reference_id = tid
                    r1.reference_start = 200 + off
                    r1.mapping_quality = 60
                    r1.cigar = [(0, 100 - off), (3, 300), (0, 100)]
                    r1.next_reference_id = tid
                    r1.next_reference_start = 620 + off
                    r1.template_length = 620
                    r1.query_qualities = pysam.qualitystring_to_array("I" * (200 - off))
                    r1.set_tag("XS", "+")
                    recs.append(r1)

                    r2 = pysam.AlignedSegment()
                    r2.query_name = f"{prefix}_{chrom}_{i}"
                    r2.query_sequence = "A" * 200
                    r2.flag = 0x1 | 0x2 | 0x10 | 0x80
                    r2.reference_id = tid
                    r2.reference_start = 620 + off
                    r2.mapping_quality = 60
                    r2.cigar = [(0, 100), (3, 250), (0, 100)]
                    r2.next_reference_id = tid
                    r2.next_reference_start = 200 + off
                    r2.template_length = -620
                    r2.query_qualities = pysam.qualitystring_to_array("I" * 200)
                    r2.set_tag("XS", "+")
                    recs.append(r2)
                else:
                    a = pysam.AlignedSegment()
                    a.query_name = f"{prefix}_{chrom}_{i}"
                    a.query_sequence = "A" * (420 - off)
                    a.flag = 0
                    a.reference_id = tid
                    a.reference_start = 200 + off
                    a.mapping_quality = 60
                    a.cigar = [(0, 100 - off), (3, 300), (0, 220), (3, 250), (0, 100)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * (420 - off))
                    a.set_tag("XS", "+")
                    recs.append(a)
        # Include an unmapped record (reference_id == -1, next_reference_id == -1) to verify -1 preservation
        unm = pysam.AlignedSegment()
        unm.query_name = "unmapped_rec"
        unm.query_sequence = "A" * 100
        unm.flag = 0x4
        unm.reference_id = -1
        unm.reference_start = -1
        unm.next_reference_id = -1
        unm.next_reference_start = -1
        unm.query_qualities = pysam.qualitystring_to_array("I" * 100)
        recs.sort(key=lambda r: (r.reference_id, r.reference_start))
        recs.append(unm)
        with pysam.AlignmentFile(path, "wb", header=hdr) as fout:
            for r in recs:
                fout.write(r)

    with tempfile.TemporaryDirectory() as td:
        bam_a = os.path.join(td, "a.bam")
        bam_b_aligned = os.path.join(td, "b_aligned.bam")
        bam_b_discord = os.path.join(td, "b_discord.bam")
        specs_a = [("chr1", "peA", True, 12), ("chr2", "peA", True, 12)]
        specs_b = [("chr1", "lrB", False, 10), ("chr2", "lrB", False, 10), ("chr3", "peB", True, 12)]
        write_sorted_bam(bam_a, ["chr1", "chr2"], specs_a)
        write_sorted_bam(bam_b_aligned, ["chr1", "chr2", "chr3"], specs_b)
        write_sorted_bam(bam_b_discord, ["chr3", "chr2", "chr1"], specs_b)

        def summarize(txs):
            return sorted(
                (t.chrom, t.strand, tuple(t.exons), round(t.abundance, 4), round(t.tpm, 2))
                for t in txs
            )

        tx_aligned = assemble_reference([bam_a, bam_b_aligned], os.path.join(td, "aligned.gtf"), threads=2)
        tx_discord = assemble_reference([bam_a, bam_b_discord], os.path.join(td, "discord.gtf"), threads=2)
        tx_swapped = assemble_reference([bam_b_discord, bam_a], os.path.join(td, "swapped.gtf"), threads=2)
        assert {t.chrom for t in tx_aligned} == {"chr1", "chr2", "chr3"}
        assert summarize(tx_discord) == summarize(tx_aligned)
        assert summarize(tx_swapped) == summarize(tx_aligned)
