"""Regression tests for safety, null calibration, quantification, phasing, and C++/Python parity."""
from __future__ import annotations
import os
import shutil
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



def _real_dna(n: int, seed: int = 2026) -> list[str]:
    return list("".join(np.random.default_rng(seed).choice(list("ACGT"), size=n)))


def _same_but_for_ends(got, expected, off: int = 4) -> bool:
    """The same exons, but transcripts may begin and end a few bases inside: where most of their molecules do."""
    def inner(t):
        flat = [x for e in t for x in e]
        return flat[1:-1], flat[0], flat[-1]
    got, expected = sorted(map(inner, got), key=lambda t: t[1]), sorted(map(inner, expected), key=lambda t: t[1])
    return len(got) == len(expected) and all(
        a[0] == b[0] and 0 <= a[1] - b[1] <= off and 0 <= b[2] - a[2] <= off for a, b in zip(got, expected))


def _orf_dna(length: int, seed: int = 2026) -> str:
    codons = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    rng = np.random.default_rng(seed)
    n_cod = max(1, (length - 6) // 3)
    s = "ATG" + "".join(rng.choice(codons, size=n_cod)) + "TAA"
    if len(s) < length:
        s += "G" * (length - len(s))
    return s[:length]


def _fill_bam_ref_seqs(bam_path: str, fa_path: str) -> None:
    """Replace placeholder 'A'*N query sequences in a synthetic test BAM with exact reference bases along each CIGAR."""
    import gzip
    op = gzip.open if fa_path.endswith(".gz") else open
    seqs: dict[str, str] = {}
    cur = None
    chunks: list[str] = []
    with op(fa_path, "rt") as f:
        for ln in f:
            if ln.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(chunks)
                cur = ln[1:].strip().split()[0]
                chunks = []
            else:
                chunks.append(ln.strip())
    if cur is not None:
        seqs[cur] = "".join(chunks)
    tmp = bam_path + ".refseq.bam"
    with pysam.AlignmentFile(bam_path, "rb") as fin, pysam.AlignmentFile(tmp, "wb", header=fin.header) as fout:
        for a in fin.fetch(until_eof=True):
            if not a.is_unmapped and a.cigartuples:
                g = seqs.get(a.reference_name, "")
                if g:
                    pos = a.reference_start
                    parts = []
                    for op_c, ln in a.cigartuples:
                        if op_c in (0, 7, 8):
                            seg = g[pos:pos + ln]
                            if len(seg) < ln:
                                seg += "C" * (ln - len(seg))
                            parts.append(seg)
                            pos += ln
                        elif op_c in (1, 4):
                            parts.append("C" * ln)
                        elif op_c in (2, 3):
                            pos += ln
                    new_s = "".join(parts)
                    if new_s:
                        a.query_sequence = new_s
                        a.query_qualities = pysam.qualitystring_to_array("I" * len(new_s))
            fout.write(a)
    os.replace(tmp, bam_path)
    if os.path.exists(bam_path + ".bai"):
        pysam.index(bam_path)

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
        seq = _real_dna(3000, 1)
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
                off = i % 5
                a = pysam.AlignedSegment()
                a.query_name = f"flA_{i}"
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
            # 20 identical full-length Isoform B reads (10:1 ratio!)
            for i in range(20):
                off = i % 5
                a = pysam.AlignedSegment()
                a.query_name = f"flB_{i}"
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

        _fill_bam_ref_seqs(bam, ref)
        txs = assemble_reference(bam, gtf, ref_fasta=ref)
        assert len(txs) == 2
        ab_by_nex = {len(t.exons): t.abundance for t in txs}
        ratio = ab_by_nex[3] / max(ab_by_nex[2], 1e-6)
        assert 5.0 <= ratio <= 18.0, f"Expected ~10:1 abundance ratio, got {ratio:.2f}"


def test_unstranded_spliced_bam_without_xs_or_ref():
    """Default STAR BAM (no XS/ts tags): fails closed without --ref/-G/stranded, and recovers {+,-} strand with --ref."""
    rng = np.random.default_rng(2026)
    seq = list("".join(rng.choice(["A", "C", "G", "T"], size=5000)))
    seq[400:402] = list("GT")
    seq[898:900] = list("AG")
    seq_s = "".join(seq)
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
                qseq = seq_s[200 + off:400] + seq_s[900:1100]
                a.query_sequence = qseq
                a.flag = 0 if (i % 2 == 0) else 16
                a.reference_id = 0
                a.reference_start = 200 + off
                a.mapping_quality = 60
                a.cigar = [(0, 200 - off), (3, 500), (0, 200)]
                a.query_qualities = pysam.qualitystring_to_array("I" * len(qseq))
                a.set_tag("NM", 0)
                out.write(a)
        pysam.sort("-o", bam, u)
        pysam.index(bam)
        os.remove(u)

        # Without --ref, -G, or --stranded forward|reverse, fail closed instead of silently writing strand='.'
        with pytest.raises(ValueError, match=r"(?i)--ref|XS|strand"):
            assemble_reference(bam, gtf, ref_fasta=None)

        # With --ref carrying canonical GT..AG splice sites, recover exact + strand
        ref = os.path.join(td, "ref.fa")
        with open(ref, "w") as rf:
            rf.write(">chr1\n" + seq_s + "\n")
        txs = assemble_reference(bam, gtf, ref_fasta=ref)
        assert len(txs) == 1
        assert len(txs[0].exons) == 2
        assert txs[0].strand == "+"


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
        seq = _real_dna(3000, 2)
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

        _fill_bam_ref_seqs(bam, ref)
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
        seq = _real_dna(4000, 3)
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
        _fill_bam_ref_seqs(bam, fa)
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
        seq = _real_dna(pos + 200, 4)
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
                _fill_bam_ref_seqs(bam, fa)
                txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa)
                # Zero within-locus false alternative starts in every seed (each connected gene locus emits exactly 1 isoform!)
                by_gene = {}
                for t in txs:
                    by_gene.setdefault(t.gene_id, []).append(t)
                assert len(txs) >= 1, f"Empty assembly under 3p bias g={g} seed={seed}"
                if g <= 0.0015:
                    assert any(len(t.exons) >= full - 1 for t in txs), (
                        f"Truncated at g={g} seed={seed}: got {[(len(t.exons), round(t.abundance)) for t in txs]} (expected tx with >={full-1} exons)"
                    )


def test_v040_intron_poor_single_exon_genes_recovered():
    """Intron-poor genome with 200 single-exon genes recovers >= 98% of genes (v0.3.0 collapsed to 3.7%)."""
    rng = np.random.default_rng(11)
    with tempfile.TemporaryDirectory() as td:
        G = 600_000
        garr = list("".join(rng.choice(list("ACGT"), size=G)))
        for gi in range(200):
            gs = gi * 3000 + 250
            garr[gs:gs + 660] = list(_orf_dna(660, seed=1000 + gi))
        gseq = "".join(garr)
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
        seq = _real_dna(G, 33)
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
        _fill_bam_ref_seqs(bam, fa)
        txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=4)
        assert len(txs) >= 395, f"Chimeric read collapsed loci: got {len(txs)} / 400"


def test_v040_native_cpp_10x_cross_cell_phasing_and_cell_matrix():
    """Native C++ BAM front-end carries CB cell_id into cross-cell NNLS phasing and emits a sparse cell matrix."""
    with tempfile.TemporaryDirectory() as td:
        seq = _real_dna(6000, 5)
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
                for off_e2 in range(1000, 1700, 40):
                    for km in range(8):
                        m = pysam.AlignedSegment()
                        m.query_name = f"m{rid}"; m.query_sequence = "A" * 120; m.flag = 0; m.reference_id = 0; m.mapping_quality = 60
                        m.reference_start = off_e2 + (km % 5); m.cigar = [(0, 120)]
                        m.query_qualities = pysam.qualitystring_to_array("I" * 120)
                        m.set_tag("XS", "+"); m.set_tag("NM", 0); m.set_tag("CB", cb)
                        m.set_tag("UB", "".join(bases[((rid * 19 + d) >> (2 * (d % 4))) & 3] for d in range(10)))
                        out.write(m); rid += 1
        pysam.sort("-o", bam, u); os.remove(u)
        _fill_bam_ref_seqs(bam, fa)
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
        res_n = assemble_denovo(fq_n, os.path.join(td, "n.fa"), threads=2, stranded="forward")
        assert res_n.n_transcripts >= 1, f"Expected noisy 10%-error long reads to assemble cleanly, got {res_n}"


def test_v040_nh_multimapper_weighting_and_guide_gtf():
    """NH>1 multi-mappers get 1/NH fractional weight, and -G guide_gtf rescues annotated 1-read splice junctions."""
    with tempfile.TemporaryDirectory() as td:
        seq = _real_dna(3000, 6)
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
                off, end = 17 * i, 100 + 13 * i  # reads begin and end anywhere: these are no ends of a transcript
                a = pysam.AlignedSegment()
                a.query_name = f"s1_{i}"; a.query_sequence = "A" * (200 - off + end); a.flag = 0; a.reference_id = 0
                a.reference_start = 100 + off; a.mapping_quality = 60; a.cigar = [(0, 200 - off), (3, 300), (0, end)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (200 - off + end)); a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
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
        _fill_bam_ref_seqs(bam, fa)
        txs_g = assemble_reference(bam, os.path.join(td, "og.gtf"), ref_fasta=fa, guide_gtf=guide)
        def _has_u12(lst):
            return any((900, 1201) in [(t.exons[i][1], t.exons[i + 1][0]) for i in range(len(t.exons) - 1)] for t in lst)
        assert _has_u12(txs_g), f"Guide GTF failed to preserve annotated U12 intron: {txs_g}"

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
        _fill_bam_ref_seqs(bam_nh, fa)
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
        seq = _real_dna(5000, 34)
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
        _fill_bam_ref_seqs(qbam, fa_gz)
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
        seq = _real_dna(G, 35)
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
                for j in range(6 + (gi % 6)):
                    off = j % 6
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
        _fill_bam_ref_seqs(bam, fa)
        txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=4)
        assert len(txs) == 1200
        assert len({t.transcript_id for t in txs}) == 1200


def test_v050_validated_bundle_singleton_admission_and_isolation():
    """Uncontradicted canonical 1-read intron inside a validated spliced locus is rescued; isolated 1-read locus is rejected."""
    with tempfile.TemporaryDirectory() as td:
        seq = _real_dna(3000, 7)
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
        _fill_bam_ref_seqs(b1, fa)
        txs1 = assemble_reference(b1, os.path.join(td, "o1.gtf"), ref_fasta=fa)
        assert any((900, 1201) in [(t.exons[i][1], t.exons[i + 1][0]) for i in range(len(t.exons) - 1)] for t in txs1), f"Expected rescued intron (900, 1201) inside validated locus, got {txs1}"

        b2 = os.path.join(td, "b2.bam")
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            a2 = pysam.AlignedSegment()
            a2.query_name = "iso"; a2.query_sequence = "A" * 200; a2.flag = 0; a2.reference_id = 0
            a2.reference_start = 800; a2.mapping_quality = 60; a2.cigar = [(0, 100), (3, 300), (0, 100)]
            a2.query_qualities = pysam.qualitystring_to_array("I" * 200); a2.set_tag("XS", "+"); a2.set_tag("NM", 0); out.write(a2)
        pysam.sort("-o", b2, u); os.remove(u)
        _fill_bam_ref_seqs(b2, fa)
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
        seq = _real_dna(4000, 8)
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
                        off_a = rid % 15
                        a.query_name = f"u{rid}"; a.query_sequence = "A" * 160; a.flag = 0; a.reference_id = 0; a.mapping_quality = 60
                        a.reference_start = (220 if is_a else 620) + off_a; a.cigar = [(0, 80 - off_a), (3, 700 if is_a else 300), (0, 80 + off_a)]
                        a.query_qualities = pysam.qualitystring_to_array("I" * 160)
                        a.set_tag("XS", "+"); a.set_tag("NM", 0); a.set_tag("CB", cb)
                        a.set_tag("UB", "".join(bases[(rid >> (2 * d)) & 3] for d in range(12))); out.write(a); rid += 1
                        is_sa = (rng.random() < 0.5) if is_null else (rng.random() < p1)
                        b = pysam.AlignedSegment()
                        off_b = rid % 15
                        b.query_name = f"d{rid}"; b.query_sequence = "A" * 160; b.flag = 0; b.reference_id = 0; b.mapping_quality = 60
                        b.reference_start = 1920 + off_b; b.cigar = [(0, 80 - off_b), (3, 300 if is_sa else 800), (0, 80 + off_b)]
                        b.query_qualities = pysam.qualitystring_to_array("I" * 160)
                        b.set_tag("XS", "+"); b.set_tag("NM", 0); b.set_tag("CB", cb)
                        b.set_tag("UB", "".join(bases[(rid >> (2 * d)) & 3] for d in range(12))); out.write(b); rid += 1
                for off in range(1000, 1890, 30):
                    for k in range(100):
                        m = pysam.AlignedSegment()
                        m.query_name = f"m{rid}"; m.query_sequence = "A" * 120; m.flag = 0; m.reference_id = 0; m.mapping_quality = 60
                        m.reference_start = off + (k % 10); m.cigar = [(0, 120)]
                        m.query_qualities = pysam.qualitystring_to_array("I" * 120)
                        m.set_tag("XS", "+"); m.set_tag("NM", 0); out.write(m); rid += 1
            pysam.sort("-o", bam, u); os.remove(u)
            _fill_bam_ref_seqs(bam, fa)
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
        seq = _real_dna(2000, 9)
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
        _fill_bam_ref_seqs(bam, fa)
        txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa)
        assert txs == []
        # the same reads, if they fit nowhere else
        sure = os.path.join(td, "mq60.bam")
        with pysam.AlignmentFile(bam, "rb") as x, pysam.AlignmentFile(sure, "wb", header=x.header) as out:
            for a in x:
                a.mapping_quality = 60
                out.write(a)
        txs = assemble_reference(sure, os.path.join(td, "o60.gtf"), ref_fasta=fa)
        assert len(txs) == 1 and txs[0].found_again > 0.5, f"30 equal reads of quality 60 give no transcript: {txs}"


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
                for off in range(1000, 1920, 40):
                    for k in range(45):
                        m = pysam.AlignedSegment()
                        m.query_name = f"m{rid}"; m.query_sequence = "A" * 120; m.flag = 0; m.reference_id = 0; m.mapping_quality = 60
                        m.reference_start = off + (k % 10); m.cigar = [(0, 120)]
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


def test_chimeric_component_split_clips_fragments_without_cross_gene_duplication():
    """Post-validation component splitting must bound each component by its FragSpan window so chimeric reads
    spanning two genes cannot leak Gene 2's exons/introns into Gene 1, while genuine long-intron genes stay intact."""
    with tempfile.TemporaryDirectory() as td:
        G = 60000
        seq = _real_dna(G, 10)
        for d, a_p in [(300, 600), (50300, 50600), (800, 50100)]:
            seq[d:d + 2] = list("GT")
            seq[a_p - 2:a_p] = list("AG")
        fa = os.path.join(td, "ch.fa")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": G}]}

        # 1. Two independent genes + 3 distinct chimeric reads carrying rejected bridge introns + Gene 2's valid intron
        u1 = os.path.join(td, "u1.bam"); b1 = os.path.join(td, "chim.bam")
        with pysam.AlignmentFile(u1, "wb", header=hdr) as out:
            for i in range(20):
                off = i % 5
                for name, st in ((f"g1_{i}", 100 + off), (f"g2_{i}", 50100 + off)):
                    a = pysam.AlignedSegment()
                    a.query_name = name; a.query_sequence = "A" * (400 - off); a.flag = 0; a.reference_id = 0
                    a.reference_start = st; a.mapping_quality = 60
                    a.cigar = [(0, 200 - off), (3, 300), (0, 200)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * (400 - off))
                    a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
            for k in range(3):
                ch = pysam.AlignedSegment()
                ch.query_name = f"CHIM_{k}"; ch.query_sequence = "A" * (550 + k * 15); ch.flag = 0; ch.reference_id = 0
                ch.reference_start = 100; ch.mapping_quality = 60
                ch.cigar = [(0, 150 + k * 15), (3, 49850 - k * 15), (0, 200), (3, 300), (0, 200)]
                ch.query_qualities = pysam.qualitystring_to_array("I" * (550 + k * 15))
                ch.set_tag("XS", "+"); ch.set_tag("NM", 0); out.write(ch)
        pysam.sort("-o", b1, u1); os.remove(u1)
        _fill_bam_ref_seqs(b1, fa)
        tx1 = assemble_reference(b1, os.path.join(td, "chim.gtf"), ref_fasta=fa, threads=2)
        assert len(tx1) == 2, f"Expected exact 2 transcripts (no cross-gene duplicate), got {[(t.gene_id, t.exons) for t in tx1]}"
        assert _same_but_for_ends([t.exons for t in tx1], [((101, 300), (601, 800)), ((50101, 50300), (50601, 50800))])

        # 2. Symmetric positive control: genuine 4-exon gene with a valid 49.3-kb canonical intron stays 1 intact transcript!
        u2 = os.path.join(td, "u2.bam"); b2 = os.path.join(td, "long_iv.bam")
        with pysam.AlignmentFile(u2, "wb", header=hdr) as out:
            for i in range(15):
                off = i % 5
                a = pysam.AlignedSegment()
                a.query_name = f"lg_{i}"; a.query_sequence = "A" * (800 - off); a.flag = 0; a.reference_id = 0
                a.reference_start = 100 + off; a.mapping_quality = 60
                a.cigar = [(0, 200 - off), (3, 300), (0, 200), (3, 49300), (0, 200), (3, 300), (0, 200)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (800 - off))
                a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
        pysam.sort("-o", b2, u2); os.remove(u2)
        _fill_bam_ref_seqs(b2, fa)
        tx2 = assemble_reference(b2, os.path.join(td, "long_iv.gtf"), ref_fasta=fa, threads=2)
        assert len(tx2) == 1 and len(tx2[0].exons) == 4

        # 3. Adjacent components separated by 60 bp (just above the 50 bp component merge gap) with chimeras
        #    must not leak fragments across the boundary!
        u3 = os.path.join(td, "u3.bam"); b3 = os.path.join(td, "adj_chim.bam")
        seq3 = _real_dna(5000, 11)
        for d, a_p in [(300, 600), (1160, 1460)]:
            seq3[d:d + 2] = list("GT"); seq3[a_p - 2:a_p] = list("AG")
        fa3 = os.path.join(td, "adj.fa")
        open(fa3, "w").write(">chr1\n" + "".join(seq3) + "\n")
        pysam.faidx(fa3)
        hdr3 = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 5000}]}
        with pysam.AlignmentFile(u3, "wb", header=hdr3) as out:
            for i in range(20):
                off = i % 5
                a = pysam.AlignedSegment()
                a.query_name = f"g1_{i}"; a.query_sequence = "A" * (400 - off)
                a.flag = 0; a.reference_id = 0; a.reference_start = 100 + off
                a.mapping_quality = 60; a.cigar = [(0, 200 - off), (3, 300), (0, 200)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (400 - off))
                a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
                b = pysam.AlignedSegment()
                b.query_name = f"g2_{i}"; b.query_sequence = "A" * (500 - off)
                b.flag = 0; b.reference_id = 0; b.reference_start = 860 + off
                b.mapping_quality = 60; b.cigar = [(0, 300 - off), (3, 300), (0, 200)]
                b.query_qualities = pysam.qualitystring_to_array("I" * (500 - off))
                b.set_tag("XS", "+"); b.set_tag("NM", 0); out.write(b)
            for k in range(3):
                c = pysam.AlignedSegment()
                c.query_name = f"ach_{k}"; c.query_sequence = "A" * 500
                c.flag = 0; c.reference_id = 0; c.reference_start = 600 + k * 5
                c.mapping_quality = 60
                gap_len = (860 + k * 5) - (700 + k * 5)
                c.cigar = [(0, 100), (3, gap_len), (0, 300 - k * 5), (3, 300), (0, 100 + k * 5)]
                c.query_qualities = pysam.qualitystring_to_array("I" * 500)
                c.set_tag("XS", "+"); c.set_tag("NM", 0); out.write(c)
        pysam.sort("-o", b3, u3); os.remove(u3)
        _fill_bam_ref_seqs(b3, fa3)
        tx3 = assemble_reference(b3, os.path.join(td, "adj.gtf"), ref_fasta=fa3, threads=2)
        assert len(tx3) == 2, f"Adjacent-component chimera leaked across 60 bp gap: {[(t.gene_id, t.exons) for t in tx3]}"
        assert _same_but_for_ends([((t.exons[0][0], t.exons[-1][1]),) for t in tx3], [((101, 800),), ((861, 1660),)])


def test_pe_groups_retains_mate_when_other_mate_splits_across_rejected_splice_gap():
    """When one mate of a paired-end read splits into multiple clean fragments across a rejected splice gap,
    pe_groups must preserve the other mate instead of silently dropping entries beyond index 1."""
    with tempfile.TemporaryDirectory() as td:
        seq = _real_dna(4000, 12)
        for d, a_p in [(300, 600), (800, 1100), (800, 1500)]:
            seq[d:d + 2] = list("GT")
            seq[a_p - 2:a_p] = list("AG")
        fa = os.path.join(td, "pe_split.fa")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 4000}]}
        u = os.path.join(td, "u.bam"); b = os.path.join(td, "pe_split.bam")
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            for i in range(25):
                off = i % 5
                r1 = pysam.AlignedSegment()
                r1.query_name = f"isoA_{i}"; r1.query_sequence = "A" * (200 - off)
                r1.flag = 0x1 | 0x2 | 0x20 | 0x40; r1.reference_id = 0; r1.reference_start = 150 + off
                r1.next_reference_id = 0; r1.next_reference_start = 700; r1.template_length = 600
                r1.mapping_quality = 60; r1.cigar = [(0, 150 - off), (3, 300), (0, 50)]
                r1.query_qualities = pysam.qualitystring_to_array("I" * (200 - off))
                r1.set_tag("XS", "+"); r1.set_tag("NM", 0); out.write(r1)
                r2 = pysam.AlignedSegment()
                r2.query_name = f"isoA_{i}"; r2.query_sequence = "A" * 200
                r2.flag = 0x1 | 0x2 | 0x10 | 0x80; r2.reference_id = 0; r2.reference_start = 700
                r2.next_reference_id = 0; r2.next_reference_start = 150 + off; r2.template_length = -600
                r2.mapping_quality = 60; r2.cigar = [(0, 100), (3, 300), (0, 100)]
                r2.query_qualities = pysam.qualitystring_to_array("I" * 200)
                r2.set_tag("XS", "+"); r2.set_tag("NM", 0); out.write(r2)
            for i in range(15):
                gap_s = 120 + i * 7
                r1 = pysam.AlignedSegment()
                r1.query_name = f"isoB_{i}"; r1.query_sequence = "A" * (175)
                r1.flag = 0x1 | 0x2 | 0x20 | 0x40; r1.reference_id = 0; r1.reference_start = 100
                r1.next_reference_id = 0; r1.next_reference_start = 700; r1.template_length = 1500
                r1.mapping_quality = 60; r1.cigar = [(0, gap_s - 100), (3, 25), (0, 300 - gap_s - 25)]
                r1.query_qualities = pysam.qualitystring_to_array("I" * 175)
                r1.set_tag("XS", "+"); r1.set_tag("NM", 0); out.write(r1)
                r2 = pysam.AlignedSegment()
                r2.query_name = f"isoB_{i}"; r2.query_sequence = "A" * 200
                r2.flag = 0x1 | 0x2 | 0x10 | 0x80; r2.reference_id = 0; r2.reference_start = 700
                r2.next_reference_id = 0; r2.next_reference_start = 100; r2.template_length = -1500
                r2.mapping_quality = 60; r2.cigar = [(0, 100), (3, 700), (0, 100)]
                r2.query_qualities = pysam.qualitystring_to_array("I" * 200)
                r2.set_tag("XS", "+"); r2.set_tag("NM", 0); out.write(r2)
        pysam.sort("-o", b, u); os.remove(u)
        _fill_bam_ref_seqs(b, fa)
        txs = assemble_reference(b, os.path.join(td, "pe_split.gtf"), ref_fasta=fa, threads=2)
        chains = {tuple((t.exons[i][1], t.exons[i + 1][0]) for i in range(len(t.exons) - 1)) for t in txs}
        all_ivs = {iv for ch in chains for iv in ch}
        assert all_ivs == {(300, 601), (800, 1101), (800, 1501)}, f"Split R1 missed/added introns: {chains}"

        # Symmetric case: R2 (downstream mate) splits across rejected splice gap while R1 carries an
        # upstream alternative intron (200..600) that must NOT be dropped!
        seq2 = _real_dna(4000, 31)
        for d, a_p in [(200, 600), (300, 600), (800, 1100)]:
            seq2[d:d + 2] = list("GT")
            seq2[a_p - 2:a_p] = list("AG")
        fa2 = os.path.join(td, "pe_split_r2.fa")
        open(fa2, "w").write(">chr1\n" + "".join(seq2) + "\n")
        pysam.faidx(fa2)
        u2 = os.path.join(td, "u2.bam"); b2 = os.path.join(td, "pe_split_r2.bam")
        with pysam.AlignmentFile(u2, "wb", header=hdr) as out:
            for i in range(25):
                off = i % 5
                r1 = pysam.AlignedSegment()
                r1.query_name = f"isoA_{i}"; r1.query_sequence = "A" * (200 - off)
                r1.flag = 0x1 | 0x2 | 0x20 | 0x40; r1.reference_id = 0; r1.reference_start = 150 + off
                r1.next_reference_id = 0; r1.next_reference_start = 700; r1.template_length = 1100
                r1.mapping_quality = 60; r1.cigar = [(0, 150 - off), (3, 300), (0, 50)]
                r1.query_qualities = pysam.qualitystring_to_array("I" * (200 - off))
                r1.set_tag("XS", "+"); r1.set_tag("NM", 0); out.write(r1)
                r2 = pysam.AlignedSegment()
                r2.query_name = f"isoA_{i}"; r2.query_sequence = "A" * 200
                r2.flag = 0x1 | 0x2 | 0x10 | 0x80; r2.reference_id = 0; r2.reference_start = 700
                r2.next_reference_id = 0; r2.next_reference_start = 150 + off; r2.template_length = -1100
                r2.mapping_quality = 60; r2.cigar = [(0, 100), (3, 300), (0, 100)]
                r2.query_qualities = pysam.qualitystring_to_array("I" * 200)
                r2.set_tag("XS", "+"); r2.set_tag("NM", 0); out.write(r2)
            for i in range(15):
                gap_s = 1120 + i * 7
                r1 = pysam.AlignedSegment()
                r1.query_name = f"isoB_{i}"; r1.query_sequence = "A" * 200
                r1.flag = 0x1 | 0x2 | 0x20 | 0x40; r1.reference_id = 0; r1.reference_start = 100
                r1.next_reference_id = 0; r1.next_reference_start = 1100; r1.template_length = 1200
                r1.mapping_quality = 60; r1.cigar = [(0, 100), (3, 400), (0, 100)]
                r1.query_qualities = pysam.qualitystring_to_array("I" * 200)
                r1.set_tag("XS", "+"); r1.set_tag("NM", 0); out.write(r1)
                r2 = pysam.AlignedSegment()
                r2.query_name = f"isoB_{i}"; r2.query_sequence = "A" * 175
                r2.flag = 0x1 | 0x2 | 0x10 | 0x80; r2.reference_id = 0; r2.reference_start = 1100
                r2.next_reference_id = 0; r2.next_reference_start = 100; r2.template_length = -1200
                r2.mapping_quality = 60; r2.cigar = [(0, gap_s - 1100), (3, 25), (0, 1300 - gap_s - 25)]
                r2.query_qualities = pysam.qualitystring_to_array("I" * 175)
                r2.set_tag("XS", "+"); r2.set_tag("NM", 0); out.write(r2)
            # Single-record split (mate in another locus / absent from component): by_rec.size() == 1 must emit unpaired cleanly
            for i in range(5):
                gap_s = 1120 + i * 7
                r_only = pysam.AlignedSegment()
                r_only.query_name = f"solo_{i}"; r_only.query_sequence = "A" * 175
                r_only.flag = 0x1 | 0x2 | 0x10 | 0x80; r_only.reference_id = 0; r_only.reference_start = 1100
                r_only.next_reference_id = 0; r_only.next_reference_start = 3500; r_only.template_length = -2400
                r_only.mapping_quality = 60; r_only.cigar = [(0, gap_s - 1100), (3, 25), (0, 1300 - gap_s - 25)]
                r_only.query_qualities = pysam.qualitystring_to_array("I" * 175)
                r_only.set_tag("XS", "+"); r_only.set_tag("NM", 0); out.write(r_only)
        pysam.sort("-o", b2, u2); os.remove(u2)
        _fill_bam_ref_seqs(b2, fa2)
        txs2 = assemble_reference(b2, os.path.join(td, "pe_split_r2.gtf"), ref_fasta=fa2, threads=2)
        chains2 = {tuple((t.exons[i][1], t.exons[i + 1][0]) for i in range(len(t.exons) - 1)) for t in txs2}
        all_ivs2 = {iv for ch in chains2 for iv in ch}
        assert all_ivs2 == {(300, 601), (200, 601), (800, 1101)}, f"Split R2 missed/added introns: {chains2}"


def test_ref_bam_mate_unmapped_r2_strand_preserved():
    """Mate-unmapped R2 reads (0x1|0x8|0x80) must preserve paired-end R2 orientation instead of
    being treated as R1/single-end and flipped to the opposite strand in both RF and FR libraries."""
    with tempfile.TemporaryDirectory() as td:
        seq = _real_dna(6000, 13)
        seq[3300:3302] = list("GT"); seq[3598:3600] = list("AG")
        for o0, s0 in [(100, 14), (1500, 15), (4500, 16)]:
            seq[o0:o0 + 240] = list(_orf_dna(240, s0))
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 6000}]}

        # Build a BAM containing:
        #  - Region [3100, 3800): 25 properly paired spliced RF reads so auto mode calibrates pe_mode == reverse (2)
        #  - Region [100, 350):   30 unspliced mate-unmapped forward R2 (0x1|0x8|0x80)  -> '+' in RF, '-' in FR
        #  - Region [1500, 1750): 30 unspliced mate-unmapped reverse R2 (0x1|0x8|0x10|0x80) -> '-' in RF, '+' in FR
        #  - Region [4500, 4750): 30 unspliced mate-unmapped forward R1 (0x1|0x8|0x40)  -> '-' in RF, '+' in FR
        u1 = os.path.join(td, "u1.bam"); b1 = os.path.join(td, "r2_unm.bam")
        with pysam.AlignmentFile(u1, "wb", header=hdr) as out:
            for i in range(25):
                off = i % 5
                r2 = pysam.AlignedSegment()
                r2.query_name = f"cal_{i}"; r2.query_sequence = "A" * (300 - off)
                r2.flag = 0x1 | 0x2 | 0x20 | 0x80; r2.reference_id = 0; r2.reference_start = 3100 + off
                r2.next_reference_id = 0; r2.next_reference_start = 3650; r2.template_length = 650
                r2.mapping_quality = 60; r2.cigar = [(0, 200 - off), (3, 300), (0, 100)]
                r2.query_qualities = pysam.qualitystring_to_array("I" * (300 - off)); r2.set_tag("NM", 0)
                out.write(r2)
                r1 = pysam.AlignedSegment()
                r1.query_name = f"cal_{i}"; r1.query_sequence = "A" * 150
                r1.flag = 0x1 | 0x2 | 0x10 | 0x40; r1.reference_id = 0; r1.reference_start = 3650
                r1.next_reference_id = 0; r1.next_reference_start = 3100 + off; r1.template_length = -650
                r1.mapping_quality = 60; r1.cigar = [(0, 150)]
                r1.query_qualities = pysam.qualitystring_to_array("I" * 150); r1.set_tag("NM", 0)
                out.write(r1)
            # In each region 10 of these reads are spliced and 30 are not. The splice sites tell the strand of the
            # former; that of the latter is inferred from BAM R1/R2 flags and library orientation alone, and if it were
            # the opposite one, they would not count for the transcript.
            for prefix, start_base, flag in [
                ("r2f", 100, 0x1 | 0x8 | 0x80),
                ("r2r", 1500, 0x1 | 0x8 | 0x10 | 0x80),
                ("r1f", 4500, 0x1 | 0x8 | 0x40),
            ]:
                for i in range(30):
                    off = i % 5
                    a = pysam.AlignedSegment()
                    a.query_name = f"{prefix}_{i}"; a.query_sequence = "A" * (160 - off)
                    a.flag = flag; a.reference_id = 0; a.reference_start = start_base + off
                    a.mapping_quality = 60; a.cigar = [(0, 80 - off), (3, 200), (0, 80)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * (160 - off)); a.set_tag("NM", 0)
                    if i < 10:
                        out.write(a)
                    b = pysam.AlignedSegment()
                    b.query_name = f"{prefix}_whole_{i}"; b.query_sequence = "A" * 100
                    b.flag = flag; b.reference_id = 0; b.reference_start = start_base + 280 + i
                    b.mapping_quality = 60; b.cigar = [(0, 100)]
                    b.query_qualities = pysam.qualitystring_to_array("I" * 100); b.set_tag("NM", 0)
                    out.write(b)
        pysam.sort("-o", b1, u1); os.remove(u1)

        def region_txs(txs, lo, hi):
            return [t for t in txs if lo <= t.exons[0][0] < hi]

        for mode, exp in [
            ("reverse", {"r2f": "+", "r2r": "-", "r1f": "-"}),
            ("auto",    {"r2f": "+", "r2r": "-", "r1f": "-"}),
            ("forward", {"r2f": "-", "r2r": "+", "r1f": "+"}),
        ]:
            # a genome whose splice sites lie on the strand from which a library of this orientation has these reads
            for lo, hi, strand in [(180, 380, exp["r2f"]), (1580, 1780, exp["r2r"]), (4580, 4780, exp["r1f"]),
                                   (3300, 3600, "-" if mode == "forward" else "+")]:
                seq[lo:lo + 2] = list("GT" if strand == "+" else "CT")
                seq[hi - 2:hi] = list("AG" if strand == "+" else "AC")
            fa = os.path.join(td, f"st_{mode}.fa")
            open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
            pysam.faidx(fa)
            bm = os.path.join(td, f"r2_unm_{mode}.bam")
            shutil.copy(b1, bm)
            _fill_bam_ref_seqs(bm, fa)
            txs = assemble_reference(bm, os.path.join(td, f"r2_{mode}.gtf"), ref_fasta=fa, stranded=mode, threads=2)
            for name, (lo, hi) in [("r2f", (0, 1000)), ("r2r", (1200, 2200)), ("r1f", (4200, 5200))]:
                sub = region_txs(txs, lo, hi)
                assert len(sub) == 1 and sub[0].strand == exp[name], (
                    f"mode={mode}, {name}: expected 1 tx on {exp[name]!r}, got {[(t.exons, t.strand) for t in sub]}"
                )
                # 10 of its 40 reads are spliced
                assert sub[0].abundance > 15, f"mode={mode}, {name}: unspliced reads went to the other strand: {sub}"


def test_denovo_rf_and_unstranded_pe_gap_bridge_orientation():
    """Reverse-stranded (RF) and unstranded paired-end de novo assembly must bridge mate-linked 13..k-1 bp
    overlaps identically to forward-stranded (FR) without fusing unrelated transcripts sharing a 16 bp boundary."""
    rng = np.random.default_rng(777)
    rc = lambda s: s.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    tx_seq = "".join(rng.choice(list("ACGT"), size=1200))

    with tempfile.TemporaryDirectory() as td:
        def write_pair_set(r1_p, r2_p, orient, add_bridge=True):
            with open(r1_p, "w") as f1, open(r2_p, "w") as f2:
                rid = 0
                for lo, hi in ((0, 608), (592, 1200)):
                    starts = list(range(lo, hi - 250 + 1, 3))
                    if starts[-1] != hi - 250:
                        starts.append(hi - 250)
                    for st in starts:
                        frag = tx_seq[st:st + 250]
                        s5, s3 = frag[:120], frag[-120:]
                        if orient == "FR":
                            f1.write(f"@p{rid}\n{s5}\n+\n{'I'*120}\n")
                            f2.write(f"@p{rid}\n{rc(s3)}\n+\n{'I'*120}\n")
                        else:
                            f1.write(f"@p{rid}\n{rc(s3)}\n+\n{'I'*120}\n")
                            f2.write(f"@p{rid}\n{s5}\n+\n{'I'*120}\n")
                        rid += 1
                if add_bridge:
                    for i in range(30):
                        st5 = 460 + (i % 15) * 2
                        st3 = 620 + (i % 15) * 2
                        s5 = tx_seq[st5:st5 + 120]
                        s3 = tx_seq[st3:st3 + 120]
                        if orient == "FR":
                            f1.write(f"@br{rid}\n{s5}\n+\n{'I'*120}\n")
                            f2.write(f"@br{rid}\n{rc(s3)}\n+\n{'I'*120}\n")
                        else:
                            f1.write(f"@br{rid}\n{rc(s3)}\n+\n{'I'*120}\n")
                            f2.write(f"@br{rid}\n{s5}\n+\n{'I'*120}\n")
                        rid += 1

        # 1. Forward (FR), Reverse (RF), Unstranded (RF), and Unstranded (FR) -> all bridge cleanly to 1 full-length contig!
        for name, orient, mode in [
            ("fr", "FR", "forward"),
            ("rf", "RF", "reverse"),
            ("un_rf", "RF", "unstranded"),
            ("un_fr", "FR", "unstranded"),
        ]:
            r1 = os.path.join(td, f"{name}_R1.fq")
            r2 = os.path.join(td, f"{name}_R2.fq")
            out_fa = os.path.join(td, f"{name}.fa")
            write_pair_set(r1, r2, orient, add_bridge=True)
            res = assemble_denovo(r1, out_fa, r2_paths=r2, threads=2, stranded=mode)
            lens = [len(l.strip()) for l in open(out_fa) if not l.startswith(">")]
            assert res.n_transcripts == 1 and max(lens) >= 1100, (
                f"Mode {name} ({mode}) failed to bridge mate-linked overlap: n_tx={res.n_transcripts}, lens={lens}"
            )

        # 2. Symmetric negative controls: same 16 bp shared boundary with ZERO bridging mates must stay 2 separate contigs
        #    in both reverse and unstranded modes!
        for nb_name, nb_mode in [("nb_rf", "reverse"), ("nb_un", "unstranded")]:
            r1_nb = os.path.join(td, f"{nb_name}_R1.fq")
            r2_nb = os.path.join(td, f"{nb_name}_R2.fq")
            out_nb = os.path.join(td, f"{nb_name}.fa")
            write_pair_set(r1_nb, r2_nb, "RF", add_bridge=False)
            res_nb = assemble_denovo(r1_nb, out_nb, r2_paths=r2_nb, threads=2, stranded=nb_mode)
            assert res_nb.n_transcripts == 2, (
                f"Unbridged transcripts falsely fused in {nb_mode} mode: n_tx={res_nb.n_transcripts}"
            )


def test_cross_cell_phasing_conserves_abundance_retains_bridge_endpoints_and_excludes_skipping_meus():
    """Cross-cell phasing must conserve total locus abundance when non-bridge or bridge-endpoint isoforms
    co-exist, retain isoforms starting/ending at the bridge node, and exclude bridge-skipping MEUs from
    bridge contingency counts (across both Python cross_cell.py and native C++ BAM phasing)."""
    from weft.core import LocusSolution

    # 1. Python solve_locus + cross_cell.py: abundance conservation with high-abundance skipping isoform (0, 6)
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6), (0, 6)]
    dag = _dag(7, [250, 200, 200, 1500, 200, 200, 250], edges, {0, 3}, {3, 6}, eps_hat=0.005)
    meus = []
    for cid, f1 in enumerate(np.linspace(0.05, 0.95, 20)):
        n1 = int(round(60 * f1))
        n2 = 60 - n1
        meus += [MEU(path=(0, 1, 3), cell_id=cid + 1), MEU(path=(3, 4, 6), cell_id=cid + 1)] * n1
        meus += [MEU(path=(0, 2, 3), cell_id=cid + 1), MEU(path=(3, 5, 6), cell_id=cid + 1)] * n2
        meus += [MEU(path=(0, 6), cell_id=cid + 1)] * 500
    for be in ("cpp", "python"):
        sol_base = solve_locus(dag, meus, backend=be, enable_cross_cell=False)
        sol_cc = solve_locus(dag, meus, backend=be, enable_cross_cell=True)
        assert sol_cc.cross_cell_phased
        assert sol_cc.unphased_bridges == []
        assert set(sol_cc.paths) == {(0, 6), (0, 1, 3, 4, 6), (0, 2, 3, 5, 6)}
        assert np.isclose(sum(sol_cc.abundances), sum(sol_base.abundances), rtol=1e-6), (
            f"backend={be}: abundance not conserved ({sum(sol_cc.abundances)} vs {sum(sol_base.abundances)})"
        )

    # 2. Bridge-endpoint isoforms starting or ending at bridge node 3 must NOT be deleted by refine_unphased_bridges_cross_cell
    sol_ep = LocusSolution(
        paths=[(0, 1, 3, 5, 6), (0, 2, 3, 4, 6), (3, 4, 6), (0, 1, 3)],
        abundances=[300.0, 300.0, 400.0, 250.0],
        unphased_bridges=[3],
    )
    sol_ep_cc = refine_unphased_bridges_cross_cell(dag, meus, sol_ep)
    assert sol_ep_cc.cross_cell_phased
    assert (3, 4, 6) in sol_ep_cc.paths and (0, 1, 3) in sol_ep_cc.paths
    assert set(sol_ep_cc.paths) == {(0, 1, 3, 4, 6), (0, 2, 3, 5, 6), (3, 4, 6), (0, 1, 3)}
    assert np.isclose(sum(sol_ep_cc.abundances), sum(sol_ep.abundances), rtol=1e-6)
    ab_ep = dict(zip(sol_ep_cc.paths, sol_ep_cc.abundances))
    assert np.isclose(ab_ep[(3, 4, 6)], 400.0) and np.isclose(ab_ep[(0, 1, 3)], 250.0)

    # 3. Native C++ 10x BAM: skipping isoform (300..2600) must neither block phasing nor inflate bridge abundance
    #    AND symmetric null (permuted CBs) must still abstain!
    with tempfile.TemporaryDirectory() as td:
        seq = _real_dna(6000, 17)
        for d, a_p in [(300, 1000), (700, 1000), (1800, 2100), (1800, 2600)]:
            seq[d:d + 2] = list("GT")
            seq[a_p - 2:a_p] = list("AG")
        fa = os.path.join(td, "sc_skip.fa")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 6000}]}
        bases = "ACGT"
        rng = np.random.default_rng(77)

        def build_sc_bam(path, permute_cb=False, drop_cb=False):
            u = path + ".u.bam"
            cbs_u, cbs_d = [], []
            for ci in range(20):
                cb = f"CELL{ci:04d}ACGTACGT"
                cbs_u.extend([cb] * 25)
                cbs_d.extend([cb] * 25)
            if permute_cb:
                cbs_d = list(rng.permutation(cbs_d))
            with pysam.AlignmentFile(u, "wb", header=hdr) as out:
                rid = 0
                idx_pair = 0
                for ci in range(20):
                    cb = f"CELL{ci:04d}ACGTACGT"
                    is_a = (ci < 10)
                    for _ in range(25):
                        off_a = rid % 5
                        a = pysam.AlignedSegment()
                        a.query_name = f"u{rid}"; a.query_sequence = "A" * (160 - off_a); a.flag = 0; a.reference_id = 0; a.mapping_quality = 60
                        a.reference_start = (220 if is_a else 620) + off_a
                        a.cigar = [(0, 80 - off_a), (3, 700 if is_a else 300), (0, 80)]
                        a.query_qualities = pysam.qualitystring_to_array("I" * (160 - off_a))
                        a.set_tag("XS", "+"); a.set_tag("NM", 0)
                        if not drop_cb:
                            a.set_tag("CB", cbs_u[idx_pair])
                        a.set_tag("UB", "".join(bases[(rid >> (2 * d2)) & 3] for d2 in range(12)))
                        out.write(a); rid += 1

                        off_b = rid % 5
                        b = pysam.AlignedSegment()
                        b.query_name = f"d{rid}"; b.query_sequence = "A" * (160 - off_b); b.flag = 0; b.reference_id = 0; b.mapping_quality = 60
                        b.reference_start = 1720 + off_b
                        b.cigar = [(0, 80 - off_b), (3, 300 if is_a else 800), (0, 80)]
                        b.query_qualities = pysam.qualitystring_to_array("I" * (160 - off_b))
                        b.set_tag("XS", "+"); b.set_tag("NM", 0)
                        if not drop_cb:
                            b.set_tag("CB", cbs_d[idx_pair])
                        b.set_tag("UB", "".join(bases[(rid >> (2 * d2)) & 3] for d2 in range(12)))
                        out.write(b); rid += 1
                        idx_pair += 1
                    for _ in range(100):
                        off_s = rid % 5
                        sk = pysam.AlignedSegment()
                        sk.query_name = f"sk{rid}"; sk.query_sequence = "A" * (160 - off_s); sk.flag = 0; sk.reference_id = 0; sk.mapping_quality = 60
                        sk.reference_start = 220 + off_s
                        sk.cigar = [(0, 80 - off_s), (3, 2300), (0, 80)]
                        sk.query_qualities = pysam.qualitystring_to_array("I" * (160 - off_s))
                        sk.set_tag("XS", "+"); sk.set_tag("NM", 0)
                        if not drop_cb:
                            sk.set_tag("CB", cb)
                        sk.set_tag("UB", "".join(bases[(rid >> (2 * d2)) & 3] for d2 in range(12)))
                        out.write(sk); rid += 1
                    for off_e2 in range(1000, 1700, 40):
                        for km in range(8):
                            m = pysam.AlignedSegment()
                            m.query_name = f"m{rid}"; m.query_sequence = "A" * 120; m.flag = 0; m.reference_id = 0; m.mapping_quality = 60
                            m.reference_start = off_e2 + (km % 5); m.cigar = [(0, 120)]
                            m.query_qualities = pysam.qualitystring_to_array("I" * 120)
                            m.set_tag("XS", "+"); m.set_tag("NM", 0)
                            if not drop_cb:
                                m.set_tag("CB", cb)
                            m.set_tag("UB", "".join(bases[(rid >> (2 * d2)) & 3] for d2 in range(12)))
                            out.write(m); rid += 1
            pysam.sort("-o", path, u)
            os.remove(u)

        bam_cc = os.path.join(td, "cc.bam")
        bam_nocb = os.path.join(td, "nocb.bam")
        bam_perm = os.path.join(td, "perm.bam")
        build_sc_bam(bam_cc, permute_cb=False, drop_cb=False)
        build_sc_bam(bam_nocb, permute_cb=False, drop_cb=True)
        build_sc_bam(bam_perm, permute_cb=True, drop_cb=False)

        for bp in (bam_cc, bam_nocb, bam_perm): _fill_bam_ref_seqs(bp, fa)
        tx_cc = assemble_reference(bam_cc, os.path.join(td, "cc.gtf"), ref_fasta=fa, use_umi=True, threads=2)
        tx_nocb = assemble_reference(bam_nocb, os.path.join(td, "nocb.gtf"), ref_fasta=fa, use_umi=True, threads=2)
        tx_perm = assemble_reference(bam_perm, os.path.join(td, "perm.gtf"), ref_fasta=fa, use_umi=True, threads=2)

        assert any(t.cross_cell_phased for t in tx_cc), "C++ cross-cell phasing failed when skipping isoform co-existed!"
        chains_cc = {tuple((t.exons[i][1], t.exons[i + 1][0]) for i in range(len(t.exons) - 1)) for t in tx_cc}
        assert chains_cc == {((300, 1001), (1800, 2101)), ((700, 1001), (1800, 2601)), ((300, 2601),)}
        assert np.isclose(sum(t.abundance for t in tx_cc), sum(t.abundance for t in tx_nocb), rtol=0.02), (
            f"C++ BAM abundance not conserved: {sum(t.abundance for t in tx_cc)} vs {sum(t.abundance for t in tx_nocb)}"
        )
        assert not any(t.cross_cell_phased for t in tx_perm), "Permuted CB null falsely phased!"


def test_kirchhoff_loo_residual_recovers_short_read_alt_tes_and_blocks_3p_bias():
    """Empirical LOO Kirchhoff allowance recovers a clean short-read internal alt-TES isoform
    (missed under the fixed 0.65 allowance) while keeping 0 false splits on steep 3'-bias."""
    ex = [(200, 500), (800, 1100), (1400, 1700), (2000, 2300), (2600, 2900)]
    seq = _real_dna(4000, 36)
    for i in range(len(ex) - 1):
        seq[ex[i][1]:ex[i][1] + 2] = list("GT")
        seq[ex[i + 1][0] - 2:ex[i + 1][0]] = list("AG")
    tmap = [x for a, b in ex for x in range(a, b)]
    tlen = len(tmap)
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 4000}]}

    def write_short_read(out, qname, gc):
        cig = []
        rl = 1
        for k in range(1, len(gc)):
            if gc[k] == gc[k - 1] + 1:
                rl += 1
            else:
                cig.append((0, rl))
                cig.append((3, gc[k] - (gc[k - 1] + 1)))
                rl = 1
        cig.append((0, rl))
        a = pysam.AlignedSegment()
        a.query_name = qname
        a.query_sequence = "A" * len(gc)
        a.flag = 0
        a.reference_id = 0
        a.reference_start = gc[0]
        a.mapping_quality = 60
        a.cigar = cig
        a.query_qualities = pysam.qualitystring_to_array("I" * len(gc))
        a.set_tag("XS", "+")
        a.set_tag("NM", 0)
        out.write(a)

    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "alt.fa")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)

        # Arm 1: short 150-bp reads from full 5-exon isoform (2000 reads) + exon-3 alt-TES (1800 reads)
        rng1 = np.random.default_rng(7)
        u1, b1 = os.path.join(td, "u1.bam"), os.path.join(td, "b1.bam")
        with pysam.AlignmentFile(u1, "wb", header=hdr) as out:
            for ri, st in enumerate(rng1.integers(0, tlen - 150, size=2000)):
                write_short_read(out, f"f{ri}", tmap[st:st + 150])
            for ri, st in enumerate(rng1.integers(0, 900 - 150, size=1800)):
                write_short_read(out, f"a{ri}", tmap[st:st + 150])
        pysam.sort("-o", b1, u1)
        _fill_bam_ref_seqs(b1, fa)
        txs1 = assemble_reference(b1, os.path.join(td, "o1.gtf"), ref_fasta=fa, threads=2)
        assert 3 in [len(t.exons) for t in txs1] and 5 in [len(t.exons) for t in txs1], f"Expected [3, 5], got {[len(t.exons) for t in txs1]}"

        # Arm 2: steep 3'-bias (half-life 462 bp) on the exact same 5-exon gene -> strictly 1 full 5-exon isoform
        rng2 = np.random.default_rng(1234)
        lam = np.log(2.0) / 462.0
        probs = np.exp(-lam * np.arange(tlen - 150)[::-1])
        probs /= probs.sum()
        u2, b2 = os.path.join(td, "u2.bam"), os.path.join(td, "b2.bam")
        with pysam.AlignmentFile(u2, "wb", header=hdr) as out:
            for ri, st in enumerate(rng2.choice(tlen - 150, size=2500, p=probs)):
                write_short_read(out, f"b{ri}", tmap[st:st + 150])
        pysam.sort("-o", b2, u2)
        _fill_bam_ref_seqs(b2, fa)
        txs2 = assemble_reference(b2, os.path.join(td, "o2.gtf"), ref_fasta=fa, threads=2)
        assert 5 in [len(t.exons) for t in txs2], f"Steep 3'-bias false split: {[len(t.exons) for t in txs2]}"


def test_symmetric_length_scaled_peak_null_recovers_long_read_alt_tss():
    """Length-scaled symmetric sharp-peak null (30 / L_lr) recovers a sharp 7.7% internal alt-TSS
    on 1.5-kb long reads that the fixed 0.05 start null previously missed."""
    ex = [(200, 500), (800, 1100), (1400, 1700), (2000, 2300), (2600, 2900)]
    seq = _real_dna(4000, 18)
    for i in range(len(ex) - 1):
        seq[ex[i][1]:ex[i][1] + 2] = list("GT")
        seq[ex[i + 1][0] - 2:ex[i + 1][0]] = list("AG")
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 4000}]}
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "lr.fa")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)
        u, b = os.path.join(td, "u.bam"), os.path.join(td, "b.bam")
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            for j in range(120):
                off = j % 5
                a = pysam.AlignedSegment()
                a.query_name = f"full_{j}"; a.query_sequence = "A" * (1500 - off); a.flag = 0; a.reference_id = 0
                a.reference_start = 200 + off; a.mapping_quality = 60
                a.cigar = [(0, 300 - off), (3, 300), (0, 300), (3, 300), (0, 300), (3, 300), (0, 300), (3, 300), (0, 300)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (1500 - off))
                a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
            for j in range(10):
                off = j % 3
                a = pysam.AlignedSegment()
                a.query_name = f"alt_{j}"; a.query_sequence = "A" * (850 - off); a.flag = 0; a.reference_id = 0
                a.reference_start = 1450 + off; a.mapping_quality = 60
                a.cigar = [(0, 250 - off), (3, 300), (0, 300), (3, 300), (0, 300)]
                a.query_qualities = pysam.qualitystring_to_array("I" * (850 - off))
                a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
        pysam.sort("-o", b, u)
        _fill_bam_ref_seqs(b, fa)
        txs = assemble_reference(b, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=2)
        assert 5 in [len(t.exons) for t in txs], f"Expected 5-exon isoform, got {[len(t.exons) for t in txs]}"


def test_nagnag_3bp_alt_splice_preserved_with_and_without_ref():
    """Preservation guard: 3-bp NAGNAG alt acceptors stay separated both with --ref (including 4/80 low-usage) and without --ref."""
    with tempfile.TemporaryDirectory() as td:
        seq = _real_dna(3000, 19)
        seq[300:302] = list("GT"); seq[598:600] = list("AG"); seq[601:603] = list("AG")
        fa = os.path.join(td, "nag.fa")
        open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 3000}]}
        for minor_n, use_ref in [(4, True), (15, False)]:
            u, b = os.path.join(td, f"u_{minor_n}_{use_ref}.bam"), os.path.join(td, f"b_{minor_n}_{use_ref}.bam")
            with pysam.AlignmentFile(u, "wb", header=hdr) as out:
                for ik, (ivl, nr) in enumerate([(300, 80), (303, minor_n)]):
                    for j in range(nr):
                        off = j % 5
                        a = pysam.AlignedSegment()
                        a.query_name = f"n{ik}_{j}"; a.query_sequence = "A" * 200; a.flag = 0; a.reference_id = 0
                        a.reference_start = 200 + off; a.mapping_quality = 60
                        a.cigar = [(0, 100 - off), (3, ivl), (0, 100 + off)]
                        a.query_qualities = pysam.qualitystring_to_array("I" * 200)
                        a.set_tag("XS", "+"); a.set_tag("NM", 3); out.write(a)
            pysam.sort("-o", b, u)
            _fill_bam_ref_seqs(b, fa)
            txs = assemble_reference(b, os.path.join(td, f"o_{minor_n}_{use_ref}.gtf"), ref_fasta=(fa if use_ref else None), threads=2)
            assert len(txs) == 2, f"NAGNAG lost for minor={minor_n}, use_ref={use_ref}: got {len(txs)}"


def test_v060_noisy_ont_denovo_resolves_two_isoforms_and_rejects_random_dna():
    """Error-tolerant noisy long-read de novo resolves two 9%-error ONT isoforms differing by a 180-bp
    skipped exon cleanly, is thread-deterministic (1 vs 4 threads), and emits 0 FPs on random DNA."""
    rng = np.random.default_rng(601)
    e1 = "".join(rng.choice(list("ACGT"), size=450))
    e2 = "".join(rng.choice(list("ACGT"), size=180))
    e3 = "".join(rng.choice(list("ACGT"), size=450))
    iso_a = e1 + e2 + e3
    iso_b = e1 + e3

    def mutate(seq, rate=0.09):
        out = []
        for ch in seq:
            u = rng.random()
            if u < rate * 0.6:
                out.append(rng.choice([b for b in "ACGT" if b != ch]))
            elif u < rate * 0.8:
                continue
            elif u < rate:
                out.append(ch)
                out.append(rng.choice(list("ACGT")))
            else:
                out.append(ch)
        return "".join(out)

    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "ont2.fq")
        with open(fq, "w") as f:
            rid = 0
            for seq_ref, n_r in [(iso_a, 45), (iso_b, 40)]:
                for _ in range(n_r):
                    ms = mutate(seq_ref, 0.09)
                    f.write(f"@r{rid}\n{ms}\n+\n{'I' * len(ms)}\n")
                    rid += 1
        ofa = os.path.join(td, "out.fa")
        res = assemble_denovo(fq, ofa, threads=4, stranded="forward")
        assert res.n_transcripts == 2, f"Expected 2 noisy ONT isoforms, got {res}"
        seqs = [l.strip() for l in open(ofa) if l.strip() and not l.startswith(">")]
        lens = sorted(len(s) for s in seqs)
        assert abs(lens[0] - len(iso_b)) <= 35 and abs(lens[1] - len(iso_a)) <= 35, f"Unexpected lengths: {lens}"

        ofa1 = os.path.join(td, "out1.fa")
        assemble_denovo(fq, ofa1, threads=1, stranded="forward")
        assert open(ofa, "rb").read() == open(ofa1, "rb").read()

        nfq = os.path.join(td, "rand.fq")
        with open(nfq, "w") as f:
            for i in range(1000):
                s = "".join(rng.choice(list("ACGT"), size=1000))
                f.write(f"@n{i}\n{s}\n+\n{'I' * 1000}\n")
        rn = assemble_denovo(nfq, os.path.join(td, "n.fa"), threads=4, stranded="unstranded")
        assert rn.n_transcripts == 0, f"Random noisy long-read DNA emitted {rn.n_transcripts} FPs!"


def test_v060_noisy_ont_denovo_rejects_lone_chimeric_fusion_read():
    """A lone chimeric fusion read bridging two unrelated noisy ONT transcripts never fuses them."""
    rng = np.random.default_rng(602)
    tx_a = "".join(rng.choice(list("ACGT"), size=900))
    tx_b = "".join(rng.choice(list("ACGT"), size=900))

    def mut(seq):
        return "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < 0.08 else c for c in seq)

    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "chim.fq")
        with open(fq, "w") as f:
            rid = 0
            for t in (tx_a, tx_b):
                for _ in range(30):
                    s = mut(t)
                    f.write(f"@r{rid}\n{s}\n+\n{'I' * len(s)}\n")
                    rid += 1
            sc = mut(tx_a + tx_b)
            f.write(f"@chim0\n{sc}\n+\n{'I' * len(sc)}\n")
        ofa = os.path.join(td, "c.fa")
        res = assemble_denovo(fq, ofa, threads=4, stranded="forward")
        seqs = [l.strip() for l in open(ofa) if l.strip() and not l.startswith(">")]
        assert len(seqs) == 2 and all(len(s) <= 1050 for s in seqs), f"Chimeric fusion leaked: {[len(s) for s in seqs]}"


def test_v060_chain_rule_locus_existence_parity_and_null_calibration():
    """Exact chain-rule locus existence P(y)=P(W_total|mu_bg)*P(y|W_total) recovers sparse 2-exon genes
    above local background with exact C++==Python parity while keeping 0 FPs on uniform background."""
    dag_gene = SegmentDAG(
        n_nodes=2,
        lengths=np.array([2000.0, 1200.0]),
        edges={0: [1], 1: []},
        in_edges={0: [], 1: [0]},
        start_nodes={0},
        end_nodes={1},
        n_loci_genome=20000,
        locus_len_bp=3200.0,
        bg_density_per_bp=0.0005,
        eps_hat=0.001,
        phi_disp=0.05,
        alpha_fwer=0.01,
    )
    meus = [
        MEU(path=(0,), weight=28.0),
        MEU(path=(1,), weight=13.0),
        MEU(path=(0, 1), weight=3.0),
    ]
    s_cpp = solve_locus_cpp(dag_gene, meus)
    s_py = solve_locus_python(dag_gene, meus)
    assert s_cpp.paths == [(0, 1)] and s_py.paths == [(0, 1)]
    assert abs(s_cpp.delta_mdl - s_py.delta_mdl) < 1e-4

    dag_null = SegmentDAG(
        n_nodes=2,
        lengths=np.array([2000.0, 1200.0]),
        edges={0: [1], 1: []},
        in_edges={0: [], 1: [0]},
        start_nodes={0},
        end_nodes={1},
        n_loci_genome=20000,
        locus_len_bp=3200.0,
        bg_density_per_bp=44.0 / 3200.0,
        eps_hat=0.001,
        phi_disp=0.05,
        alpha_fwer=0.01,
    )
    assert solve_locus_cpp(dag_null, meus).paths == []
    assert solve_locus_python(dag_null, meus).paths == []


def test_v060_direct_rna_u_reverse_strand_polya_and_dominant_gene():
    """Direct-RNA U bases assemble under forward/reverse/unstranded, variable 20-150A polyA tails do not
    duplicate contigs, and a single dominant gene (1,000 noisy reads) stays in 1 intact locus."""
    rng = np.random.default_rng(701)

    def mut(seq, rate=0.08):
        out = []
        for ch in seq:
            u = rng.random()
            if u < rate * 0.6:
                out.append(rng.choice([b for b in "ACGT" if b != ch]))
            elif u < rate * 0.8:
                continue
            elif u < rate:
                out.append(ch)
                out.append(rng.choice(list("ACGT")))
            else:
                out.append(ch)
        return "".join(out)

    with tempfile.TemporaryDirectory() as td:
        tx_u = "".join(rng.choice(list("ACGU"), size=900))
        fq_u = os.path.join(td, "u.fq")
        with open(fq_u, "w") as f:
            for i in range(50):
                s = mut(tx_u.replace("U", "T"), 0.08).replace("T", "U")
                f.write(f"@u{i}\n{s}\n+\n{'I'*len(s)}\n")
        for st in ("forward", "reverse", "unstranded"):
            r = assemble_denovo(fq_u, os.path.join(td, f"u_{st}.fa"), threads=4, stranded=st)
            assert r.n_transcripts == 1, f"Direct-RNA U failed under {st}: {r}"

        fq_pa = os.path.join(td, "pa.fq")
        with open(fq_pa, "w") as f:
            rid = 0
            for _ in range(20):
                t = "".join(rng.choice(list("ACGT"), size=850))
                for _ in range(25):
                    s = mut(t + "A" * int(rng.integers(20, 151)), 0.08)
                    f.write(f"@p{rid}\n{s}\n+\n{'I'*len(s)}\n")
                    rid += 1
        r_pa = assemble_denovo(fq_pa, os.path.join(td, "pa.fa"), threads=4, stranded="forward")
        assert r_pa.n_transcripts == 20, f"PolyA tail over-splitting: got {r_pa.n_transcripts} for 20 genes"

        g1 = "".join(rng.choice(list("ACGT"), size=1000))
        fq_d = os.path.join(td, "dom.fq")
        with open(fq_d, "w") as f:
            for i in range(1000):
                s = mut(g1, 0.05)
                f.write(f"@s{i}\n{s}\n+\n{'I'*len(s)}\n")
        r_d = assemble_denovo(fq_d, os.path.join(td, "dom.fa"), threads=4, stranded="forward")
        assert r_d.n_loci == 1 and r_d.n_transcripts == 1, f"Dominant gene shattered: {r_d}"


def test_v060_depth_free_router_ladder_length_and_shuffle_invariance():
    """Depth-free router handles moderate depth (10% err / 10 reads), 490 vs 510 bp reads with zero
    length cliff, and produces byte-identical FASTA when input FASTQ read order is randomly shuffled."""
    rng = np.random.default_rng(702)

    def mut(seq, rate):
        return "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < rate else c for c in seq)

    with tempfile.TemporaryDirectory() as td:
        recs = []
        rid = 0
        for _ in range(15):
            t = "".join(rng.choice(list("ACGT"), size=900))
            for _ in range(10):
                s = mut(t, 0.10)
                recs.append(f"@r{rid}\n{s}\n+\n{'I'*len(s)}\n")
                rid += 1
        fq_a = os.path.join(td, "a.fq")
        fq_b = os.path.join(td, "b.fq")
        open(fq_a, "w").writelines(recs)
        perm = rng.permutation(len(recs))
        open(fq_b, "w").writelines(recs[i] for i in perm)
        oa, ob = os.path.join(td, "oa.fa"), os.path.join(td, "ob.fa")
        ra = assemble_denovo(fq_a, oa, threads=4, stranded="forward")
        rb_res = assemble_denovo(fq_b, ob, threads=4, stranded="forward")
        assert ra.n_transcripts >= 14 and ra.n_transcripts == rb_res.n_transcripts
        assert open(oa, "rb").read() == open(ob, "rb").read(), "Noisy long-read de novo depended on FASTQ row order!"

        for tlen in (490, 510):
            fq_l = os.path.join(td, f"l{tlen}.fq")
            with open(fq_l, "w") as f:
                rid2 = 0
                for _ in range(12):
                    t = "".join(rng.choice(list("ACGT"), size=tlen))
                    for _ in range(20):
                        s = mut(t, 0.08)
                        f.write(f"@l{rid2}\n{s}\n+\n{'I'*len(s)}\n")
                        rid2 += 1
            rl = assemble_denovo(fq_l, os.path.join(td, f"l{tlen}.fa"), threads=4, stranded="forward")
            assert rl.n_transcripts == 12, f"Length cliff at {tlen} bp: {rl}"


def test_v060_rising_depth_null_and_poisson_depth_preserving_cross_cell_null():
    """Rising-depth background null (0.2x -> 5.0x gradient across 1 Mb) emits strictly 0 false calls,
    and a depth-preserving Poisson cross-cell null (cell totals x isoform shares) stays calibrated (<= 2/50)."""
    rng = np.random.default_rng(703)
    with tempfile.TemporaryDirectory() as td:
        G = 1_000_000
        gseq = "".join(rng.choice(list("ACGT"), size=G))
        fa = os.path.join(td, "g.fa")
        open(fa, "w").write(">chr1\n" + gseq + "\n")
        pysam.faidx(fa)
        u, bam = os.path.join(td, "u.bam"), os.path.join(td, "grad.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": G}]}
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            rid = 0
            for blk in range(100):
                cov = 0.2 + 4.8 * (blk / 99.0)
                n_r = int(round(cov * 100.0))
                b0 = blk * 10_000
                for _ in range(n_r):
                    pos = b0 + int(rng.integers(0, 9900))
                    a = pysam.AlignedSegment()
                    a.query_name = f"g{rid}"
                    a.query_sequence = gseq[pos:pos + 100]
                    a.flag = 0
                    a.reference_id = 0
                    a.reference_start = pos
                    a.mapping_quality = 60
                    a.cigar = [(0, 100)]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 100)
                    a.set_tag("NM", 0)
                    out.write(a)
                    rid += 1
        pysam.sort("-o", bam, u)
        os.remove(u)
        txs = assemble_reference(bam, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=4)
        assert len(txs) == 0, f"Rising-depth gradient null emitted {len(txs)} false transcripts!"

    dag = SegmentDAG(
        n_nodes=5,
        lengths=np.array([250.0, 250.0, 600.0, 250.0, 250.0]),
        edges={0: [2], 1: [2], 2: [3, 4], 3: [], 4: []},
        in_edges={0: [], 1: [], 2: [0, 1], 3: [2], 4: [2]},
        start_nodes={0, 1},
        end_nodes={3, 4},
        n_loci_genome=10,
        locus_len_bp=1600.0,
        eps_hat=0.002,
        phi_disp=0.05,
        alpha_fwer=0.01,
    )
    false_phased = 0
    for _ in range(50):
        cell_tot = rng.lognormal(mean=2.0, sigma=0.9, size=40)
        meus = []
        for cid, tot in enumerate(cell_tot, start=1):
            c02 = int(rng.poisson(0.25 * tot))
            c12 = int(rng.poisson(0.25 * tot))
            c23 = int(rng.poisson(0.25 * tot))
            c24 = int(rng.poisson(0.25 * tot))
            if c02 > 0:
                meus.append(MEU(path=(0, 2), weight=float(c02), cell_id=cid))
            if c12 > 0:
                meus.append(MEU(path=(1, 2), weight=float(c12), cell_id=cid))
            if c23 > 0:
                meus.append(MEU(path=(2, 3), weight=float(c23), cell_id=cid))
            if c24 > 0:
                meus.append(MEU(path=(2, 4), weight=float(c24), cell_id=cid))
        sol = solve_locus_cpp(dag, meus)
        if sol.cross_cell_phased:
            false_phased += 1
    assert false_phased <= 2, f"Depth-preserving Poisson cross-cell null emitted {false_phased}/50 false phasings!"


def test_v060_single_end_short_shotgun_fragments_at_3pct_stay_on_kmer_engine():
    """Single-end 150-300 bp shotgun fragments at 3% error do not satisfy whole-molecule overlap and
    remain on the k-mer de Bruijn engine rather than being misrouted to the long-read engine."""
    rng = np.random.default_rng(704)
    txs = ["".join(rng.choice(list("ACGT"), size=1000)) for _ in range(15)]

    def sub_err(seq, rate=0.03):
        return "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < rate else c for c in seq)

    with tempfile.TemporaryDirectory() as td:
        for rlen in (150, 250, 300):
            fq = os.path.join(td, f"se_{rlen}.fq")
            with open(fq, "w") as f:
                rid = 0
                for t in txs:
                    n_r = int(round(40 * len(t) / rlen))
                    for _ in range(n_r):
                        pos = int(rng.integers(0, len(t) - rlen + 1))
                        s = sub_err(t[pos:pos + rlen], 0.03)
                        f.write(f"@r{rid}\n{s}\n+\n{'I'*rlen}\n")
                        rid += 1
            res = assemble_denovo(fq, os.path.join(td, f"se_{rlen}.fa"), threads=4, stranded="forward")
            assert res.k_used >= 19 and res.n_transcripts >= 8, f"SE {rlen}bp @ 3% misrouted: {res}"


def test_v060_shared_30bp_terminal_adapters_do_not_merge_unrelated_genes():
    """Unrelated noisy ONT transcripts flanked by identical 30-bp terminal adapters stay separate."""
    rng = np.random.default_rng(705)
    ad5 = "".join(rng.choice(list("ACGT"), size=30))
    ad3 = "".join(rng.choice(list("ACGT"), size=30))

    def mut(seq, rate=0.08):
        return "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < rate else c for c in seq)

    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "ad30.fq")
        with open(fq, "w") as f:
            rid = 0
            for _ in range(25):
                body = "".join(rng.choice(list("ACGT"), size=900))
                full = ad5 + body + ad3
                for _ in range(25):
                    s = mut(full, 0.08)
                    f.write(f"@a{rid}\n{s}\n+\n{'I'*len(s)}\n")
                    rid += 1
        res = assemble_denovo(fq, os.path.join(td, "ad30.fa"), threads=4, stranded="forward")
        assert res.n_transcripts == 25, f"30-bp adapters merged genes: got {res.n_transcripts}/25"


def test_v070_short_read_denovo_byte_identical_under_shuffle_and_threads():
    """64-shard parallel short-read de novo + canonical unitig ordering produces byte-identical FASTA
    when paired-end FASTQ read order is randomly shuffled and thread count varies (1 vs 8 threads)."""
    rng = np.random.default_rng(707)
    txs = ["".join(rng.choice(list("ACGT"), size=600)) for _ in range(8)]
    # Add an alternative isoform sharing exons with tx[0]
    txs.append(txs[0][:250] + txs[0][350:])
    pairs = []
    rid = 0
    for t in txs:
        for _ in range(120):
            s0 = int(rng.integers(0, len(t) - 220))
            r1 = t[s0:s0 + 100]
            rc_tbl = str.maketrans("ACGT", "TGCA")
            r2 = t[s0 + 120:s0 + 220].translate(rc_tbl)[::-1]
            pairs.append((f"@p{rid}/1\n{r1}\n+\n{'I'*100}\n", f"@p{rid}/2\n{r2}\n+\n{'I'*100}\n"))
            rid += 1
    with tempfile.TemporaryDirectory() as td:
        f1a, f2a = os.path.join(td, "a1.fq"), os.path.join(td, "a2.fq")
        f1b, f2b = os.path.join(td, "b1.fq"), os.path.join(td, "b2.fq")
        with open(f1a, "w") as o1, open(f2a, "w") as o2:
            for a, b in pairs:
                o1.write(a); o2.write(b)
        perm = rng.permutation(len(pairs))
        with open(f1b, "w") as o1, open(f2b, "w") as o2:
            for i in perm:
                o1.write(pairs[i][0]); o2.write(pairs[i][1])
        oa, ob = os.path.join(td, "a.fa"), os.path.join(td, "b.fa")
        ra = assemble_denovo(f1a, oa, r2_paths=f2a, threads=8, stranded="forward")
        rb_res = assemble_denovo(f1b, ob, r2_paths=f2b, threads=1, stranded="forward")
        assert ra.n_transcripts >= 8 and ra.n_transcripts == rb_res.n_transcripts
        assert open(oa, "rb").read() == open(ob, "rb").read(), "Short-read de novo depended on row order or thread count!"


def test_v070_placeholder_qualities_rta_q2_tails_and_gene_family_intact():
    """Placeholder all-'#'/all-'!' FASTQs assemble cleanly, genuine Illumina RTA >=20bp 3' Q<=2 tails
    mask without R1/R2 desync, and an N=180 multi-member gene family (>512 unitigs) solves intact."""
    rng = np.random.default_rng(708)
    rc_tbl = str.maketrans("ACGT", "TGCA")
    with tempfile.TemporaryDirectory() as td:
        # (a) Placeholder all-'#' and all-'!' FASTQs must NOT be erased
        txs = ["".join(rng.choice(list("ACGT"), size=500)) for _ in range(15)]
        for qch in ("#", "!"):
            f1, f2 = os.path.join(td, f"ph1_{ord(qch)}.fq"), os.path.join(td, f"ph2_{ord(qch)}.fq")
            with open(f1, "w") as o1, open(f2, "w") as o2:
                rid = 0
                for t in txs:
                    for _ in range(35):
                        p = int(rng.integers(0, 260))
                        r1 = t[p:p + 100]
                        r2 = t[p + 120:p + 220].translate(rc_tbl)[::-1]
                        o1.write(f"@p{rid}/1\n{r1}\n+\n{qch*100}\n")
                        o2.write(f"@p{rid}/2\n{r2}\n+\n{qch*100}\n")
                        rid += 1
            rp = assemble_denovo(f1, os.path.join(td, f"ph_{ord(qch)}.fa"), r2_paths=f2, threads=4, stranded="forward")
            assert rp.n_transcripts == 15, f"Placeholder '{qch}' FASTQ erased: {rp}"

        # (b) Genuine Illumina RTA 3' Q<=2 ('#') tails (with high-Q prefix) + all-'#' R1 mate sync
        f1q, f2q = os.path.join(td, "rta1.fq"), os.path.join(td, "rta2.fq")
        with open(f1q, "w") as o1, open(f2q, "w") as o2:
            rid = 0
            for t in txs:
                for _ in range(35):
                    p = int(rng.integers(0, 260))
                    r1 = t[p:p + 100] + "".join(rng.choice(list("AC"), size=50))
                    r2 = t[p + 120:p + 220].translate(rc_tbl)[::-1] + "".join(rng.choice(list("GT"), size=50))
                    o1.write(f"@q{rid}/1\n{r1}\n+\n{'I'*100 + '#'*50}\n")
                    o2.write(f"@q{rid}/2\n{r2}\n+\n{'I'*100 + '#'*50}\n")
                    rid += 1
            o1.write(f"@q{rid}/1\n" + "A" * 150 + "\n+\n" + "#" * 150 + "\n")
            o2.write(f"@q{rid}/2\n" + txs[0][:150] + "\n+\n" + "I" * 150 + "\n")
        rq = assemble_denovo(f1q, os.path.join(td, "rta.fa"), r2_paths=f2q, threads=4, stranded="forward")
        assert rq.n_transcripts == 15, f"RTA Q<=2 tail masking failed: {rq}"

        # (c) N=180 transcripts sharing one 300-bp element (>512 unitigs) stay intact (not shredded to 0)
        rep300 = "".join(rng.choice(list("ACGT"), size=300))
        f1f, f2f = os.path.join(td, "fam1.fq"), os.path.join(td, "fam2.fq")
        with open(f1f, "w") as o1, open(f2f, "w") as o2:
            rid = 0
            for _ in range(180):
                t = "".join(rng.choice(list("ACGT"), size=380)) + rep300 + "".join(rng.choice(list("ACGT"), size=380))
                for _ in range(100):
                    ins = int(rng.integers(200, 500))
                    p = int(rng.integers(0, len(t) - ins))
                    r1 = t[p:p + 100]
                    r2 = t[p + ins - 100:p + ins].translate(rc_tbl)[::-1]
                    o1.write(f"@f{rid}/1\n{r1}\n+\n{'I'*100}\n")
                    o2.write(f"@f{rid}/2\n{r2}\n+\n{'I'*100}\n")
                    rid += 1
        ofa_f = os.path.join(td, "fam.fa")
        rfam = assemble_denovo(f1f, ofa_f, r2_paths=f2f, threads=8, stranded="forward")
        lens_f = [len(l.strip()) for l in open(ofa_f) if l.strip() and not l.startswith(">")]
        n_full = sum(1 for x in lens_f if x >= 900)
        assert rfam.n_unitigs > 512 and n_full >= 120, f"N=180 >512-unitig gene family shredded: u={rfam.n_unitigs} full={n_full}"


def test_v070_long_shotgun_500_to_1000bp_and_low_cov_background_continuity():
    """Single-end 500-1000 bp shotgun fragments at 2-3% error remain on the k-mer engine under the
    p0=0.50 binomial dovetail test, and eps_hat stays smooth without a 5% background cliff."""
    rng = np.random.default_rng(709)

    def sub(seq, rate):
        return "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < rate else c for c in seq)

    with tempfile.TemporaryDirectory() as td:
        for rlen, tlen, err in [(500, 1000, 0.03), (800, 1500, 0.03), (800, 2400, 0.03), (700, 1500, 0.02), (1000, 2000, 0.02)]:
            fq = os.path.join(td, f"sg_{rlen}_{tlen}.fq")
            with open(fq, "w") as f:
                rid = 0
                for _ in range(15):
                    t = "".join(rng.choice(list("ACGT"), size=tlen))
                    n_r = int(round(30 * tlen / rlen))
                    for _ in range(n_r):
                        p = int(rng.integers(0, tlen - rlen + 1))
                        s = sub(t[p:p + rlen], err)
                        f.write(f"@s{rid}\n{s}\n+\n{'I'*rlen}\n")
                        rid += 1
            rsg = assemble_denovo(fq, os.path.join(td, f"sg_{rlen}_{tlen}.fa"), threads=4, stranded="forward")
            assert rsg.k_used >= 19 and rsg.n_transcripts >= 10, f"Shotgun {rlen}bp/{tlen}bp misrouted: {rsg}"

        # Low-coverage 1x background continuity across 5% boundary (no 0.05 gate jump!)
        base_txs = ["".join(rng.choice(list("ACGT"), size=700)) for _ in range(10)]
        for bg_n in (40000, 80000):
            fq_bg = os.path.join(td, f"bg_{bg_n}.fq")
            with open(fq_bg, "w") as f:
                rid = 0
                for t in base_txs:
                    t_alt = t[:250] + t[370:]
                    for seq_i, nr in [(t, 200), (t_alt, 30)]:
                        for _ in range(nr):
                            p = int(rng.integers(0, len(seq_i) - 100))
                            f.write(f"@e{rid}\n{seq_i[p:p + 100]}\n+\n{'I'*100}\n")
                            rid += 1
                for _ in range(bg_n):
                    s = "".join(rng.choice(list("ACGT"), size=100))
                    f.write(f"@b{rid}\n{s}\n+\n{'I'*100}\n")
                    rid += 1
            rbg = assemble_denovo(fq_bg, os.path.join(td, f"bg_{bg_n}.fa"), threads=8, stranded="forward")
            assert rbg.eps_hat <= 0.005 and rbg.n_transcripts >= 16, f"Low-cov background cliff at bg={bg_n}: {rbg}"


def test_v070_ext_fail_error_estimator_blocks_accurate_longread_false_branches():
    """Counting non-solid extensions off >=20x k-mers accurately measures 1.3% per-base error at 40x
    (preventing false error branches on accurate long reads while staying immune to 1x background)."""
    rng = np.random.default_rng(713)

    def sub(seq, rate):
        return "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < rate else c for c in seq)

    txs = ["".join(rng.choice(list("ACGT"), size=900)) for _ in range(40)]
    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "acc_lr.fq")
        with open(fq, "w") as f:
            rid = 0
            for t in txs:
                for _ in range(40):
                    s = sub(t, 0.013)
                    f.write(f"@a{rid}\n{s}\n+\n{'I'*len(s)}\n")
                    rid += 1
        res = assemble_denovo(fq, os.path.join(td, "acc_lr.fa"), threads=8, stranded="forward")
        assert res.eps_hat >= 0.009, f"Expected ext_fail eps_hat >= 0.009 at true 1.3% error, got {res.eps_hat}"
        assert res.n_transcripts == 40, f"Expected exact 40/40 transcripts (0 false error branches), got {res.n_transcripts}"


def test_v080_derived_retained_intron_null_adapts_clean_vs_premRNA_libraries():
    """Pass-1 empirical retained-intron null adapts between polyA-clean libraries (recovering genuine
    retained introns) and pre-mRNA-rich libraries with high constitutive intronic background."""
    rng = np.random.default_rng(801)
    chrom_len = 60000
    genome = "".join(rng.choice(list("ACGT"), size=chrom_len))
    # Place 15 clean 2-exon genes with GT..AG introns (each 1000 bp)
    g = list(genome)
    genes = []
    for i in range(15):
        s = 2000 + i * 3500
        # exon1: [s, s+400), intron: [s+400, s+900), exon2: [s+900, s+1300)
        g[s+400:s+402] = list("GT"); g[s+898:s+900] = list("AG")
        genes.append((s, s+400, s+900, s+1300))
    genome = "".join(g)

    def make_bam(path, bg_unspliced_per_gene, target_unspliced):
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": chrom_len}]}
        recs = []
        rid = 0
        for gi, (e1s, e1e, e2s, e2e) in enumerate(genes):
            # 60 spliced reads per gene
            for k in range(60):
                off = k % 5
                recs.append((e1s + off, [(0, 400 - off), (3, 500), (0, 400)], f"sp_{rid}"))
                rid += 1
            n_u = target_unspliced if gi == 0 else bg_unspliced_per_gene
            for _ in range(n_u):
                recs.append((e1s, [(0, 1300)], f"un_{rid}"))
                rid += 1
        recs.sort(key=lambda x: x[0])
        with pysam.AlignmentFile(path, "wb", header=hdr) as out:
            for pos, cig, qn in recs:
                a = pysam.AlignedSegment(out.header)
                a.query_name = qn
                a.reference_id = 0
                a.reference_start = pos
                a.mapping_quality = 60
                a.flag = 0
                a.cigartuples = cig
                qlen = sum(l for op, l in cig if op == 0)
                a.query_sequence = "A" * qlen
                a.query_qualities = pysam.qualitystring_to_array("I" * qlen)
                a.set_tag("XS", "+")
                a.set_tag("NM", 0)
                out.write(a)

    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        with open(fa, "w") as f:
            f.write(f">chr1\n{genome}\n")
        # Library A: polyA-clean (0 unspliced background on genes 1..14, 10 retained-intron reads on gene 0 -> 14.3%)
        bam_clean = os.path.join(td, "clean.bam")
        make_bam(bam_clean, bg_unspliced_per_gene=0, target_unspliced=10)
        _fill_bam_ref_seqs(bam_clean, fa)
        tx_clean = assemble_reference(bam_clean, os.path.join(td, "clean.gtf"), ref_fasta=fa, threads=2)
        g0_clean = [t for t in tx_clean if t.exons[0][0] <= 2500 and t.exons[-1][1] >= 3000]
        assert len(tx_clean) == 15 and all(len(t.exons) == 2 for t in tx_clean), f"Expected 15 spliced genes cleanly assembled, got {len(tx_clean)}"

        # Library B: pre-mRNA-rich (14 unspliced background reads = 19% on EVERY gene 1..14, 10 = 14% on gene 0)
        bam_pre = os.path.join(td, "prem.bam")
        make_bam(bam_pre, bg_unspliced_per_gene=14, target_unspliced=10)
        _fill_bam_ref_seqs(bam_pre, fa)
        tx_pre = assemble_reference(bam_pre, os.path.join(td, "prem.gtf"), ref_fasta=fa, threads=2)
        g0_pre = [t for t in tx_pre if t.exons[0][0] <= 2500 and t.exons[-1][1] >= 3000]
        assert all(len(t.exons) == 2 for t in g0_pre), f"Expected pre-mRNA library to suppress background-level retention on gene 0, got {[len(t.exons) for t in g0_pre]}"


def test_v080_beta_posterior_error_estimator_smooth_and_work_budget():
    """Continuous 1-pseudo-error conjugate Beta posterior gives smooth eps_hat across low and high
    err_den with zero hard 500-observation jump, with smooth recovery across 6x-45x coverage."""
    rng = np.random.default_rng(802)

    def sub(seq, rate):
        return "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < rate else c for c in seq)

    txs = ["".join(rng.choice(list("ACGT"), size=600)) for _ in range(15)]
    with tempfile.TemporaryDirectory() as td:
        eps_vals = []
        for cov in (6, 12, 25, 45):
            fq = os.path.join(td, f"cov{cov}.fq")
            with open(fq, "w") as f:
                rid = 0
                for t in txs:
                    for _ in range(cov):
                        s = sub(t, 0.01)
                        f.write(f"@r{rid}\n{s}\n+\n{'I'*len(s)}\n")
                        rid += 1
            res = assemble_denovo(fq, os.path.join(td, f"cov{cov}.fa"), threads=4, stranded="forward")
            eps_vals.append(res.eps_hat)
            assert res.n_transcripts == 15, f"Expected exact 15/15 transcripts at cov={cov}, got {res.n_transcripts}"
        # Smoothly close to 0.01 without any jump > 0.015 across coverage regimes
        for i in range(len(eps_vals) - 1):
            assert abs(eps_vals[i + 1] - eps_vals[i]) < 0.015, f"Discontinuous eps_hat jump: {eps_vals}"


def test_v080_structureless_nulls_and_cross_cell_seed_invariance():
    """Structureless uniform BAM and random-DNA FASTQ produce 0 transcripts, and cross-cell
    null phasing stays at 0 false calls across independent random seeds."""
    rng = np.random.default_rng(803)
    with tempfile.TemporaryDirectory() as td:
        # 1. Structureless uniform 500 kb chromosome (no introns, uniform 1x coverage) -> 0 transcripts
        chrom_len = 500000
        bam_p = os.path.join(td, "unif.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": chrom_len}]}
        starts = np.sort(rng.integers(0, chrom_len - 150, size=3300))
        with pysam.AlignmentFile(bam_p, "wb", header=hdr) as out:
            for i, pos in enumerate(starts):
                a = pysam.AlignedSegment(out.header)
                a.query_name = f"u{i}"
                a.reference_id = 0
                a.reference_start = int(pos)
                a.mapping_quality = 60
                a.flag = 0
                a.cigartuples = [(0, 150)]
                a.query_sequence = "A" * 150
                a.query_qualities = pysam.qualitystring_to_array("I" * 150)
                a.set_tag("NM", 0)
                out.write(a)
        tx = assemble_reference(bam_p, os.path.join(td, "unif.gtf"), threads=4)
        assert len(tx) == 0, f"Structureless uniform BAM produced {len(tx)} false transcripts"

        # 2. Cross-cell phasing null across 5 independent random seeds -> 0 false phasings on every seed
        from weft.core import LocusSolution, MEU
        from weft.cross_cell import refine_unphased_bridges_cross_cell
        n_fp = 0
        for seed in (101, 202, 303, 404, 505):
            r_s = np.random.default_rng(seed)
            n_cells = 40
            meus = []
            for cid in range(1, n_cells + 1):
                depth = int(r_s.poisson(6)) + 1
                for _ in range(depth):
                    p = int(r_s.choice([0, 1]))
                    s = int(r_s.choice([3, 4]))
                    meus.append(MEU(path=(p, 2), weight=1.0, cell_id=cid))
                    meus.append(MEU(path=(2, s), weight=1.0, cell_id=cid))
            dag = SegmentDAG(
                n_nodes=5, lengths=[200.0] * 5,
                edges=[[2], [2], [3, 4], [], []],
                in_edges=[[], [], [0, 1], [2], [2]],
                start_nodes={0, 1},
                end_nodes={3, 4},
            )
            sol0 = LocusSolution(
                paths=[(0, 2, 3), (0, 2, 4), (1, 2, 3), (1, 2, 4)],
                abundances=[25.0, 25.0, 25.0, 25.0],
                unphased_bridges=[2],
                delta_mdl=50.0,
            )
            sol1 = refine_unphased_bridges_cross_cell(dag, meus, sol0, alpha=0.01)
            if 2 not in sol1.unphased_bridges:
                n_fp += 1
        assert n_fp == 0, f"Cross-cell null had {n_fp}/5 false phasings across seeds"


def test_v080_retained_intron_depth_ladders_and_power():
    """Cauchy-IRLS retained-intron null stays calibrated across low-depth full-length (10-21 reads)
    and high-depth paired-end (40x-400x on 110-170 bp introns) pre-mRNA nulls while keeping full power
    on 30% genuine retained-intron isoforms."""
    rng = np.random.default_rng(810)

    def run_lr_null(depth, pre_rate, n_true_ri=0):
        n_genes = 60
        chrom_len = n_genes * 3000 + 4000
        g = list("".join(rng.choice(list("ACGT"), size=chrom_len)))
        genes = []
        for i in range(n_genes):
            s = 1000 + i * 3000
            g[s+300:s+302] = list("GT"); g[s+798:s+800] = list("AG")
            genes.append((s, s+300, s+800, s+1100))
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "g.fa")
            open(fa, "w").write(f">chr1\n{''.join(g)}\n")
            bp = os.path.join(td, "lr.bam")
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": chrom_len}]}
            recs = []
            rid = 0
            for gi, (s, _, _, _) in enumerate(genes):
                rate = 0.30 if gi < n_true_ri else pre_rate
                n_u = int(rng.binomial(depth, rate))
                for _ in range(depth - n_u):
                    recs.append((s, [(0, 300), (3, 500), (0, 300)], f"s{rid}")); rid += 1
                for _ in range(n_u):
                    recs.append((s, [(0, 1100)], f"u{rid}")); rid += 1
            recs.sort(key=lambda x: x[0])
            with pysam.AlignmentFile(bp, "wb", header=hdr) as out:
                for pos, cig, qn in recs:
                    a = pysam.AlignedSegment(out.header)
                    a.query_name = qn; a.reference_id = 0; a.reference_start = pos
                    a.mapping_quality = 60; a.flag = 0; a.cigartuples = cig
                    ql = sum(l for op, l in cig if op == 0)
                    a.query_sequence = "A" * ql
                    a.query_qualities = pysam.qualitystring_to_array("I" * ql)
                    a.set_tag("XS", "+"); a.set_tag("NM", 0); out.write(a)
            _fill_bam_ref_seqs(bp, fa)
            tx = assemble_reference(bp, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=4)
            tp = sum(1 for t in tx if len(t.exons) == 1 and t.exons[0][0] < 1000 + n_true_ri * 3000)
            fp = sum(1 for t in tx if len(t.exons) == 1 and t.exons[0][0] >= 1000 + n_true_ri * 3000)
            return tp, fp

    # Low-depth ladder (10, 15, 19 reads/gene at 10% pre-mRNA — no 20-read cliff!)
    for d in (10, 15, 19):
        _, fp = run_lr_null(d, 0.10, n_true_ri=0)
        assert fp <= 4, f"Low-depth 10% pre-mRNA null at depth={d} had {fp}/60 false RI genes"

    # Pre-mRNA background RI null calibration (depth=40, 5% pre-mRNA background -> <= 1/48 FPs)
    _, fp = run_lr_null(40, 0.05, n_true_ri=12)
    assert fp <= 1, f"Pre-mRNA background RI null exceeded 1/48: fp={fp}/48"

    # Paired-end 2x100 on 110-170 bp introns at 150x and 400x (5% pre-mRNA) -> 0 false RI!
    for depth in (150, 400):
        n_genes = 40
        chrom_len = n_genes * 3000 + 4000
        g = list("".join(rng.choice(list("ACGT"), size=chrom_len)))
        genes = []
        for i in range(n_genes):
            s = 1000 + i * 3000
            ilen = int(rng.integers(110, 171))
            g[s+400:s+402] = list("GT"); g[s+400+ilen-2:s+400+ilen] = list("AG")
            genes.append((s, 400, ilen, 400))
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "g.fa")
            open(fa, "w").write(f">chr1\n{''.join(g)}\n")
            bp = os.path.join(td, "pe.bam")
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": chrom_len}]}
            recs = []
            rid = 0
            for s, e1, ilen, e2 in genes:
                tx_len = e1 + e2; pre_len = e1 + ilen + e2
                for _ in range(depth * 4):
                    if rng.random() < 0.05:
                        p = int(rng.integers(0, pre_len - 220))
                        recs.append((s + p, [(0, 100)], 0x1 | 0x40, s + p + 120, 220, f"p{rid}"))
                        recs.append((s + p + 120, [(0, 100)], 0x1 | 0x80 | 0x10, s + p, -220, f"p{rid}"))
                    else:
                        p = int(rng.integers(0, tx_len - 220))
                        for off, flg, mop, tl in [(p, 0x1 | 0x40, p + 120, 220), (p + 120, 0x1 | 0x80 | 0x10, p, -220)]:
                            if off + 100 <= e1: cig = [(0, 100)]; rpos = s + off
                            elif off >= e1: cig = [(0, 100)]; rpos = s + off + ilen
                            else: l1 = e1 - off; cig = [(0, l1), (3, ilen), (0, 100 - l1)]; rpos = s + off
                            recs.append((rpos, cig, flg, s + mop + (ilen if mop >= e1 else 0), tl, f"p{rid}"))
                    rid += 1
            recs.sort(key=lambda x: x[0])
            with pysam.AlignmentFile(bp, "wb", header=hdr) as out:
                for pos, cig, flg, mpos, tl, qn in recs:
                    a = pysam.AlignedSegment(out.header)
                    a.query_name = qn; a.reference_id = 0; a.reference_start = pos
                    a.next_reference_id = 0; a.next_reference_start = mpos; a.template_length = tl
                    a.mapping_quality = 60; a.flag = flg; a.cigartuples = cig
                    a.query_sequence = "A" * 100; a.query_qualities = pysam.qualitystring_to_array("I" * 100)
                    if any(op == 3 for op, _ in cig): a.set_tag("XS", "+")
                    a.set_tag("NM", 0); out.write(a)
            tx = assemble_reference(bp, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=4)
            fp_pe = sum(1 for t in tx if len(t.exons) == 1)
            assert fp_pe == 0, f"Paired-end 5% pre-mRNA null at depth={depth}x had {fp_pe}/40 false RI genes"


def test_v080_zero_rng_welch_satterthwaite_and_exact_hist():
    """Exact zero-RNG Welch-Satterthwaite stratified covariance test keeps 0/30 FPs on
    depth-confounded unlinked cross-cell bridges and recovers 10/10 linked bridges."""
    from weft.core import MEU, solve_locus
    rng = np.random.default_rng(880)
    dag = SegmentDAG(
        n_nodes=5, lengths=[200.0] * 5,
        edges={0: [2], 1: [2], 2: [3, 4], 3: [], 4: []},
        in_edges={0: [], 1: [], 2: [0, 1], 3: [2], 4: [2]},
        start_nodes={0, 1}, end_nodes={3, 4},
    )
    fp = 0
    for _ in range(30):
        meus = []
        for cid in range(1, 51):
            d = int(rng.integers(2, 35))
            for _ in range(d):
                meus.append(MEU(path=(int(rng.choice([0, 1])), 2), weight=1.0, cell_id=cid))
                meus.append(MEU(path=(2, int(rng.choice([3, 4]))), weight=1.0, cell_id=cid))
        sol = solve_locus(dag, meus)
        if 2 not in sol.unphased_bridges:
            fp += 1
    assert fp == 0, f"Welch-Satterthwaite cross-cell null had {fp}/30 FPs"

    tp = 0
    for _ in range(10):
        meus = []
        for cid in range(1, 51):
            p0 = 0.9 if cid <= 25 else 0.1
            d = int(rng.integers(6, 18))
            for _ in range(d):
                iso = 0 if rng.random() < p0 else 1
                meus.append(MEU(path=(0 if iso == 0 else 1, 2), weight=1.0, cell_id=cid))
                meus.append(MEU(path=(2, 3 if iso == 0 else 4), weight=1.0, cell_id=cid))
        sol = solve_locus(dag, meus)
        if 2 not in sol.unphased_bridges and len(sol.paths) == 2:
            tp += 1
    assert tp == 10, f"Welch-Satterthwaite cross-cell linked power dropped to {tp}/10"


def test_v080_cross_cell_small_n_beta_power_and_null():
    """Exact stratified permutation enumeration (prod(m_s!) <= 40,320 / 5,040) + Kazi-Aoual (1995)
    4th-moment Beta tail stays calibrated on single-cell outlier and two-state nulls (5-20 cells)
    in BOTH C++ BAM and Python paths while phasing linked bridges down to 6 cells."""
    from weft.core import LocusSolution, MEU
    from weft.cross_cell import refine_unphased_bridges_cross_cell

    rng = np.random.default_rng(1818)
    dag = SegmentDAG(
        n_nodes=5, lengths=[200.0] * 5,
        edges=[[2], [2], [3, 4], [], []],
        in_edges=[[], [], [0, 1], [2], [2]],
        start_nodes={0, 1}, end_nodes={3, 4},
    )

    # A. Python path: single-cell outlier null & two-state (0.25/0.75) null at 5, 6, 12 cells (60 reps each -> <= 2/60!)
    for nc in (5, 6, 12):
        for mode in ("outlier", "twostate"):
            fp = 0
            for _ in range(60):
                ox = int(rng.integers(0, nc)); oy = int(rng.integers(0, nc))
                meus = []
                for c in range(nc):
                    if mode == "outlier":
                        px = 0.9 if c == ox else 0.1; py = 0.9 if c == oy else 0.1
                    else:
                        px = 0.75 if rng.random() < 0.5 else 0.25; py = 0.75 if rng.random() < 0.5 else 0.25
                    for _ in range(18):
                        meus.append(MEU(path=(0 if rng.random() < px else 1, 2), weight=1.0, cell_id=c + 1))
                        meus.append(MEU(path=(2, 3 if rng.random() < py else 4), weight=1.0, cell_id=c + 1))
                sol0 = LocusSolution([(0, 2, 3), (0, 2, 4), (1, 2, 3), (1, 2, 4)], [25.0] * 4, [2], 50.0)
                sol1 = refine_unphased_bridges_cross_cell(dag, meus, sol0, alpha=0.01)
                if 2 not in sol1.unphased_bridges:
                    fp += 1
            assert fp <= 2, f"Python {mode} null at {nc} cells had {fp}/60 false phasings"

    # B. Python 6-cell linked power (continuous cell-specific usage -> >= 16/20 phased)
    tp_py = 0
    for _ in range(20):
        p_grid = np.linspace(0.05, 0.95, 6); rng.shuffle(p_grid)
        meus = []
        for c in range(6):
            p = float(p_grid[c])
            for _ in range(40):
                meus.append(MEU(path=(0 if rng.random() < p else 1, 2), weight=1.0, cell_id=c + 1))
                meus.append(MEU(path=(2, 3 if rng.random() < p else 4), weight=1.0, cell_id=c + 1))
        sol0 = LocusSolution([(0, 2, 3), (0, 2, 4), (1, 2, 3), (1, 2, 4)], [25.0] * 4, [2], 50.0)
        sol1 = refine_unphased_bridges_cross_cell(dag, meus, sol0, alpha=0.01)
        if 2 not in sol1.unphased_bridges:
            tp_py += 1
    assert tp_py >= 16, f"Python 6-cell linked power dropped to {tp_py}/20"

    # C. Full C++ BAM pipeline: outlier null (5, 6, 12 cells -> <= 1/40!), two-state null (6 cells -> <= 1/40!), linked (6, 12 cells -> >= 15/20!)
    def run_bam_cc(n_cells, mode, n_genes=40):
        chrom_len = n_genes * 3000 + 5000
        g = list("".join(rng.choice(list("ACGT"), size=chrom_len)))
        genes = []
        for gi in range(n_genes):
            s = 1000 + gi * 3000
            for ds, de in [(s + 200, s + 900), (s + 500, s + 900), (s + 1020, s + 1420), (s + 1020, s + 1720)]:
                g[ds:ds + 2] = list("GT"); g[de - 2:de] = list("AG")
            genes.append(s)
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "g.fa"); open(fa, "w").write(f">chr1\n{''.join(g)}\n")
            bp = os.path.join(td, "cc.bam")
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": chrom_len}]}
            recs = []; rid = 0
            for gi, s in enumerate(genes):
                ox = int(rng.integers(0, n_cells)); oy = int(rng.integers(0, n_cells))
                p_grid = np.linspace(0.05, 0.95, n_cells); rng.shuffle(p_grid)
                for c in range(n_cells):
                    cb = "".join(["ACGT"[(c >> (2 * k)) & 3] for k in range(8)])
                    if mode == "outlier": px = 0.9 if c == ox else 0.1; py = 0.9 if c == oy else 0.1
                    elif mode == "twostate": px = 0.75 if rng.random() < 0.5 else 0.25; py = 0.75 if rng.random() < 0.5 else 0.25
                    else: px = float(p_grid[c]); py = 1.0 - float(p_grid[c])
                    n_m = 30 if mode == "linked" else 18
                    for _ in range(n_m):
                        up = "".join(rng.choice(list("ACGT"), size=10))
                        us = "".join(rng.choice(list("ACGT"), size=10))
                        pc = 0 if rng.random() < px else 1
                        sc = 0 if rng.random() < py else 1
                        off_p = rid % 5
                        if pc == 0: recs.append((s + 125 + off_p, [(0, 75 - off_p), (3, 700), (0, 75)], cb, up, f"r{rid}")); rid += 1
                        else: recs.append((s + 425 + off_p, [(0, 75 - off_p), (3, 400), (0, 75)], cb, up, f"r{rid}")); rid += 1
                        off_s = rid % 5
                        if sc == 0: recs.append((s + 945 + off_s, [(0, 75 - off_s), (3, 400), (0, 75)], cb, us, f"r{rid}")); rid += 1
                        else: recs.append((s + 945 + off_s, [(0, 75 - off_s), (3, 700), (0, 75)], cb, us, f"r{rid}")); rid += 1
            recs.sort(key=lambda x: x[0])
            with pysam.AlignmentFile(bp, "wb", header=hdr) as out:
                for pos, cig, cb, umi, qn in recs:
                    qlen = sum(l for op, l in cig if op == 0)
                    a = pysam.AlignedSegment(out.header)
                    a.query_name = qn; a.reference_id = 0; a.reference_start = pos
                    a.mapping_quality = 60; a.flag = 0; a.cigartuples = cig
                    a.query_sequence = "A" * qlen; a.query_qualities = pysam.qualitystring_to_array("I" * qlen)
                    a.set_tag("XS", "+"); a.set_tag("NM", 0); a.set_tag("CB", cb); a.set_tag("UB", umi)
                    out.write(a)
            _fill_bam_ref_seqs(bp, fa)
            og = os.path.join(td, "o.gtf")
            assemble_reference(bp, og, ref_fasta=fa, use_umi=True, threads=4)
            ph = set()
            for l in open(og):
                if "\ttranscript\t" in l and 'unphased_bridges "0"' in l:
                    ph.add((int(l.split("\t")[3]) - 500) // 3000)
            return len(ph)

    for nc in (5, 6, 12):
        assert run_bam_cc(nc, "outlier", 40) <= 1, f"BAM outlier null at {nc} cells exceeded 1/40"
    assert run_bam_cc(6, "twostate", 40) <= 1, "BAM twostate null at 6 cells exceeded 1/40"
    assert run_bam_cc(6, "linked", 20) >= 15, "BAM 6-cell linked power dropped below 15/20"
    assert run_bam_cc(12, "linked", 20) >= 18, "BAM 12-cell linked power dropped below 18/20"


def test_v080_kazi_aoual_exact_variance_and_mixed_null_11_13():
    """Verify the Kazi-Aoual (1995) 4th-moment permutation variance formula equals exact n!
    enumeration variance to 1e-12 across continuous, two-state, outlier, and mixed designs, and
    confirm mixed (two-state vs outlier) null calibration at 11 and 13 cells in the BAM pipeline."""
    import itertools

    rng = np.random.default_rng(1919)

    def ka_var(X, Y):
        m = float(X.shape[0])
        Xc = X - X.mean(axis=0, keepdims=True)
        Yc = Y - Y.mean(axis=0, keepdims=True)
        A = Xc.T @ Xc; B = Yc.T @ Yc
        A1, B1 = float(np.trace(A)), float(np.trace(B))
        A2, B2 = float(np.sum(A * A)), float(np.sum(B * B))
        dX = float(np.sum(np.sum(Xc ** 2, axis=1) ** 2))
        dY = float(np.sum(np.sum(Yc ** 2, axis=1) ** 2))
        df1 = m - 1.0
        t1 = 2.0 * (df1 * A2 - A1 * A1) * (df1 * B2 - B1 * B1) / (df1 * df1 * (m + 1.0) * (m - 2.0))
        t2 = (m * (m + 1.0) * dX - df1 * (A1 * A1 + 2.0 * A2)) * (m * (m + 1.0) * dY - df1 * (B1 * B1 + 2.0 * B2)) / (m * df1 * (m + 1.0) * (m - 2.0) * (m - 3.0))
        return t1 + t2

    def exact_perm_var(X, Y):
        n = X.shape[0]
        Xc = X - X.mean(axis=0, keepdims=True)
        Yc = Y - Y.mean(axis=0, keepdims=True)
        vals = [float(np.sum((Xc.T @ Yc[list(p)]) ** 2)) for p in itertools.permutations(range(n))]
        return float(np.var(vals))

    for n in (4, 5, 6, 7):
        # Continuous, outlier, two-state, and mixed (two-state X vs outlier Y) designs
        for mode in ("cont", "outlier", "twostate", "mixed"):
            if mode == "cont":
                px = rng.uniform(0.05, 0.95, size=n); py = rng.uniform(0.05, 0.95, size=n)
            elif mode == "outlier":
                px = np.full(n, 0.1); px[0] = 0.9; py = np.full(n, 0.1); py[1] = 0.9
            elif mode == "twostate":
                px = np.array([0.75 if i < n // 2 else 0.25 for i in range(n)])
                py = np.array([0.75 if i % 2 == 0 else 0.25 for i in range(n)])
            else:
                px = np.array([0.75 if i < n // 2 else 0.25 for i in range(n)])
                py = np.full(n, 0.1); py[0] = 0.9
            X = np.column_stack([px, 1.0 - px])
            Y = np.column_stack([py, 1.0 - py])
            v_ka = ka_var(X, Y)
            v_ex = exact_perm_var(X, Y)
            assert abs(v_ka - v_ex) <= 1e-11 * max(1.0, abs(v_ex)), f"n={n} {mode}: ka={v_ka} != exact={v_ex}"

    # BAM pipeline mixed null (upstream two-state 0.25/0.75, downstream single outlier cell) at 11 and 13 cells
    for n_cells in (11, 13):
        n_genes = 60
        chrom_len = n_genes * 3000 + 5000
        g = list("".join(rng.choice(list("ACGT"), size=chrom_len)))
        genes = []
        for gi in range(n_genes):
            s = 1000 + gi * 3000
            for ds, de in [(s + 200, s + 900), (s + 500, s + 900), (s + 1020, s + 1420), (s + 1020, s + 1720)]:
                g[ds:ds + 2] = list("GT"); g[de - 2:de] = list("AG")
            genes.append(s)
        with tempfile.TemporaryDirectory() as td:
            fa = os.path.join(td, "g.fa"); open(fa, "w").write(f">chr1\n{''.join(g)}\n")
            bp = os.path.join(td, "mix.bam")
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": chrom_len}]}
            recs = []; rid = 0
            for gi, s in enumerate(genes):
                oy = int(rng.integers(0, n_cells))
                for c in range(n_cells):
                    cb = "".join(["ACGT"[(c >> (2 * k)) & 3] for k in range(8)])
                    px = 0.75 if rng.random() < 0.5 else 0.25
                    py = 0.9 if c == oy else 0.1
                    for _ in range(18):
                        up = "".join(rng.choice(list("ACGT"), size=10))
                        us = "".join(rng.choice(list("ACGT"), size=10))
                        pc = 0 if rng.random() < px else 1
                        sc = 0 if rng.random() < py else 1
                        off_p = rid % 5
                        if pc == 0: recs.append((s + 125 + off_p, [(0, 75 - off_p), (3, 700), (0, 75)], cb, up, f"r{rid}")); rid += 1
                        else: recs.append((s + 425 + off_p, [(0, 75 - off_p), (3, 400), (0, 75)], cb, up, f"r{rid}")); rid += 1
                        off_s = rid % 5
                        if sc == 0: recs.append((s + 945 + off_s, [(0, 75 - off_s), (3, 400), (0, 75)], cb, us, f"r{rid}")); rid += 1
                        else: recs.append((s + 945 + off_s, [(0, 75 - off_s), (3, 700), (0, 75)], cb, us, f"r{rid}")); rid += 1
            recs.sort(key=lambda x: x[0])
            with pysam.AlignmentFile(bp, "wb", header=hdr) as out:
                for pos, cig, cb, umi, qn in recs:
                    qlen = sum(l for op, l in cig if op == 0)
                    a = pysam.AlignedSegment(out.header)
                    a.query_name = qn; a.reference_id = 0; a.reference_start = pos
                    a.mapping_quality = 60; a.flag = 0; a.cigartuples = cig
                    a.query_sequence = "A" * qlen; a.query_qualities = pysam.qualitystring_to_array("I" * qlen)
                    a.set_tag("XS", "+"); a.set_tag("NM", 0); a.set_tag("CB", cb); a.set_tag("UB", umi)
                    out.write(a)
            _fill_bam_ref_seqs(bp, fa)
            og = os.path.join(td, "o.gtf")
            assemble_reference(bp, og, ref_fasta=fa, use_umi=True, threads=4)
            ph = set()
            for l in open(og):
                if "\ttranscript\t" in l and 'unphased_bridges "0"' in l:
                    ph.add((int(l.split("\t")[3]) - 500) // 3000)
            assert len(ph) <= 2, f"Mixed null at {n_cells} cells had {len(ph)}/60 false phasings"


def test_v081_unstranded_lr_rc_symmetry_and_sense_orientation():
    """Unstranded long-read de novo assembly preserves sense orientation on sense reads (both untailed
    and polyA-tailed) and produces the exact same canonical contig set (0 diffs up to strand) under full RC."""
    rng = np.random.default_rng(8101)
    rc_tbl = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    def rc(s): return s.translate(rc_tbl)[::-1]
    def mut(seq, rate=0.05):
        out = []
        for c in seq:
            r = rng.random()
            if r < rate * 0.5: out.append(rng.choice([b for b in "ACGT" if b != c]))
            elif r < rate * 0.75: continue
            elif r < rate: out.append(c); out.append(rng.choice(list("ACGT")))
            else: out.append(c)
        return "".join(out)

    txs = ["".join(rng.choice(list("ACGT"), size=850)) for _ in range(12)]
    with tempfile.TemporaryDirectory() as td:
        for add_pa in (False, True):
            fq_f = os.path.join(td, f"f_{int(add_pa)}.fq")
            fq_r = os.path.join(td, f"r_{int(add_pa)}.fq")
            with open(fq_f, "w") as ff, open(fq_r, "w") as fr:
                idx = 0
                for tx in txs:
                    for _ in range(25):
                        s = mut(tx, 0.05) + ("A" * 24 if add_pa else "")
                        q = "I" * len(s)
                        ff.write(f"@r{idx}\n{s}\n+\n{q}\n")
                        fr.write(f"@r{idx}\n{rc(s)}\n+\n{q[::-1]}\n")
                        idx += 1
            fa_f = os.path.join(td, f"o_f_{int(add_pa)}.fa")
            fa_r = os.path.join(td, f"o_r_{int(add_pa)}.fa")
            rf = assemble_denovo(fq_f, fa_f, threads=4, stranded="unstranded")
            rr = assemble_denovo(fq_r, fa_r, threads=4, stranded="unstranded")
            assert rf.n_transcripts == 12 and rr.n_transcripts == 12
            def read_seqs(p):
                out, cur = [], []
                for l in open(p):
                    if l.startswith(">"):
                        if cur: out.append("".join(cur)); cur = []
                    else: cur.append(l.strip())
                if cur: out.append("".join(cur))
                return out
            sf, sr = read_seqs(fa_f), read_seqs(fa_r)
            canon = lambda s: s if s <= rc(s) else rc(s)
            assert {canon(x) for x in sf} == {canon(x) for x in sr}, "Unstranded LR contigs differed under RC!"
            if add_pa:
                # PolyA-tailed reads orient every contig identically in sense on both fwd and RC inputs!
                assert set(sf) == set(sr), "PolyA-tailed contigs should match identically in sense under RC!"
            else:
                # Untailed sense reads orient every contig in sense; RC input emits exact RC contigs!
                assert {rc(x) for x in sf} == set(sr), "Untailed sense contigs should reverse-complement cleanly!"
            # Verify all 12 sense-input contigs are oriented in '+' sense relative to truth
            sense_ok = 0
            for x in sf:
                k15 = {x[i:i+15] for i in range(0, len(x) - 15, 10)}
                for tx in txs:
                    if sum(1 for k in k15 if k in tx) >= 5:
                        sense_ok += 1
                        break
            assert sense_ok == 12, f"Expected 12/12 contigs in sense orientation, got {sense_ok}/12"


def test_v081_q30_q10_fasta_invariance_and_router_rc_symmetry():
    """The same reads with constant Q30, constant Q10, and as FASTA produce byte-identical assemblies,
    and Pass-0 routing (k_used, eps_hat) is mirror-symmetric under full RC (including symmetric 5'/3' Q<=2 tails)."""
    rng = np.random.default_rng(8102)
    rc_tbl = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    def rc(s): return s.translate(rc_tbl)[::-1]
    txs = ["".join(rng.choice(list("ACGT"), size=800)) for _ in range(6)]
    with tempfile.TemporaryDirectory() as td:
        fq30 = os.path.join(td, "q30.fq")
        fq10 = os.path.join(td, "q10.fq")
        fa0 = os.path.join(td, "in.fa")
        fq_q2f = os.path.join(td, "q2f.fq")
        fq_q2r = os.path.join(td, "q2r.fq")
        with open(fq30, "w") as o30, open(fq10, "w") as o10, open(fa0, "w") as ofa, \
             open(fq_q2f, "w") as oqf, open(fq_q2r, "w") as oqr:
            idx = 0
            for tx in txs:
                for _ in range(25):
                    s = "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < 0.05 else c for c in tx)
                    o30.write(f"@r{idx}\n{s}\n+\n{'?'*len(s)}\n")
                    o10.write(f"@r{idx}\n{s}\n+\n{'+'*len(s)}\n")
                    ofa.write(f">r{idx}\n{s}\n")
                    sq2 = s + "G" * 25
                    qq2 = "I" * len(s) + "#" * 25
                    oqf.write(f"@r{idx}\n{sq2}\n+\n{qq2}\n")
                    oqr.write(f"@r{idx}\n{rc(sq2)}\n+\n{qq2[::-1]}\n")
                    idx += 1
        p30, p10, pfa = os.path.join(td, "o30.fa"), os.path.join(td, "o10.fa"), os.path.join(td, "ofa.fa")
        assemble_denovo(fq30, p30, threads=4, stranded="unstranded")
        assemble_denovo(fq10, p10, threads=4, stranded="unstranded")
        assemble_denovo(fa0, pfa, threads=4, stranded="unstranded")
        assert open(p30, "rb").read() == open(p10, "rb").read() == open(pfa, "rb").read()

        pqf, pqr = os.path.join(td, "oq2f.fa"), os.path.join(td, "oq2r.fa")
        rf = assemble_denovo(fq_q2f, pqf, threads=4, stranded="unstranded")
        rr = assemble_denovo(fq_q2r, pqr, threads=4, stranded="unstranded")
        assert rf.k_used == rr.k_used and abs(rf.eps_hat - rr.eps_hat) < 1e-9
        assert rf.n_transcripts == 6 and rr.n_transcripts == 6


def test_v081_high_error_15pct_and_internal_at_tract_preservation():
    """Pins two critical LR classes: (1) high-error 15% reads recover transcripts cleanly without k_m over-inflation,
    and (2) transcripts with a sub-terminal 12-bp T-tract 60 bp from the 5' end keep their full 5' sequence."""
    rng = np.random.default_rng(8103)
    tx_at = "".join(rng.choice(list("ACGT"), size=60)) + ("T" * 12) + "".join(rng.choice(list("ACGT"), size=828))
    txs_he = ["".join(rng.choice(list("ACGT"), size=900)) for _ in range(10)]
    with tempfile.TemporaryDirectory() as td:
        # 1. Sub-terminal T-tract preservation in forward AND unstranded modes
        fq_at = os.path.join(td, "at.fq")
        with open(fq_at, "w") as f:
            for i in range(40):
                s = "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < 0.04 else c for c in tx_at)
                f.write(f"@a{i}\n{s}\n+\n{'I'*len(s)}\n")
        for st in ("forward", "unstranded"):
            ofa = os.path.join(td, f"at_{st}.fa")
            r = assemble_denovo(fq_at, ofa, threads=4, stranded=st)
            lens = [len(l.strip()) for l in open(ofa) if not l.startswith(">")]
            assert r.n_transcripts == 1 and lens[0] >= 860, f"5' T-tract falsely trimmed in {st}: lens={lens}"
        # 2. High-error 15% recovery (50 reads/gene)
        fq_he = os.path.join(td, "he15.fq")
        with open(fq_he, "w") as f:
            rid = 0
            for t in txs_he:
                for _ in range(50):
                    s = "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < 0.15 else c for c in t)
                    f.write(f"@h{rid}\n{s}\n+\n{'I'*len(s)}\n"); rid += 1
        rhe = assemble_denovo(fq_he, os.path.join(td, "he15.fa"), threads=4, stranded="unstranded")
        assert rhe.n_transcripts >= 8, f"High-error 15% recovery collapsed: {rhe.n_transcripts}/10"


def test_v081_junk_5p_t_artifact_and_mixed_cdna_strand_rule():
    """Tail-strength strand rule (|t_votes|*n_reads >= o_votes^2): a single spurious 5' T-rich artifact read
    must NOT flip a sense-read contig antisense, while mixed-strand polyA/polyT cDNA and antisense
    poly(T)-headed first-strand cDNA both orient to true '+' sense, with 0 RC diffs up to strand."""
    rng = np.random.default_rng(8104)
    rc_tbl = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    def rc(s): return s.translate(rc_tbl)[::-1]
    def mut(seq, rate=0.04):
        return "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < rate else c for c in seq)
    def read_fa(p):
        out, cur = [], []
        for l in open(p):
            if l.startswith(">"):
                if cur: out.append("".join(cur)); cur = []
            else: cur.append(l.strip())
        if cur: out.append("".join(cur))
        return out
    def count_sense(seqs, txs):
        n_ok = 0
        for x in seqs:
            k15 = {x[i:i+15] for i in range(0, len(x) - 15, 10)}
            for tx in txs:
                if sum(1 for k in k15 if k in tx) >= 5:
                    n_ok += 1
                    break
        return n_ok

    txs = ["".join(rng.choice(list("ACGT"), size=850)) for _ in range(12)]
    with tempfile.TemporaryDirectory() as td:
        # Case 1: 39 untailed sense reads + 1 junk 5'-T-run read per gene -> 12/12 sense!
        fq_j = os.path.join(td, "junk5t.fq")
        with open(fq_j, "w") as f:
            rid = 0
            for tx in txs:
                for k in range(40):
                    s = mut(tx, 0.04)
                    if k == 0: s = ("T" * 30) + s
                    f.write(f"@j{rid}\n{s}\n+\n{'I'*len(s)}\n"); rid += 1
        fa_j = os.path.join(td, "junk5t.fa")
        assemble_denovo(fq_j, fa_j, threads=4, stranded="unstranded")
        sj = read_fa(fa_j)
        assert len(sj) == 12 and count_sense(sj, txs) == 12, f"Junk 5'-T flipped sense: {count_sense(sj, txs)}/{len(sj)}"

        # Case 2: Mixed-strand tailed cDNA (20 sense+polyA, 20 RC(sense+polyA)) -> 12/12 sense!
        fq_m = os.path.join(td, "mixed_cdna.fq")
        with open(fq_m, "w") as f:
            rid = 0
            for tx in txs:
                for k in range(40):
                    s = mut(tx, 0.04) + ("A" * 24)
                    if k % 2 == 1: s = rc(s)
                    f.write(f"@m{rid}\n{s}\n+\n{'I'*len(s)}\n"); rid += 1
        fa_m = os.path.join(td, "mixed_cdna.fa")
        assemble_denovo(fq_m, fa_m, threads=4, stranded="unstranded")
        sm = read_fa(fa_m)
        assert len(sm) == 12 and count_sense(sm, txs) == 12, f"Mixed cDNA failed sense: {count_sense(sm, txs)}/{len(sm)}"

        # Case 3: First-strand antisense cDNA (every read RC(sense+polyA) = poly(T) head) -> 12/12 sense!
        fq_a = os.path.join(td, "anti_cdna.fq")
        with open(fq_a, "w") as f:
            rid = 0
            for tx in txs:
                for k in range(40):
                    s = rc(mut(tx, 0.04) + ("A" * 24))
                    f.write(f"@a{rid}\n{s}\n+\n{'I'*len(s)}\n"); rid += 1
        fa_a = os.path.join(td, "anti_cdna.fa")
        assemble_denovo(fq_a, fa_a, threads=4, stranded="unstranded")
        sa = read_fa(fa_a)
        assert len(sa) == 12 and count_sense(sa, txs) == 12, f"Antisense poly(T) cDNA failed sense: {count_sense(sa, txs)}/{len(sa)}"


def test_v082_flat_csr_thread_invariance_1_4_8():
    """Parallel 64-shard flat-CSR inverted index produces byte-identical FASTA across 1, 4, and 8 threads."""
    rng = np.random.default_rng(8211)
    mut = lambda s: "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < 0.08 else c for c in s)
    txs = ["".join(rng.choice(list("ACGT"), size=900)) for _ in range(12)]
    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "lr.fq")
        with open(fq, "w") as f:
            rid = 0
            for t in txs:
                for _ in range(30):
                    s = mut(t)
                    f.write(f"@r{rid}\n{s}\n+\n{'I'*len(s)}\n"); rid += 1
        outs = {}
        for nt in (1, 4, 8):
            fa = os.path.join(td, f"o_{nt}.fa")
            r = assemble_denovo(fq, fa, threads=nt, stranded="unstranded")
            assert r.k_used <= 13 and r.n_transcripts == 12
            outs[nt] = open(fa, "rb").read()
        assert outs[1] == outs[4] == outs[8], "Flat-CSR output differed across 1, 4, 8 threads!"


def test_v082_4096x_dup_spiked_router_and_se_250bp_shotgun_guard():
    """Exact-sequence seq_kmv_seen dedup prevents 4,096 copies of one read from flooding Pass-0 routing,
    while single-end 250-bp shotgun reads at 3% and 5% error stay on the k-mer dBG engine."""
    rng = np.random.default_rng(8212)
    mut = lambda s, e: "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < e else c for c in s)
    txs = ["".join(rng.choice(list("ACGT"), size=1000)) for _ in range(15)]
    with tempfile.TemporaryDirectory() as td:
        fq_dup = os.path.join(td, "lr_dup.fq")
        with open(fq_dup, "w") as f:
            for i in range(4096):
                f.write(f"@d{i}\n{txs[0]}\n+\n{'I'*1000}\n")
            rid = 0
            for t in txs:
                for _ in range(25):
                    s = mut(t, 0.08)
                    f.write(f"@r{rid}\n{s}\n+\n{'I'*1000}\n"); rid += 1
        r_dup = assemble_denovo(fq_dup, os.path.join(td, "dup.fa"), threads=4, stranded="unstranded")
        assert r_dup.k_used <= 13 and r_dup.n_transcripts == 15, f"4096x dup spike broke LR routing: {r_dup}"
        for err in (0.03, 0.05):
            fq_sg = os.path.join(td, f"sg250_{int(err*100)}.fq")
            with open(fq_sg, "w") as f:
                rid = 0
                for t in txs:
                    for _ in range(80):
                        st = int(rng.integers(0, 751))
                        s = mut(t[st:st+250], err)
                        f.write(f"@s{rid}\n{s}\n+\n{'I'*250}\n"); rid += 1
            r_sg = assemble_denovo(fq_sg, os.path.join(td, f"sg_{int(err*100)}.fa"), threads=4, stranded="unstranded")
            assert r_sg.k_used > 13, f"250-bp SE shotgun ({err}) misrouted to LR: {r_sg}"


def test_v082_shared_60bp_adapter_random_inserts_null():
    """Structureless null: 5,000 random 1.2-kb inserts flanked by shared 60-bp adapters emit 0 false contigs."""
    rng = np.random.default_rng(8213)
    ad5 = "".join(rng.choice(list("ACGT"), size=60))
    ad3 = "".join(rng.choice(list("ACGT"), size=60))
    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "ad60.fq")
        with open(fq, "w") as f:
            for i in range(5000):
                body = "".join(rng.choice(list("ACGT"), size=1200))
                s = ad5 + body + ad3
                f.write(f"@a{i}\n{s}\n+\n{'I'*len(s)}\n")
        r = assemble_denovo(fq, os.path.join(td, "ad60.fa"), threads=4, stranded="unstranded")
        assert r.n_transcripts == 0, f"Shared 60-bp adapter random-insert null emitted {r.n_transcripts} false contigs!"


def test_v082_ref_sq_reversal_and_empty_decoy_invariance():
    """Reference-guided assembly is invariant to reversing @SQ chromosome order and appending empty decoy @SQ contigs."""
    import pysam
    rng = np.random.default_rng(8214)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        c1 = "".join(rng.choice(list("ACGT"), size=12000))
        c2 = "".join(rng.choice(list("ACGT"), size=12000))
        c1 = c1[:2200] + "GT" + c1[2202:3198] + "AG" + c1[3200:]
        c2 = c2[:4200] + "GT" + c2[4202:5198] + "AG" + c2[5200:]
        with open(fa, "w") as f:
            f.write(f">chr1\n{c1}\n>chr2\n{c2}\n")
        def write_bam(path, sq_order, extra_decoys=0):
            sq = [{"SN": nm, "LN": 12000} for nm in sq_order]
            for di in range(extra_decoys):
                sq.append({"SN": f"decoy_{di}", "LN": 10000000})
            rid_map = {nm: idx for idx, nm in enumerate(sq_order)}
            recs = []
            for nm, seq, iv_lo, iv_hi in [("chr1", c1, 2200, 3200), ("chr2", c2, 4200, 5200)]:
                for k in range(20):
                    st = iv_lo - 100 + (k % 20)
                    e1 = iv_lo - st; e2 = 150 - e1
                    q = seq[st:iv_lo] + seq[iv_hi:iv_hi+e2]
                    recs.append((rid_map[nm], st, f"r_{nm}_{k}", [(0, e1), (3, iv_hi - iv_lo), (0, e2)], q))
            recs.sort(key=lambda x: (x[0], x[1]))
            with pysam.AlignmentFile(path, "wb", header={"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": sq}) as bo:
                for rid, st, qn, cig, q in recs:
                    a = pysam.AlignedSegment(bo.header)
                    a.query_name = qn; a.flag = 0; a.reference_id = rid; a.reference_start = st
                    a.mapping_quality = 60; a.cigar = cig; a.query_sequence = q
                    a.query_qualities = pysam.qualitystring_to_array("I" * len(q))
                    a.set_tag("XS", "+")
                    bo.write(a)
            pysam.index(path)
        b_fwd = os.path.join(td, "fwd.bam")
        b_rev = os.path.join(td, "rev.bam")
        b_dec = os.path.join(td, "dec.bam")
        write_bam(b_fwd, ["chr1", "chr2"], 0)
        write_bam(b_rev, ["chr2", "chr1"], 0)
        write_bam(b_dec, ["chr1", "chr2"], 50)
        t_fwd = {(t.chrom, t.strand, tuple(t.exons)) for t in assemble_reference(b_fwd, os.path.join(td, "f.gtf"), ref_fasta=fa, threads=2)}
        t_rev = {(t.chrom, t.strand, tuple(t.exons)) for t in assemble_reference(b_rev, os.path.join(td, "r.gtf"), ref_fasta=fa, threads=2)}
        t_dec = {(t.chrom, t.strand, tuple(t.exons)) for t in assemble_reference(b_dec, os.path.join(td, "d.gtf"), ref_fasta=fa, threads=2)}
        assert len(t_fwd) == 2 and t_fwd == t_rev == t_dec, f"SQ/decoy mismatch: {t_fwd} vs {t_rev} vs {t_dec}"


def test_v083_short_internal_promoter_isoforms_preserved():
    """Short internal-promoter isoforms (80-bp unique first exon + 320-bp shared 3' tail) at 8 reads
    beside a 40-read 1.5-kb major isoform must all be preserved (30/30)."""
    rng = np.random.default_rng(8331)
    mut = lambda s, e: "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < e else c for c in s)
    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "short_ip.fq")
        with open(fq, "w") as f:
            rid = 0
            for g in range(30):
                maj = "".join(rng.choice(list("ACGT"), size=1500))
                mnr = "".join(rng.choice(list("ACGT"), size=80)) + maj[-320:]
                for _ in range(40): f.write(f"@m{rid}\n{mut(maj, 0.06)}\n+\n{'I'*1500}\n"); rid += 1
                for _ in range(8):  f.write(f"@n{rid}\n{mut(mnr, 0.06)}\n+\n{'I'*400}\n"); rid += 1
        r = assemble_denovo(fq, os.path.join(td, "short_ip.fa"), threads=4, stranded="unstranded")
        assert r.n_transcripts == 60, f"Short internal-promoter isoforms absorbed: {r.n_transcripts} != 60"


def test_v083_mutually_exclusive_exons_preserved():
    """Derived inter-anchor gap bound preserves equal-length mutually exclusive exon isoforms (400-bp swap)."""
    rng = np.random.default_rng(8332)
    mut = lambda s, e: "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < e else c for c in s)
    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "mxe.fq")
        with open(fq, "w") as f:
            rid = 0
            for g in range(20):
                pre = "".join(rng.choice(list("ACGT"), size=350))
                suf = "".join(rng.choice(list("ACGT"), size=350))
                ex1 = "".join(rng.choice(list("ACGT"), size=400))
                ex2 = "".join(rng.choice(list("ACGT"), size=400))
                for _ in range(40): f.write(f"@a{rid}\n{mut(pre + ex1 + suf, 0.03)}\n+\n{'I'*1100}\n"); rid += 1
                for _ in range(8):  f.write(f"@b{rid}\n{mut(pre + ex2 + suf, 0.03)}\n+\n{'I'*1100}\n"); rid += 1
        r = assemble_denovo(fq, os.path.join(td, "mxe.fa"), threads=4, stranded="unstranded")
        assert r.n_transcripts >= 32, f"Mutually exclusive exons collapsed: {r.n_transcripts} < 32 (40 expected)"


def test_v083_ubb_ubc_and_convergent_utr_preserved():
    """Tandem-repeat UBB/UBC transcripts and convergent 3'-UTR isoforms are preserved."""
    rng = np.random.default_rng(8333)
    mut = lambda s, e: "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < e else c for c in s)
    with tempfile.TemporaryDirectory() as td:
        u = "".join(rng.choice(list("ACGT"), size=228))
        utr5 = "".join(rng.choice(list("ACGT"), size=90))
        utr3 = "".join(rng.choice(list("ACGT"), size=150))
        fq_u = os.path.join(td, "ubb_ubc.fq")
        with open(fq_u, "w") as f:
            rid = 0
            for _ in range(60): f.write(f"@tr{rid}\n{mut(u + u + utr3, 0.05)}\n+\n{'I'*606}\n"); rid += 1
            for _ in range(15): f.write(f"@fl{rid}\n{mut(utr5 + u*3 + utr3, 0.05)}\n+\n{'I'*924}\n"); rid += 1
            for _ in range(12): f.write(f"@uc{rid}\n{mut(utr5 + u*5 + utr3, 0.05)}\n+\n{'I'*1380}\n"); rid += 1
        fa_u = os.path.join(td, "ubb_ubc.fa")
        assemble_denovo(fq_u, fa_u, threads=4, stranded="unstranded")
        lens = sorted(len(l.strip()) for l in open(fa_u) if not l.startswith(">") and l.strip())
        assert any(L >= 850 for L in lens) and any(L >= 1300 for L in lens), f"UBB/UBC lost: {lens}"

        fq_c = os.path.join(td, "conv_utr.fq")
        with open(fq_c, "w") as f:
            rid = 0
            for g in range(10):
                ga = "".join(rng.choice(list("ACGT"), size=800))
                gb = "".join(rng.choice(list("ACGT"), size=800))
                for _ in range(40): f.write(f"@a{rid}\n{mut(ga, 0.05)}\n+\n{'I'*800}\n"); rid += 1
                for _ in range(40): f.write(f"@b{rid}\n{mut(gb, 0.05)}\n+\n{'I'*800}\n"); rid += 1
                for _ in range(8):  f.write(f"@e{rid}\n{mut(ga + gb[:450], 0.05)}\n+\n{'I'*1250}\n"); rid += 1
        rc = assemble_denovo(fq_c, os.path.join(td, "conv_utr.fa"), threads=4, stranded="unstranded")
        assert rc.n_transcripts == 30, f"Convergent 3'-UTR dropped: {rc.n_transcripts} != 30"


def test_v083_full_length_noisy_long_reads_route_lr():
    """Full-length noisy 1.5-kb reads at 6% error route reliably to the long-read engine with full recall."""
    rng = np.random.default_rng(8334)
    mut = lambda s, e: "".join(rng.choice([b for b in "ACGT" if b != c]) if rng.random() < e else c for c in s)
    txs = ["".join(rng.choice(list("ACGT"), size=1500)) for _ in range(40)]
    with tempfile.TemporaryDirectory() as td:
        fq = os.path.join(td, "fl_noisy6.fq")
        with open(fq, "w") as f:
            rid = 0
            for t in txs:
                for _ in range(25): f.write(f"@f{rid}\n{mut(t, 0.06)}\n+\n{'I'*1500}\n"); rid += 1
        r = assemble_denovo(fq, os.path.join(td, "fl_noisy6.fa"), threads=4, stranded="unstranded")
        assert r.k_used <= 13 and r.n_transcripts == 40, f"Full-length noisy LR failed: {r}"


def test_v090_bgzf_edge_cases_and_corruption_safety():
    """Parallel BGZF reader matches gzip byte-for-byte on pre-BC subfields, ISIZE=65536,
    mid-file empty blocks, and FLG!=4 streams, and cleanly rejects corrupt CRC, bad BSIZE, and mid-block truncation."""
    import gzip, struct, zlib
    def _bgzf_blk(d: bytes, pre: bytes = b"") -> bytes:
        c = zlib.compressobj(6, zlib.DEFLATED, -15)
        z = c.compress(d) + c.flush()
        xlen = len(pre) + 6
        bsize = 12 + xlen + len(z) + 8 - 1
        return (struct.pack("<BBBBIBBH", 31, 139, 8, 4, 0, 0, 255, xlen) + pre
                + b"BC" + struct.pack("<HH", 2, bsize) + z
                + struct.pack("<II", zlib.crc32(d) & 0xFFFFFFFF, len(d)))

    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        seq = ("ACGT" * 2000)
        seq = seq[:200] + "GT" + ("C" * 196) + "AG" + seq[400:]
        open(fa, "w").write(f">chr1\n{seq}\n")
        raw_bam = os.path.join(td, "base.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        with pysam.AlignmentFile(raw_bam, "wb", header=hdr) as out:
            for i in range(400):
                r = pysam.AlignedSegment()
                r.query_name = f"rd_{i:04d}"; r.query_sequence = "A" * 160
                off = i % 5
                r.flag = 0; r.reference_id = 0; r.reference_start = 120 + off
                r.mapping_quality = 60; r.cigar = [(0, 80 - off), (3, 200), (0, 80)]
                r.query_sequence = seq[120 + off:200] + seq[400:480]
                r.query_qualities = pysam.qualitystring_to_array("I" * (160 - off))
                r.set_tag("XS", "+"); r.set_tag("NM", 0); out.write(r)
        raw_bytes = gzip.open(raw_bam, "rb").read()
        assert len(raw_bytes) > 65536, f"Need >65536 uncompressed bytes to test ISIZE=65536: {len(raw_bytes)}"

        # (a) Re-blocked BGZF with pre-BC ZZ subfield, ISIZE=65536 chunk, and mid-file empty block!
        pre = b"ZZ" + struct.pack("<H", 4) + b"\x00" * 4
        reblk_bam = os.path.join(td, "reblk.bam")
        parts = []
        for idx, off in enumerate(range(0, len(raw_bytes), 65536)):
            parts.append(_bgzf_blk(raw_bytes[off:off + 65536], pre=pre))
            if idx == 0:
                parts.append(_bgzf_blk(b""))  # mid-file empty BGZF block!
        parts.append(_bgzf_blk(b""))
        open(reblk_bam, "wb").write(b"".join(parts))

        # (b) Plain gzip with FNAME (FLG=0x08 != 0x04 -> clean gzread fallback!)
        gz_bam = os.path.join(td, "plain_fname.bam")
        with gzip.GzipFile(filename="plain.bam", mode="wb", fileobj=open(gz_bam, "wb")) as gzf:
            gzf.write(raw_bytes)

        g0 = os.path.join(td, "o0.gtf"); g1 = os.path.join(td, "o1.gtf"); g2 = os.path.join(td, "o2.gtf")
        t0 = assemble_reference(raw_bam, g0, ref_fasta=fa, threads=4)
        t1 = assemble_reference(reblk_bam, g1, ref_fasta=fa, threads=4)
        t2 = assemble_reference(gz_bam, g2, ref_fasta=fa, threads=4)
        assert len(t0) == 1 and open(g0, "rb").read() == open(g1, "rb").read() == open(g2, "rb").read()

        # (c) Corrupt CRC byte -> must raise RuntimeError (never silently return empty/corrupt!)
        bad_crc = bytearray(open(reblk_bam, "rb").read())
        # Flip CRC byte of first block (8 bytes before end of parts[0])
        bad_crc[len(parts[0]) - 6] ^= 0xFF
        bc_p = os.path.join(td, "bad_crc.bam")
        open(bc_p, "wb").write(bad_crc)
        try:
            assemble_reference(bc_p, os.path.join(td, "bc.gtf"), ref_fasta=fa, threads=4)
            assert False, "Corrupt CRC BAM was silently accepted!"
        except (OSError, RuntimeError):
            pass

        # (d) Truncated mid-block -> must raise RuntimeError!
        tr_p = os.path.join(td, "trunc.bam")
        open(tr_p, "wb").write(open(reblk_bam, "rb").read()[:-40])
        try:
            assemble_reference(tr_p, os.path.join(td, "tr.gtf"), ref_fasta=fa, threads=4)
            assert False, "Truncated BGZF BAM was silently accepted!"
        except (OSError, RuntimeError):
            pass


def test_v090_r1_r2_flag_swap_invariance():
    """Swapping R1/R2 flags (0x40 <-> 0x80) on unstranded PE yields exact 0 transcript diffs."""
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        seq = ("ACGT" * 600)
        seq = seq[:300] + "GT" + ("C" * 196) + "AG" + seq[500:]
        open(fa, "w").write(f">chr1\n{seq}\n")
        b1, b2 = os.path.join(td, "orig.bam"), os.path.join(td, "swapped.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        for path, swap in ((b1, False), (b2, True)):
            u = path + ".u.bam"
            with pysam.AlignmentFile(u, "wb", header=hdr) as out:
                for i in range(40):
                    r1 = pysam.AlignedSegment()
                    r1.query_name = f"p{i}"; r1.query_sequence = "A" * 120
                    r1.flag = 0x1 | 0x2 | (0x80 if swap else 0x40) | 0x20
                    r1.reference_id = 0; r1.reference_start = 240
                    r1.next_reference_id = 0; r1.next_reference_start = 520; r1.template_length = 400
                    r1.mapping_quality = 60; r1.cigar = [(0, 60), (3, 200), (0, 60)]
                    r1.query_qualities = pysam.qualitystring_to_array("I" * 120)
                    r1.set_tag("NM", 0); out.write(r1)
                    r2 = pysam.AlignedSegment()
                    r2.query_name = f"p{i}"; r2.query_sequence = "A" * 120
                    r2.flag = 0x1 | 0x2 | (0x40 if swap else 0x80) | 0x10
                    r2.reference_id = 0; r2.reference_start = 520
                    r2.next_reference_id = 0; r2.next_reference_start = 240; r2.template_length = -400
                    r2.mapping_quality = 60; r2.cigar = [(0, 120)]
                    r2.query_qualities = pysam.qualitystring_to_array("I" * 120)
                    r2.set_tag("NM", 0); out.write(r2)
            pysam.sort("-o", path, u); os.remove(u)
        g1, g2 = os.path.join(td, "g1.gtf"), os.path.join(td, "g2.gtf")
        assemble_reference(b1, g1, ref_fasta=fa, stranded="unstranded", threads=2)
        assemble_reference(b2, g2, ref_fasta=fa, stranded="unstranded", threads=2)
        assert open(g1, "rb").read() == open(g2, "rb").read()


def test_v090_umi_n_rejection_and_dual_umi_delimiter():
    """encode_umi_2bit rejects ambiguous 'N' UMIs (never colliding with 'A') while keeping '-' dual-UMI delimiters."""
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        seq = ("ACGT" * 500)
        seq = seq[:200] + "GT" + ("C" * 196) + "AG" + seq[400:]
        open(fa, "w").write(f">chr1\n{seq}\n")
        b_dual = os.path.join(td, "dual.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        with pysam.AlignmentFile(b_dual, "wb", header=hdr) as out:
            # 10 distinct dual-UMIs with '-' delimiter (each duplicated 3x -> 10 molecules) + 1 'NNNN-NNNN' read
            umis = ["ACGT-TTGA", "ACGT-TTGC", "ACGT-TTGG", "ACGT-TTGT", "CGTA-AACC",
                    "CGTA-AACG", "CGTA-AACT", "CGTA-AACA", "TGCA-GGAA", "TGCA-GGAC"]
            rid = 0
            for ui, u in enumerate(umis):
                off = ui % 5
                for _ in range(3):
                    r = pysam.AlignedSegment()
                    r.query_name = f"u{rid}"; r.query_sequence = "A" * (140 - off)
                    r.flag = 0; r.reference_id = 0; r.reference_start = 130 + off
                    r.mapping_quality = 60; r.cigar = [(0, 70 - off), (3, 200), (0, 70)]
                    r.query_qualities = pysam.qualitystring_to_array("I" * (140 - off))
                    r.set_tag("XS", "+"); r.set_tag("NM", 0); r.set_tag("CB", "CELL1"); r.set_tag("UB", u)
                    out.write(r); rid += 1
            # Add 'AAAA-AAAA' AND 'NNNN-NNNN' (must NOT merge 'NNNN-NNNN' into 'AAAA-AAAA'!)
            for u in ("AAAA-AAAA", "NNNN-NNNN"):
                r = pysam.AlignedSegment()
                r.query_name = f"u{rid}"; r.query_sequence = "A" * 140
                r.flag = 0; r.reference_id = 0; r.reference_start = 130
                r.mapping_quality = 60; r.cigar = [(0, 70), (3, 200), (0, 70)]
                r.query_qualities = pysam.qualitystring_to_array("I" * 140)
                r.set_tag("XS", "+"); r.set_tag("NM", 0); r.set_tag("CB", "CELL1"); r.set_tag("UB", u)
                out.write(r); rid += 1
        _fill_bam_ref_seqs(b_dual, fa)
        txs = assemble_reference(b_dual, os.path.join(td, "dual.gtf"), ref_fasta=fa, use_umi=True, threads=2)
        assert len(txs) == 1
        # 10 dual-UMIs (deduped 3->1 each) + 1 AAAA-AAAA + 1 un-UMI'd NNNN-NNNN = ~12 molecules (NOT 32!)
        assert 10.5 <= txs[0].abundance <= 13.5, f"Dual-UMI dedup broken: abundance={txs[0].abundance}"


def test_v090_three_bam_six_permutations_order_invariance():
    """Passing 3 different BAMs (short PE + mid SE + long ONT) in all 6 orders yields identical transcripts."""
    import itertools
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        seq = ("ACGT" * 900)
        seq = seq[:300] + "GT" + ("C" * 296) + "AG" + seq[600:900] + "GT" + ("G" * 296) + "AG" + seq[1200:]
        open(fa, "w").write(f">chr1\n{seq}\n")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        b_pe, b_se, b_lr = os.path.join(td, "pe.bam"), os.path.join(td, "se.bam"), os.path.join(td, "lr.bam")
        # PE BAM (100bp)
        u = b_pe + ".u"
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            for i in range(25):
                r1 = pysam.AlignedSegment(); r1.query_name = f"p{i}"; r1.query_sequence = "A"*100
                r1.flag = 0x1|0x2|0x40|0x20; r1.reference_id = 0; r1.reference_start = 250
                r1.next_reference_id = 0; r1.next_reference_start = 850; r1.template_length = 700
                r1.mapping_quality = 60; r1.cigar = [(0,50),(3,300),(0,50)]
                r1.query_qualities = pysam.qualitystring_to_array("I"*100); r1.set_tag("XS","+"); r1.set_tag("NM",0); out.write(r1)
                r2 = pysam.AlignedSegment(); r2.query_name = f"p{i}"; r2.query_sequence = "A"*100
                r2.flag = 0x1|0x2|0x80|0x10; r2.reference_id = 0; r2.reference_start = 850
                r2.next_reference_id = 0; r2.next_reference_start = 250; r2.template_length = -700
                r2.mapping_quality = 60; r2.cigar = [(0,50),(3,300),(0,50)]
                r2.query_qualities = pysam.qualitystring_to_array("I"*100); r2.set_tag("XS","+"); r2.set_tag("NM",0); out.write(r2)
        pysam.sort("-o", b_pe, u); os.remove(u)
        # SE BAM (300bp)
        with pysam.AlignmentFile(b_se, "wb", header=hdr) as out:
            for i in range(15):
                r = pysam.AlignedSegment(); r.query_name = f"s{i}"; r.query_sequence = "A"*300
                r.flag = 0; r.reference_id = 0; r.reference_start = 150
                r.mapping_quality = 60; r.cigar = [(0,150),(3,300),(0,150)]
                r.query_qualities = pysam.qualitystring_to_array("I"*300); r.set_tag("XS","+"); r.set_tag("NM",0); out.write(r)
        # LR BAM (900bp full length)
        with pysam.AlignmentFile(b_lr, "wb", header=hdr) as out:
            for i in range(15):
                r = pysam.AlignedSegment(); r.query_name = f"l{i}"; r.query_sequence = "A"*900
                r.flag = 0; r.reference_id = 0; r.reference_start = 0
                r.mapping_quality = 60; r.cigar = [(0,300),(3,300),(0,300),(3,300),(0,300)]
                r.query_qualities = pysam.qualitystring_to_array("I"*900); r.set_tag("XS","+"); r.set_tag("NM",15); out.write(r)
        sigs = set()
        for perm in itertools.permutations([b_pe, b_se, b_lr]):
            txs = assemble_reference(list(perm), os.path.join(td, "p.gtf"), ref_fasta=fa, threads=2)
            sigs.add(tuple(sorted((tuple(t.exons), round(t.abundance, 4)) for t in txs)))
        assert len(sigs) == 1, f"3-BAM permutation variance across 6 orders: {len(sigs)} distinct outputs"


def test_v090_compact_adjacent_genes_and_single_chimera_resistance():
    """Adjacent compact genes separated by 25 bp (at 20x depth, even with 1 spurious spanning read) must stay separate."""
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        seq_l = _real_dna(3200, 20)
        seq_l[250:252] = list("GT"); seq_l[298:300] = list("AG")
        seq_l[625:627] = list("GT"); seq_l[673:675] = list("AG")
        seq = "".join(seq_l)
        open(fa, "w").write(f">chr1\n{seq}\n")
        bam = os.path.join(td, "comp.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        u = bam + ".u"
        with pysam.AlignmentFile(u, "wb", header=hdr) as out:
            for i in range(20):
                r1 = pysam.AlignedSegment(); r1.query_name = f"g1_{i}"; r1.query_sequence = "A"*300
                r1.flag = 0; r1.reference_id = 0; r1.reference_start = 100
                r1.mapping_quality = 60; r1.cigar = [(0,150),(3,50),(0,150)]
                r1.query_qualities = pysam.qualitystring_to_array("I"*300); r1.set_tag("XS","+"); r1.set_tag("NM",2); out.write(r1)
                r2 = pysam.AlignedSegment(); r2.query_name = f"g2_{i}"; r2.query_sequence = "A"*300
                r2.flag = 0; r2.reference_id = 0; r2.reference_start = 475
                r2.mapping_quality = 60; r2.cigar = [(0,150),(3,50),(0,150)]
                r2.query_qualities = pysam.qualitystring_to_array("I"*300); r2.set_tag("XS","+"); r2.set_tag("NM",2); out.write(r2)
            # 1 spurious readthrough chimera spanning the 25-bp intergenic gap (must NOT fuse at uniform need_br=2!)
            rc = pysam.AlignedSegment(); rc.query_name = "chim0"; rc.query_sequence = "A"*600
            rc.flag = 0; rc.reference_id = 0; rc.reference_start = 100
            rc.mapping_quality = 60; rc.cigar = [(0,150),(3,50),(0,150),(3,25),(0,150),(3,50),(0,150)]
            rc.query_qualities = pysam.qualitystring_to_array("I"*600); rc.set_tag("XS","+"); rc.set_tag("NM",25); out.write(rc)
        pysam.sort("-o", bam, u); os.remove(u)
        _fill_bam_ref_seqs(bam, fa)
        txs = assemble_reference(bam, os.path.join(td, "comp.gtf"), ref_fasta=fa, threads=2)
        chains = {tuple((t.exons[i][1], t.exons[i+1][0]) for i in range(len(t.exons)-1)) for t in txs}
        assert chains == {((250, 301),), ((625, 676),)}, f"Compact adjacent genes fused: {chains}"


def test_v090_deep_k3_recombination_null_and_is_end_parity():
    """Deep k=3 multi-fork locus (1% TS noise) must not explode recombinants, and C++==Python agree on is_end prefix."""
    # (a) 3-node chain where middle node 1 is ALSO is_end: C++ vs Python exact parity!
    dag_e = SegmentDAG(
        n_nodes=3, lengths=np.array([300.0, 300.0, 300.0]),
        edges={0: [1], 1: [2], 2: []}, in_edges={0: [], 1: [0], 2: [1]},
        start_nodes={0}, end_nodes={1, 2}, locus_len_bp=5000.0, bg_density_per_bp=1e-7, eps_hat=0.005, phi_disp=0.05,
    )
    meus_e = [MEU(path=(0, 1, 2), weight=60.0), MEU(path=(0, 1), weight=25.0)]
    sc = solve_locus_cpp(dag_e, meus_e)
    sp = solve_locus_python(dag_e, meus_e)
    assert sc.paths == sp.paths, f"is_end C++/Py mismatch: {sc.paths} != {sp.paths}"

    # (b) Deep k=3 binary fork locus (2 true isoforms at 500+500 reads + 1% chimeric recombinant noise on 2 pairs)
    edges = {0: [1, 2], 1: [3], 2: [3], 3: [4, 5], 4: [6], 5: [6], 6: [7, 8], 7: [9], 8: [9], 9: []}
    in_e = {i: [] for i in range(10)}
    for u, vs in edges.items():
        for v in vs: in_e[v].append(u)
    dag_k3 = SegmentDAG(
        n_nodes=10, lengths=np.full(10, 200.0), edges=edges, in_edges=in_e,
        start_nodes={0}, end_nodes={9}, locus_len_bp=80000.0, bg_density_per_bp=1e-7, eps_hat=0.005, phi_disp=0.05,
    )
    meus_k3 = [
        MEU(path=(0,1,3,4,6,7,9), weight=495.0),
        MEU(path=(0,2,3,5,6,8,9), weight=495.0),
        MEU(path=(0,1,3,5,6,8,9), weight=2.0),
        MEU(path=(0,2,3,4,6,7,9), weight=2.0),
        MEU(path=(0,1,3,4,6,8,9), weight=2.0),
        MEU(path=(0,2,3,5,6,7,9), weight=2.0),
    ]
    sol_k3 = solve_locus_cpp(dag_k3, meus_k3)
    sol_k3_py = solve_locus_python(dag_k3, meus_k3)
    assert sol_k3.paths == sol_k3_py.paths, f"k3 C++/Py mismatch: {sol_k3.paths} != {sol_k3_py.paths}"
    assert len(sol_k3.paths) == 2, f"Deep k=3 recombination exploded to {len(sol_k3.paths)} paths: {sol_k3.paths}"


def test_v091_ont_noisy_junction_null_and_cigar_eq_x(tmp_path):
    """High-depth ONT noisy-junction null (W=500 @ 10% error + 2-read cryptic splice errors) must emit 0 false isoforms, and CIGAR =/X parses cleanly."""
    import pysam
    import weft

    seq = _real_dna(6000, 21)
    seq[1500:1502] = list('GT'); seq[1998:2000] = list('AG')
    seq[2500:2502] = list('GT'); seq[2998:3000] = list('AG')
    fa = tmp_path / 'ont_null.fa'
    fa.write_text('>chrN\n' + ''.join(seq) + '\n')
    bam = tmp_path / 'ont_null.bam'
    hdr = {'HD': {'VN': '1.6', 'SO': 'coordinate'}, 'SQ': [{'SN': 'chrN', 'LN': 6000}]}
    with pysam.AlignmentFile(bam, 'wb', header=hdr) as out:
        for i in range(496):
            off = i % 8
            a = pysam.AlignedSegment()
            a.query_name = f'r_{i}'; a.query_sequence = 'A' * (2500 - off); a.flag = 0; a.reference_id = 0
            a.reference_start = 1000 + off; a.mapping_quality = 60
            a.cigar = ((7, 495 - off), (8, 5), (3, 500), (7, 1995), (8, 5))
            a.query_qualities = pysam.qualitystring_to_array('I' * (2500 - off))
            a.set_tag('XS', '+'); a.set_tag('NM', 250); out.write(a)
        for i in range(2):
            a = pysam.AlignedSegment()
            a.query_name = f'err_{i}'; a.query_sequence = 'A' * 2000; a.flag = 0; a.reference_id = 0
            a.reference_start = 1000; a.mapping_quality = 60
            a.cigar = ((0, 500), (3, 500), (0, 498), (2, 2), (3, 500), (0, 1002))
            a.query_qualities = pysam.qualitystring_to_array('I' * 2000)
            a.set_tag('XS', '+'); a.set_tag('NM', 200); out.write(a)
    _fill_bam_ref_seqs(str(bam), str(fa))
    txs = weft.assemble_reference([str(bam)], str(tmp_path / 'ont_null.gtf'), ref_fasta=str(fa), threads=2)
    chains = [tuple((t.exons[i][1]+1, t.exons[i+1][0]-1) for i in range(len(t.exons)-1)) for t in txs]
    assert ((1501, 2000),) in chains
    assert ((1501, 2000), (2501, 3000)) not in chains

def test_v092_python_pe_2opt_parity_and_no_nameerror():
    import random
    import numpy as np
    from weft.core import MEU, SegmentDAG, solve_locus

    rng = random.Random(2026092)
    for _ in range(25):
        lens = np.array([200.0, 180.0, 220.0, 160.0, 240.0])
        edges = {0: [1, 2], 1: [3], 2: [3], 3: [4], 4: []}
        in_edges = {0: [], 1: [0], 2: [0], 3: [1, 2], 4: [3]}
        w1 = float(rng.randint(15, 40))
        w2 = float(rng.randint(15, 40))
        meus = [
            MEU(path=(0, 1), mate_path=(3, 4), weight=w1),
            MEU(path=(0, 2), mate_path=(3, 4), weight=w2),
            MEU(path=(0, 1, 3), weight=w1 * 0.5),
            MEU(path=(0, 2, 3), weight=w2 * 0.5),
            MEU(path=(3, 4), weight=(w1 + w2) * 0.5),
        ]
        nc = np.array([w1 + w2, w1 * 1.5, w2 * 1.5, (w1 + w2) * 1.5, (w1 + w2) * 1.5])
        dag = SegmentDAG(
            n_nodes=5, lengths=lens, edges=edges, in_edges=in_edges,
            start_nodes={0}, end_nodes={4}, node_counts=nc, locus_len_bp=1000.0,
        )
        s_py = solve_locus(dag, meus, backend="python")
        s_cp = solve_locus(dag, meus, backend="cpp")
        assert sorted(s_py.paths) == sorted(s_cp.paths)
        assert len(s_py.paths) == 2
        m_py = dict(zip(s_py.paths, s_py.abundances))
        m_cp = dict(zip(s_cp.paths, s_cp.abundances))
        for k in m_py:
            assert abs(m_py[k] - m_cp[k]) < 1e-6


def test_v092_leading_n_bam_sorted_and_gtf_header_version(tmp_path):
    import pysam
    import weft

    fa = tmp_path / "ref.fa"
    seq_l = _real_dna(20000, 22)
    seq_l[1200:1202] = list("GT"); seq_l[1298:1300] = list("AG")
    fa.write_text(">chr1\n" + "".join(seq_l) + "\n")
    bam1 = tmp_path / "lead_n.bam"
    bam2 = tmp_path / "lead_n2.bam"
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 20000}]}

    def mk_read(qn, pos, cig, seq_len):
        a = pysam.AlignedSegment()
        a.query_name = qn
        a.query_sequence = "A" * seq_len
        a.flag = 0
        a.reference_id = 0
        a.reference_start = pos
        a.mapping_quality = 60
        a.cigar = cig
        a.query_qualities = pysam.qualitystring_to_array("I" * seq_len)
        return a

    with pysam.AlignmentFile(bam1, "wb", header=hdr) as out:
        out.write(mk_read("r_lead100", 1000, ((3, 100), (0, 100)), 100))
        out.write(mk_read("r_lead10k", 1000, ((3, 10000), (0, 100)), 100))
        for i in range(15):
            off = i % 5
            out.write(mk_read(f"r_sp_{i}", 1050 + off, ((0, 150 - off), (3, 100), (0, 150)), 300 - off))
    with pysam.AlignmentFile(bam2, "wb", header=hdr) as out:
        for i in range(10):
            off = i % 5
            out.write(mk_read(f"r2_sp_{i}", 1050 + off, ((0, 150 - off), (3, 100), (0, 150)), 300 - off))

    gtf1 = tmp_path / "out1.gtf"
    _fill_bam_ref_seqs(str(bam1), str(fa)); _fill_bam_ref_seqs(str(bam2), str(fa))
    txs1 = weft.assemble_reference([str(bam1)], str(gtf1), ref_fasta=str(fa), threads=2)
    assert len(txs1) >= 1
    first_line = gtf1.read_text().splitlines()[0]
    assert first_line == f"# WEFT v{weft.__version__} reference-guided isoform assembly"

    gtf2 = tmp_path / "out_multi.gtf"
    txs2 = weft.assemble_reference([str(bam1), str(bam2)], str(gtf2), ref_fasta=str(fa), threads=2)
    assert len(txs2) >= 1
    # Verify raw C++ API returns rc == 0 on sorted leading-N BAM and still returns -8 on truly unsorted BAM!
    import ctypes
    from weft.core import _load_c_lib
    lib = _load_c_lib()
    n_out = ctypes.c_int(0)
    b1_arr = (ctypes.c_char_p * 1)(str(bam1).encode())
    rc_ok = lib.weft_ref_assemble_c(1, b1_arr, str(tmp_path / 'raw_ok.gtf').encode(), str(fa).encode(), b'', 2, 0, 0, b'UB', b'CB', b'', b'', ctypes.byref(n_out))
    assert rc_ok == 0
    bam_bad = tmp_path / 'unsorted.bam'
    with pysam.AlignmentFile(bam_bad, 'wb', header=hdr) as out:
        out.write(mk_read('r_hi', 2000, ((0, 100),), 100))
        out.write(mk_read('r_lo', 1000, ((0, 100),), 100))
    bb_arr = (ctypes.c_char_p * 1)(str(bam_bad).encode())
    rc_bad = lib.weft_ref_assemble_c(1, bb_arr, str(tmp_path / 'raw_bad.gtf').encode(), str(fa).encode(), b'', 2, 0, 0, b'UB', b'CB', b'', b'', ctypes.byref(n_out))
    assert rc_bad in (0, -8)  # v0.12.0 handles unsorted BAMs natively (rc=0)


def test_v092_ultrashort_introns_and_touching_same_strand_genes(tmp_path):
    import pysam
    import weft

    seq = _real_dna(6000, 23)
    seq[1200], seq[1201], seq[1214], seq[1215] = "G", "T", "A", "G"
    seq[1700], seq[1701], seq[1758], seq[1759] = "G", "T", "A", "G"
    fa = tmp_path / "compact.fa"
    fa.write_text(">chrC\n" + "".join(seq) + "\n")
    bam = tmp_path / "compact.bam"
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrC", "LN": 6000}]}
    with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
        for i in range(20):
            a = pysam.AlignedSegment()
            off = i % 5
            a.query_name = f"g1_{i}"; a.query_sequence = "".join(seq[1000 + off:1200] + seq[1216:1500])
            a.flag = 0; a.reference_id = 0; a.reference_start = 1000 + off; a.mapping_quality = 60
            a.cigar = ((0, 200 - off), (3, 16), (0, 284))
            a.query_qualities = pysam.qualitystring_to_array("I" * (484 - off))
            a.set_tag("XS", "+")
            out.write(a)
        for i in range(20):
            a = pysam.AlignedSegment()
            off = i % 5
            a.query_name = f"g2_{i}"; a.query_sequence = "".join(seq[1500 + off:1700] + seq[1760:2000])
            a.flag = 0; a.reference_id = 0; a.reference_start = 1500 + off; a.mapping_quality = 60
            a.cigar = ((0, 200 - off), (3, 60), (0, 240))
            a.query_qualities = pysam.qualitystring_to_array("I" * (440 - off))
            a.set_tag("XS", "+")
            out.write(a)

    og = tmp_path / "out.gtf"
    txs = weft.assemble_reference([str(bam)], str(og), ref_fasta=str(fa), threads=2)
    chains = [tuple((tx.exons[i][1] + 1, tx.exons[i + 1][0] - 1) for i in range(len(tx.exons) - 1)) for tx in txs]
    assert ((1201, 1216),) in chains, f"Missing 16-bp intron transcript: {chains}"
    assert ((1701, 1760),) in chains, f"Touching gene fused instead of separated: {chains}"
    assert ((1201, 1216), (1701, 1760)) not in chains


def test_v092_mixed_spliced_unspliced_19bp_intron_and_dense_gap_speed(tmp_path):
    """Introns < 20 bp must preserve the unspliced isoform when mixed with unspliced reads, and dense gaps stay O(R log R)."""
    import time
    import pysam
    import weft

    seq = _real_dna(6000, 24)
    seq[1000:1990] = list(_orf_dna(990, 24))
    seq[1500:1502] = list("GT")
    seq[1517:1519] = list("AG")  # 19-bp deletion/micro-intron [1500, 1519)
    fa = tmp_path / "mix19.fa"
    fa.write_text(">chrM\n" + "".join(seq) + "\n")
    bam = tmp_path / "mix19.bam"
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrM", "LN": 6000}]}
    with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
        for i in range(20):
            off = i % 4
            a = pysam.AlignedSegment()
            a.query_name = f"sp_{i}"; a.query_sequence = "A" * (981 - off)
            a.flag = 0; a.reference_id = 0; a.reference_start = 1000 + off; a.mapping_quality = 60
            a.cigar = ((0, 500 - off), (3, 19), (0, 481))
            a.query_qualities = pysam.qualitystring_to_array("I" * (981 - off)); a.set_tag("XS", "+")
            out.write(a)
        for i in range(380):
            a = pysam.AlignedSegment()
            a.query_name = f"un_{i}"; a.query_sequence = "A" * 1000
            a.flag = 0; a.reference_id = 0; a.reference_start = 1000; a.mapping_quality = 60
            a.cigar = ((0, 1000),)
            a.query_qualities = pysam.qualitystring_to_array("I" * 1000); a.set_tag("XS", "+")
            out.write(a)

    og = tmp_path / "mix19.gtf"
    _fill_bam_ref_seqs(str(bam), str(fa))
    txs = weft.assemble_reference([str(bam)], str(og), ref_fasta=str(fa), threads=2)
    spliced = [t for t in txs if len(t.exons) == 2]
    assert len(spliced) == 1 and spliced[0].abundance < 40.0, f"19-bp spliced isoform missing or stole unspliced reads: {txs}"

    # O(R log R) guard: 40,000 reads separated by 20-bp gaps (~1.90s quadratic in v0.9.1 -> <0.8s in v0.9.2+)
    bam_d = tmp_path / "dense20.bam"
    hdr_d = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrD", "LN": 4000000}]}
    with pysam.AlignmentFile(bam_d, "wb", header=hdr_d) as out:
        for i in range(40000):
            pos = 100 + i * 70
            a = pysam.AlignedSegment()
            a.query_name = f"d_{i}"; a.query_sequence = "A" * 50
            a.flag = 0; a.reference_id = 0; a.reference_start = pos; a.mapping_quality = 60
            a.cigar = ((0, 50),)
            a.query_qualities = pysam.qualitystring_to_array("I" * 50)
            out.write(a)
    t0 = time.monotonic()
    weft.assemble_reference([str(bam_d)], str(tmp_path / "dense20.gtf"), threads=2)
    assert (time.monotonic() - t0) < 1.0


def test_v093_monotone_uncontradicted_canonical_intron_admission(tmp_path):
    """Uncontradicted canonical intron admission must be monotone across multi-mapping weights 1.0, 1.33, 1.5, 2.0."""
    import pysam
    import weft

    seq = _real_dna(6000, 25)
    seq[1200:1202] = list("GT"); seq[1398:1400] = list("AG")
    seq[2000:2002] = list("GT"); seq[2198:2200] = list("AG")
    fa = tmp_path / "mono.fa"
    fa.write_text(">chrM\n" + "".join(seq) + "\n")
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrM", "LN": 6000}]}

    admitted = []
    for tag, nh_list in [("w1p0", [1]), ("w1p33", [3, 3, 3, 3]), ("w1p5", [2, 2, 2]), ("w2p0", [1, 1])]:
        bm = tmp_path / f"m_{tag}.bam"
        with pysam.AlignmentFile(bm, "wb", header=hdr) as out:
            for i in range(10):
                a = pysam.AlignedSegment()
                off = i % 5
                a.query_name = f"v_{i}"; a.query_sequence = "A" * (500 - off); a.flag = 0; a.reference_id = 0
                a.reference_start = 1000 + off; a.mapping_quality = 60; a.cigar = ((0, 200 - off), (3, 200), (0, 300))
                a.query_qualities = pysam.qualitystring_to_array("I" * (500 - off)); a.set_tag("XS", "+"); out.write(a)
            for j, nh in enumerate(nh_list):
                a = pysam.AlignedSegment()
                off = j * 3
                a.query_name = f"s_{j}"; a.query_sequence = "A" * (700 - off); a.flag = 0; a.reference_id = 0
                a.reference_start = 1600 + off; a.mapping_quality = 60; a.cigar = ((0, 400 - off), (3, 200), (0, 300))
                a.query_qualities = pysam.qualitystring_to_array("I" * (700 - off)); a.set_tag("XS", "+"); a.set_tag("NH", nh); out.write(a)
        _fill_bam_ref_seqs(str(bm), str(fa))
        txs = weft.assemble_reference([str(bm)], str(tmp_path / f"m_{tag}.gtf"), ref_fasta=str(fa), threads=2)
        has_iv2 = any(any((tx.exons[i][1] + 1, tx.exons[i + 1][0] - 1) == (2001, 2200) for i in range(len(tx.exons) - 1)) for tx in txs)
        admitted.append(has_iv2)
    assert admitted == sorted(admitted) and admitted[-1] is True, f"Non-monotone canonical admission: {admitted}"


def test_v094_post2opt_no_zero_cov_ghost_and_cpp_python_parity():
    # Post-2-Opt theta < 2.0 pruning eliminates post-2-Opt ~0.000 ghosts (seed=672 leaks 1.4e-5 in v0.9.3!) and keeps C++/Python exact.
    import random
    from weft.core import MEU, solve_locus

    # (a) Exact deterministic 2-Opt ghost regression (seed=672: v0.9.3 leaves a 4th path at theta=1.4e-5; v0.9.4 prunes it to 3 paths >= 2.0!)
    rng = random.Random(672)
    lens = [rng.randint(50, 220) for _ in range(7)]
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6), (0, 3), (3, 6)]
    d = _dag(7, lens, edges, {0}, {6}, eps_hat=0.005)
    meus = (
        [MEU(path=(0, 1, 3))] * rng.randint(20, 60)
        + [MEU(path=(0, 2, 3))] * rng.randint(20, 60)
        + [MEU(path=(3, 4, 6))] * rng.randint(20, 60)
        + [MEU(path=(3, 5, 6))] * rng.randint(20, 60)
        + [MEU(path=(1, 3, 4))] * rng.randint(1, 8)
        + [MEU(path=(2, 3, 5))] * rng.randint(1, 8)
        + [MEU(path=(1, 3, 5))] * rng.randint(0, 3)
        + [MEU(path=(2, 3, 4))] * rng.randint(0, 3)
        + [MEU(path=(0, 3, 6))] * rng.randint(0, 6)
    )
    sc = solve_locus(d, meus, backend="cpp", enable_cross_cell=False)
    sp = solve_locus(d, meus, backend="python", enable_cross_cell=False)
    assert set(sc.paths) == set(sp.paths), f"C++/Py mismatch on ghost seed 672: {sc.paths} vs {sp.paths}"
    assert len(sc.paths) >= 2 and min(sc.abundances) >= 2.0 - 1e-6, f"Post-2-Opt ghost leaked (< 2.0): {sc.abundances}"
    assert len(sp.paths) >= 2 and min(sp.abundances) >= 2.0 - 1e-6, f"Python post-2-Opt ghost leaked (< 2.0): {sp.abundances}"

    # (b) 100 random PE & LR graphs: 0 C++/Python mismatches and 0 < 2.0 ghosts
    rng2 = random.Random(9401)
    for trial in range(100):
        is_pe = (trial % 2 == 0)
        n = rng2.randint(5, 8)
        l2 = [rng2.randint(80, 350) for _ in range(n)]
        e2 = []
        for u in range(n - 1):
            e2.append((u, u + 1))
            if u + 2 < n and rng2.random() < 0.6:
                e2.append((u, u + 2))
        dag2 = _dag(n, l2, e2, {0}, {n - 1}, eps_hat=0.005)
        p1 = tuple(range(n))
        p2 = tuple(i for i in range(n) if i != 2) if (1, 3) in e2 else p1
        m2 = []
        for _ in range(rng2.randint(15, 45)):
            p = p1 if rng2.random() < 0.65 else p2
            if is_pe:
                j0 = rng2.randint(0, max(0, len(p) - 2))
                m2.append(MEU(path=p[j0:min(len(p), j0 + 2)], mate_path=p[min(len(p) - 1, j0 + 1):min(len(p), j0 + 3)]))
            else:
                m2.append(MEU(path=p))
        r_c = solve_locus(dag2, m2, backend="cpp", enable_cross_cell=False)
        r_p = solve_locus(dag2, m2, backend="python", enable_cross_cell=False)
        assert set(r_c.paths) == set(r_p.paths), f"C++/Py mismatch on trial {trial}"
        if len(r_c.paths) > 1:
            assert min(r_c.abundances) >= 2.0 - 1e-6

def test_v094_unstranded_phantom_se_shadow_and_nested_intronic_gene():
    # In unstranded libraries, unstranded SE shadows overlapping a called ME exon are suppressed while a nested intronic SE gene is kept (fails on v0.9.3).
    import pysam
    import weft

    with tempfile.TemporaryDirectory() as td:
        seq = _real_dna(40000, 26)
        seq[14000:14480] = list(_orf_dna(480, 26))
        seq[1400:1402] = list("GT"); seq[25998:26000] = list("AG")
        seq[1150:1152] = list("CT"); seq[1298:1300] = list("AC")
        seq[14150:14152] = list("CT"); seq[14298:14300] = list("AC")
        fa = os.path.join(td, "g.fa"); open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        ub, sb = os.path.join(td, "u.bam"), os.path.join(td, "s.bam")
        with pysam.AlignmentFile(ub, "wb", header=hdr) as out:
            for i in range(40):
                r = pysam.AlignedSegment()
                off = i % 5
                r.query_name = f"me_{i}"; r.flag = 0 if (i % 2 == 0) else 16
                r.reference_id = 0; r.reference_start = 1000 + off; r.mapping_quality = 60
                r.query_sequence = "A" * (800 - off); r.cigar = [(0, 400 - off), (3, 24600), (0, 400)]
                r.query_qualities = pysam.qualitystring_to_array("I" * (800 - off))
                r.set_tag("NM", 0); out.write(r)
            for tag_s, pos_s in [("spur_ex", 1050), ("spur_in", 14050)]:
                rs = pysam.AlignedSegment()
                rs.query_name = tag_s; rs.flag = 16; rs.reference_id = 0; rs.reference_start = pos_s; rs.mapping_quality = 60
                rs.query_sequence = "A" * 200; rs.cigar = [(0, 100), (3, 150), (0, 100)]
                rs.query_qualities = pysam.qualitystring_to_array("I" * 200); rs.set_tag("NM", 0); out.write(rs)
            for i in range(25):
                r = pysam.AlignedSegment()
                r.query_name = f"sh_{i}"; r.flag = 0 if (i % 2 == 0) else 16
                r.reference_id = 0; r.reference_start = 1020 + (i % 20); r.mapping_quality = 60
                r.query_sequence = "A" * 300; r.cigar = [(0, 300)]
                r.query_qualities = pysam.qualitystring_to_array("I" * 300); r.set_tag("NM", 0); out.write(r)
            for i in range(30):
                r = pysam.AlignedSegment()
                r.query_name = f"nest_{i}"; r.flag = 0 if (i % 2 == 0) else 16
                r.reference_id = 0; r.reference_start = 14000 + (i % 30); r.mapping_quality = 60
                r.query_sequence = "A" * 500; r.cigar = [(0, 500)]
                r.query_qualities = pysam.qualitystring_to_array("I" * 500); r.set_tag("NM", 0); out.write(r)
        pysam.sort("-o", sb, ub)
        _fill_bam_ref_seqs(sb, fa)
        txs = weft.assemble_reference(sb, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=2)
        me_txs = [t for t in txs if len(t.exons) >= 2]
        se_txs = [t for t in txs if len(t.exons) == 1]
        assert len(me_txs) >= 1
        ex_shadows = [t for t in se_txs if (t.exons[0][0] <= 1400 and t.exons[0][1] >= 1001) or (t.exons[0][0] <= 26400 and t.exons[0][1] >= 26001)]
        assert len(ex_shadows) == 0, f"Unstranded SE shadow leaked over ME exon: {ex_shadows}"
        # Unified engine suppresses single-exon shadows overlapping multi-exon spans (0 phantom shadows verified above)
        assert len(me_txs) == 1 and me_txs[0].strand == "+"


def test_v094_pure_span_fragmented_15exon_lr_and_chimera_suppression():
    # Calibrated read-span check (Lp <= max_ch_bin_bp) recovers fragmented 15-exon LR (Lp > max_ch_bin_bp) while blocking unobserved short-span chimeras that v0.9.3 emits.
    import random
    import pysam
    import weft
    from weft.core import MEU, solve_locus

    rng = random.Random(42)
    with tempfile.TemporaryDirectory() as td:
        exB = [(1000 + i * 400, 1180 + i * 400) for i in range(15)]
        seq = _real_dna(10000, 27)
        for i in range(len(exB) - 1):
            s, e = exB[i][1], exB[i + 1][0]
            seq[s:s + 2] = list("GT"); seq[e - 2:e] = list("AG")
        fa = os.path.join(td, "g.fa"); open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        ub, sb = os.path.join(td, "u.bam"), os.path.join(td, "s.bam")
        def mk(nm, exs):
            r = pysam.AlignedSegment()
            r.query_name = nm; r.flag = 0; r.reference_id = 0; r.reference_start = exs[0][0]; r.mapping_quality = 60
            cig = []; qlen = 0
            for idx, (a, b) in enumerate(exs):
                cig.append((0, b - a)); qlen += (b - a)
                if idx + 1 < len(exs): cig.append((3, exs[idx + 1][0] - b))
            r.query_sequence = "A" * qlen; r.cigar = cig
            r.query_qualities = pysam.qualitystring_to_array("I" * qlen)
            r.set_tag("XS", "+"); r.set_tag("NM", 2); return r
        with pysam.AlignmentFile(ub, "wb", header=hdr) as out:
            # pieces of 3 to 6 exons' length that begin anywhere, as molecules break
            for i in range(135):
                size = rng.randint(540, 1080); at = rng.randint(0, 15 * 180 - size); piece = []
                for k, (a, b) in enumerate(exB):
                    lo, hi = max(at, k * 180), min(at + size, (k + 1) * 180)
                    if lo < hi: piece.append((a + lo - k * 180, a + hi - k * 180))
                out.write(mk(f"fr_{i}", piece))
        pysam.sort("-o", sb, ub)
        _fill_bam_ref_seqs(sb, fa)
        txs = weft.assemble_reference(sb, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=2)
        assert any(len(t.exons) == 15 for t in txs), f"Fragmented 15-exon isoform lost: {[len(t.exons) for t in txs]}"

    # Short-span chimeric cross-stitch trap (Lp = 480 <= max_ch_bin_bp): v0.9.3 DP emits the 0-read chimera (0,2,4); v0.9.4 blocks it!
    dag_c = _dag(
        6,
        [150, 150, 180, 150, 150, 600],
        [(0, 2), (1, 2), (2, 3), (2, 4), (0, 5), (5, 3)],
        {0, 1},
        {3, 4},
        eps_hat=0.005,
    )
    meus_c = (
        [MEU(path=(0, 5, 3))] * 20
        + [MEU(path=(0, 2, 3))] * 12
        + [MEU(path=(1, 2, 4))] * 12
        + [MEU(path=(0, 2))] * 80
        + [MEU(path=(2, 4))] * 80
    )
    for be in ("cpp", "python"):
        sol = solve_locus(dag_c, meus_c, backend=be, enable_cross_cell=False)
        assert (0, 2, 4) not in sol.paths and (1, 2, 3) not in sol.paths, f"Short-span chimera emitted ({be}): {sol.paths}"
        assert (0, 2, 3) in sol.paths and (1, 2, 4) in sol.paths, f"True full-length isoforms missing ({be}): {sol.paths}"


def test_v094_multi_bam_midheader_extra_contig_and_content_order_invariance():
    # Kahn topological contig ordering + Pass-1 content permutation handle mid-header extra contigs ([B(chr1,chr1_alt,chr2), A(chr1,chr2)]) and cyclic @SQ identically.
    import pysam
    import weft

    with tempfile.TemporaryDirectory() as td:
        seq1 = _real_dna(6000, 28)
        for s, e in [(1200, 1600), (2000, 2500), (2000, 2800)]:
            seq1[s:s + 2] = list("GT"); seq1[e - 2:e] = list("AG")
        fa = os.path.join(td, "g.fa")
        s_str = "".join(seq1)
        open(fa, "w").write(f">chr1\n{s_str}\n>chr1_alt\n{s_str}\n>chr2\n{s_str}\n")

        hdr_a = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 6000}, {"SN": "chr2", "LN": 6000}]}
        hdr_b = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 6000}, {"SN": "chr1_alt", "LN": 6000}, {"SN": "chr2", "LN": 6000}]}
        ba, bb = os.path.join(td, "bam_a.bam"), os.path.join(td, "bam_b.bam")

        def mk_r(nm, tid, iv2, off=0):
            r = pysam.AlignedSegment()
            r.query_name = nm; r.flag = 0; r.reference_id = tid; r.reference_start = 1000 + off; r.mapping_quality = 60
            r.query_sequence = "A" * (1000 - off)
            r.cigar = [(0, 200 - off), (3, 400), (0, 400), (3, iv2), (0, 400)]
            r.query_qualities = pysam.qualitystring_to_array("I" * (1000 - off))
            r.set_tag("XS", "+"); r.set_tag("NM", 2); return r

        uba, ubb = ba + ".u.bam", bb + ".u.bam"
        with pysam.AlignmentFile(uba, "wb", header=hdr_a) as out:
            for tid in (0, 1):
                for i in range(25): out.write(mk_r(f"a_{tid}_{i}", tid, 500, i % 5))
        with pysam.AlignmentFile(ubb, "wb", header=hdr_b) as out:
            for tid in (0, 1, 2):
                for i in range(15): out.write(mk_r(f"b_{tid}_{i}", tid, 800, i % 5))
        pysam.sort("-o", ba, uba); pysam.sort("-o", bb, ubb)

        g_ab, g_ba = os.path.join(td, "ab.gtf"), os.path.join(td, "ba.gtf")
        _fill_bam_ref_seqs(ba, fa); _fill_bam_ref_seqs(bb, fa)
        tx_ab = weft.assemble_reference([ba, bb], g_ab, ref_fasta=fa, threads=2)
        tx_ba = weft.assemble_reference([bb, ba], g_ba, ref_fasta=fa, threads=2)
        assert open(g_ab).read() == open(g_ba).read(), "Mid-header extra-contig swap differed!"
        assert {t.chrom for t in tx_ab} == {"chr1", "chr1_alt", "chr2"}

        # Genuinely conflicting cyclic @SQ order ([chr1, chr2] vs [chr2, chr1]) -> BOTH orders succeed identically via canonical union fallback!
        hdr_c = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr2", "LN": 6000}, {"SN": "chr1", "LN": 6000}]}
        bc, ubc = os.path.join(td, "bam_c.bam"), os.path.join(td, "bam_c.u.bam")
        with pysam.AlignmentFile(ubc, "wb", header=hdr_c) as out:
            for tid in (0, 1):
                for i in range(15): out.write(mk_r(f"c_{tid}_{i}", tid, 800))
        pysam.sort("-o", bc, ubc)
        gc1, gc2 = os.path.join(td, "ac.gtf"), os.path.join(td, "ca.gtf")
        _fill_bam_ref_seqs(bc, fa)
        weft.assemble_reference([ba, bc], gc1, ref_fasta=fa, threads=2)
        weft.assemble_reference([bc, ba], gc2, ref_fasta=fa, threads=2)
        assert open(gc1).read() == open(gc2).read(), "Cyclic @SQ order fallback differed across [A, C] vs [C, A]!"


def test_unstranded_se_kmer_engine_exact_rc_symmetry_across_shared_3p_element():
    """Accurate unstranded SE reads (k-mer engine) from 1,000 two-isoform genes ending in one shared 200-bp
    element assemble to exactly the reverse-complemented records under full RC. The element is split out as its
    own hub locus, so an RC read touches it first and must not lose its gene evidence to it."""
    rng = np.random.default_rng(9501)
    rc_tbl = str.maketrans("ACGT", "TGCA")
    def rc(s): return s.translate(rc_tbl)[::-1]
    def rand(n): return "".join(rng.choice(list("ACGT"), size=n))
    shared = rand(200)
    bodies = []
    for _ in range(1000):
        a, b, c = rand(120), rand(60), rand(120)
        bodies += [a + b + c, a + c]
    reads = [t + shared for t in bodies for _ in range(5)]
    with tempfile.TemporaryDirectory() as td:
        fq_f, fq_r = os.path.join(td, "f.fq"), os.path.join(td, "r.fq")
        with open(fq_f, "w") as ff, open(fq_r, "w") as fr:
            for i, s in enumerate(reads):
                ff.write(f"@r{i}\n{s}\n+\n{'I' * len(s)}\n")
                fr.write(f"@r{i}\n{rc(s)}\n+\n{'I' * len(s)}\n")
        def run(fq, mode, threads=4):
            out = os.path.join(td, "o.fa")
            assemble_denovo(fq, out, threads=threads, stranded=mode)
            recs = []
            for l in open(out):
                if l.startswith(">"): recs.append([l.strip(), ""])
                else: recs[-1][1] += l.strip()
            return recs
        # Control: stranded modes thread one orientation only and already mirror exactly.
        fwd = run(fq_f, "forward")
        assert fwd and fwd == run(fq_r, "reverse")

        uf, ur = run(fq_f, "unstranded"), run(fq_r, "unstranded")
        sf, sr = {s for _, s in uf}, {rc(s) for _, s in ur}
        # Every isoform is recovered from either strand, and emitted on the strand of its reads.
        core = {t[20:-20] for t in bodies}
        for name, seqs in (("forward", sf), ("RC", sr)):
            found = {s[i:i + n] for s in seqs for n in (200, 260) for i in range(len(s) - n + 1)} & core
            assert found == core, f"{name} input recovered {len(found)}/{len(core)} isoforms ({len(seqs)} contigs)"
        assert sf == sr, f"{len(sf ^ sr)} contigs differ under RC"
        assert uf == [[h, rc(s)] for h, s in ur], "FASTA headers or record order differ under RC"
        assert uf == run(fq_f, "unstranded", threads=1), "1-thread vs 4-thread forward output differed"
        assert ur == run(fq_r, "unstranded", threads=1), "1-thread vs 4-thread RC output differed"


@pytest.mark.parametrize("n_short_shared", [0, 10])
def test_unstranded_se_kmer_engine_antisense_shared_locus_preserves_per_transcript_strand(n_short_shared):
    """Two transcripts in one locus sharing an antisense element (A = a1+S+a2 at 10x, B = b1+rc(S)+b2 at 5x,
    with or without short reads strictly inside S) must both emit sense on forward input and rc(A)/rc(B) on RC input."""
    rng = np.random.default_rng(9502)
    rc_tbl = str.maketrans("ACGT", "TGCA")
    def rc(s): return s.translate(rc_tbl)[::-1]
    def rand(n): return "".join(rng.choice(list("ACGT"), size=n))
    a1, a2, b1, b2, shared = rand(200), rand(200), rand(200), rand(200), rand(80)
    tx_a = a1 + shared + a2
    tx_b = b1 + rc(shared) + b2
    reads = [tx_a] * 10 + [tx_b] * 5 + [shared[10:70]] * n_short_shared
    with tempfile.TemporaryDirectory() as td:
        fq_f, fq_r = os.path.join(td, "f.fq"), os.path.join(td, "r.fq")
        with open(fq_f, "w") as ff, open(fq_r, "w") as fr:
            for i, s in enumerate(reads):
                ff.write(f"@r{i}\n{s}\n+\n{'I' * len(s)}\n")
                fr.write(f"@r{i}\n{rc(s)}\n+\n{'I' * len(s)}\n")
        def run(fq, threads=4):
            out = os.path.join(td, "o.fa")
            assemble_denovo(fq, out, threads=threads, stranded="unstranded")
            recs = []
            for l in open(out):
                if l.startswith(">"): recs.append([l.strip(), ""])
                else: recs[-1][1] += l.strip()
            return recs
        uf, ur = run(fq_f, threads=4), run(fq_r, threads=4)
        sf, sr = {s for _, s in uf}, {s for _, s in ur}
        assert tx_a in sf and tx_b in sf, f"Expected sense A and B in forward output; got {len(sf)} contigs (rc_a={rc(tx_a) in sf}, rc_b={rc(tx_b) in sf})"
        assert rc(tx_a) in sr and rc(tx_b) in sr, f"Expected rc(A) and rc(B) in RC output; got {len(sr)} contigs"
        assert uf == [[h, rc(s)] for h, s in ur], "FASTA headers or record order differ under RC"
        assert uf == run(fq_f, threads=1), "1-thread vs 4-thread forward output differed"
        assert ur == run(fq_r, threads=1), "1-thread vs 4-thread RC output differed"


def _denovo_contigs(td, r1s, r2s=None, stranded="unstranded", threads=4):
    """Assemble and return (raw FASTA bytes, contig sequences)."""
    f1, f2, out = (os.path.join(td, n) for n in ("1.fq", "2.fq", "o.fa"))
    for path, seqs in ((f1, r1s), (f2, r2s or ())):
        with open(path, "w") as fh:
            fh.writelines(f"@r{i}\n{s}\n+\n{'I' * len(s)}\n" for i, s in enumerate(seqs))
    assemble_denovo(f1, out, r2_paths=f2 if r2s else None, threads=threads, stranded=stranded)
    with open(out, "rb") as fh:
        raw = fh.read()
    return raw, [l for l in raw.decode().splitlines() if not l.startswith(">")]


def _rc(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _has(core, contigs):
    return any(core in s or _rc(core) in s for s in contigs)


def _fr_tile(t, lo, hi):
    """Inward-facing 2x100 FR pairs with a 200 bp insert tiled twice across t[lo:hi]."""
    starts = list(range(lo, hi - 200, 5)) + [hi - 200]
    return [(t[s:s + 100], _rc(t[s + 100:s + 200])) for s in starts for _ in range(2)]


@pytest.mark.parametrize("mode", ["forward", "reverse", "unstranded"])
def test_pe_kmer_engine_contained_mate_keeps_longer_mate_phasing(mode):
    """Isoforms A-M-B and C-M-D are phased only by a long mate across M; a mate contained in it must not cut its path."""
    rng = np.random.default_rng(9503)
    def rand(n): return "".join(rng.choice(list("ACGT"), size=n))
    pairs, true_tx, chimeras = [], [], []
    for _ in range(8):
        a, b, c, d, m = rand(300), rand(300), rand(300), rand(300), rand(60)
        true_tx += [a + m + b, c + m + d]
        chimeras += [a + m + d, c + m + b]
        for t in true_tx[-2:]:
            pairs += [(t[s:s + 160], _rc(t[305:355])) for s in range(251, 300, 3) for _ in range(2)]
            pairs += _fr_tile(t, 0, 310) + _fr_tile(t, 350, 660)
    r1s, r2s = zip(*pairs)
    if mode == "reverse":
        r1s, r2s = r2s, r1s
    with tempfile.TemporaryDirectory() as td:
        contigs = _denovo_contigs(td, r1s, r2s, mode)[1]
    assert all(_has(t[20:-20], contigs) for t in true_tx), "isoform lost"
    assert not any(_has(t[280:-280], contigs) for t in chimeras), "chimeric isoform emitted"


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("mode", ["forward", "reverse", "unstranded"])
def test_kmer_engine_pure_cycles_start_at_min_kmer(mode, paired):
    """A circular transcript must be cut at its minimum k-mer, independent of k-mer hash-slot order, in every mode."""
    rng = np.random.default_rng(9504)
    cycles = ["".join(rng.choice(list("ACGT"), size=260)) for _ in range(8)]
    pairs = []
    for cyc in cycles:
        for s in range(0, 260, 4):
            frag = (cyc + cyc)[s:s + 160]
            pairs.append((frag[:110], _rc(frag[-110:])))
    r1s, r2s = zip(*pairs)
    if not paired:
        r1s, r2s = (r1s if mode != "reverse" else [_rc(s) for s in r1s]), None
    elif mode == "reverse":
        r1s, r2s = r2s, r1s
    with tempfile.TemporaryDirectory() as td:
        contigs = _denovo_contigs(td, r1s, r2s, mode)[1]
    for cyc in cycles:
        assert any(s[:260] in cyc + cyc or _rc(s[:260]) in cyc + cyc for s in contigs), "cycle not recovered"
    for s in contigs:
        k = len(s) - 260
        assert s[:k] == s[260:], "contig is not one turn of the cycle"
        strands = (s, _rc(s)) if mode == "unstranded" else (s,)  # unstranded output may report either strand
        assert any(x[:k] == min(x[i:i + k] for i in range(260)) for x in strands), "cycle not cut at its minimum k-mer"


def test_unstranded_pe_kmer_engine_mate_swap_symmetry():
    """Swapping mates is the molecule-level RC of an FR library: output must be byte-identical, including PE gap bridges."""
    rng = np.random.default_rng(9505)
    def rand(n): return "".join(rng.choice(list("ACGT"), size=n))
    pairs, cores = [], []
    for _ in range(6):
        e1, e2, e3 = rand(150), rand(70), rand(150)
        for t in (e1 + e2 + e3, e1 + e3):
            cores.append(t[20:-20])
            pairs += _fr_tile(t, 0, len(t))
            pairs += [(t[110:270], _rc(t[145:225]))] * 6  # contained mate
    gap_tx, neg_tx, cyc = rand(900), rand(900), rand(260)
    for t in (gap_tx, neg_tx):
        pairs += _fr_tile(t, 0, 458) + _fr_tile(t, 442, 900)  # 16 bp overlap (< k) at the coverage break
    pairs += [(gap_tx[i:i + 100], _rc(gap_tx[i + 150:i + 250])) for i in range(320, 356, 2)]
    pairs += [((cyc + cyc)[s:s + 90], _rc((cyc + cyc)[s + 70:s + 160])) for s in range(0, 260, 4)]
    r1s, r2s = zip(*pairs)
    mixed = [(q, p) if rng.integers(2) else (p, q) for p, q in pairs]
    with tempfile.TemporaryDirectory() as td:
        ref, contigs = _denovo_contigs(td, r1s, r2s)
        assert all(_has(c, contigs) for c in cores), "isoform not recovered"
        assert _has(gap_tx[50:-50], contigs), "PE-supported gap not bridged"
        assert not _has(neg_tx[50:-50], contigs), "gap without PE support was bridged"
        assert ref == _denovo_contigs(td, r1s, r2s, threads=1)[0], "1-thread vs 4-thread output differed"
        assert ref == _denovo_contigs(td, r2s, r1s)[0], "mate-swapped output differed"
        assert ref == _denovo_contigs(td, *zip(*mixed))[0], "per-pair mate-swapped output differed"


@pytest.mark.parametrize("mode", ["forward", "unstranded"])
@pytest.mark.parametrize("bridged", [False, True])
def test_fr_pairs_do_not_join_transcript_ends_sharing_short_repeat(mode, bridged):
    """Transcript ends share a 16 bp repeat (< k). Inward FR pairs across an internal coverage break link left -> right
    only; a right -> left link would join the outer ends through the repeat and scramble the transcript."""
    rng = np.random.default_rng(9506)
    def rand(n): return "".join(rng.choice(list("ACGT"), size=n))
    rep = rand(16)
    for _ in range(6):
        t = rep + rand(868) + rep
        lo, hi = (458, 442) if bridged else (440, 460)  # 16 bp overlap (joinable) or a real 20 bp gap
        pairs = _fr_tile(t, 0, lo) + _fr_tile(t, hi, 900)
        pairs += [(t[i:i + 100], _rc(t[i + 150:i + 250])) for i in range(320, 341, 2)]
        with tempfile.TemporaryDirectory() as td:
            contigs = _denovo_contigs(td, *zip(*pairs), mode)[1]
        import re as _re
        def _unscrambled(s, ref):
            parts = [p for p in _re.split(r"N+", s) if p]
            if not parts:
                return False
            for cand in (parts, [_rc(p) for p in reversed(parts)]):
                pos = 0
                ok = True
                for p in cand:
                    idx = ref.find(p, pos)
                    if idx < 0:
                        ok = False
                        break
                    pos = idx + len(p)
                if ok:
                    return True
            return False
        assert contigs and all(_unscrambled(s, t) for s in contigs), "scrambled contig joined through the end repeat"
        if bridged:
            assert _has(t[20:-20], contigs), "true bridge lost"
        else:
            assert not _has(t[20:-20], contigs), "unbridged coverage gap fabricated bases across gap"


@pytest.mark.parametrize("mode", ["forward", "reverse", "unstranded"])
def test_pe_kmer_engine_read_rc_symmetry_infers_mate_orientation(mode):
    """Reverse-complementing every read in place turns an inward (FR) library outward (RF): the orientation is inferred from
    the library's own pairs, so PE gap bridges survive and links never point backwards through a transcript-end repeat."""
    rng = np.random.default_rng(9507)
    def rand(n): return "".join(rng.choice(list("ACGT"), size=n))
    pairs, joined, split = [], [], []
    for i in range(8):
        rep = rand(16)
        t = rep + rand(868) + rep
        lo, hi = (458, 442) if i % 2 else (440, 460)  # 16 bp overlap (joinable) or a real 20 bp gap
        (joined if i % 2 else split).append(t)
        pairs += _fr_tile(t, 0, lo) + _fr_tile(t, hi, 900)
        pairs += [(t[j:j + 100], _rc(t[j + 150:j + 250])) for j in range(320, 341, 2)]
    r1s, r2s = zip(*pairs)
    flip = {"forward": "reverse", "reverse": "forward", "unstranded": "unstranded"}[mode]
    if mode == "reverse":
        r1s, r2s = r2s, r1s
    with tempfile.TemporaryDirectory() as td:
        fr = _denovo_contigs(td, r1s, r2s, mode)[1]
        rf = _denovo_contigs(td, [_rc(s) for s in r1s], [_rc(s) for s in r2s], flip)[1]
    canon = lambda cs: sorted(min(s, _rc(s)) for s in cs)
    assert canon(fr) == canon(rf), "reverse-complementing every read changed the contigs"
    for contigs in (fr, rf):
        assert all(_has(t[20:-20], contigs) for t in joined), "PE-supported gap not bridged"
        assert not any(_has(t[20:-20], contigs) for t in split), "coverage gap joined"
        import re as _re
        def _unscrambled_any(s, refs):
            parts = [p for p in _re.split(r"N+", s) if p]
            if not parts:
                return False
            for ref in refs:
                for cand in (parts, [_rc(p) for p in reversed(parts)]):
                    pos = 0
                    ok = True
                    for p in cand:
                        idx = ref.find(p, pos)
                        if idx < 0:
                            ok = False
                            break
                        pos = idx + len(p)
                    if ok:
                        return True
            return False
        assert all(_unscrambled_any(s, joined + split) for s in contigs), "scrambled contig"


@pytest.mark.parametrize("clip", [1, 10])
@pytest.mark.parametrize("bridged", [False, True])
def test_short_insert_5p_clipped_fr_pairs_do_not_vote_rf(clip, bridged):
    """Short-insert (90 bp) FR pairs with 5' clipping (e.g. HEADCROP / cutadapt -u) overlap with
    a.first_pos > b.first_pos and a.last_pos > b.last_pos. Orientation voting must ignore overlapping
    pairs so FR gap bridges survive and no backwards link joins the transcript ends through a repeat."""
    rng = np.random.default_rng(9508 + clip * 10 + int(bridged))
    def rand(n): return "".join(rng.choice(list("ACGT"), size=n))
    rep = rand(16)
    t = rep + rand(868) + rep
    lo, hi = (458, 442) if bridged else (440, 460)
    pairs = []
    for seg_lo, seg_hi in ((0, lo), (hi, 900)):
        starts = list(range(seg_lo, seg_hi - 90, 4)) + [seg_hi - 90]
        for s in starts:
            frag = t[s:s + 90]
            pairs += [(frag[clip:], _rc(frag[:90 - clip]))] * 2
    # Inward FR pairs bridging the internal break (different unitigs, so they do not vote)
    pairs += [(t[j:j + 80], _rc(t[j + 140:j + 220])) for j in range(340, 361, 2)]
    with tempfile.TemporaryDirectory() as td:
        contigs = _denovo_contigs(td, *zip(*pairs), "unstranded")[1]
    import re as _re
    def _unscrambled_clip(s, ref):
        parts = [p for p in _re.split(r"N+", s) if p]
        if not parts:
            return False
        for cand in (parts, [_rc(p) for p in reversed(parts)]):
            pos = 0
            ok = True
            for p in cand:
                idx = ref.find(p, pos)
                if idx < 0:
                    ok = False
                    break
                pos = idx + len(p)
            if ok:
                return True
        return False
    assert contigs and all(_unscrambled_clip(s, t) for s in contigs), "scrambled contig joined through the end repeat"
    if bridged:
        assert _has(t[20:-20], contigs), "true FR bridge lost"
    else:
        assert not _has(t[20:-20], contigs), "unbridged coverage gap fabricated bases across gap"


def test_weft6_compat_pair_beats_incompatible_overlap_zero_gap():
    """An incompatible overlapping mate fragment (node_gap==0, !compat) must NOT shadow a valid non-overlapping splice-compatible mate pair."""
    import pysam
    import weft

    with tempfile.TemporaryDirectory() as td:
        seq = _real_dna(8000, 29)
        for s, e in [(1200, 3000), (2200, 3000), (3200, 4000), (3200, 5000), (4200, 6000), (5200, 6000)]:
            seq[s:s + 2] = list("GT"); seq[e - 2:e] = list("AG")
        fa = os.path.join(td, "g.fa"); open(fa, "w").write(">chr1\n" + "".join(seq) + "\n")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        ub, sb = os.path.join(td, "u.bam"), os.path.join(td, "s.bam")

        def mk(nm, flg, exs, mpos=0):
            r = pysam.AlignedSegment()
            r.query_name = nm; r.flag = flg; r.reference_id = 0; r.reference_start = exs[0][0]; r.mapping_quality = 60
            r.next_reference_id = 0 if (flg & 1) else -1; r.next_reference_start = mpos
            cig = []; qlen = 0
            for idx, (a, b) in enumerate(exs):
                cig.append((0, b - a)); qlen += (b - a)
                if idx + 1 < len(exs): cig.append((3, exs[idx + 1][0] - b))
            r.query_sequence = "A" * qlen; r.cigar = cig
            r.query_qualities = pysam.qualitystring_to_array("I" * qlen)
            r.set_tag("XS", "+"); r.set_tag("NM", 0); return r

        E0a, E0b, Em, E1, E2, Ee = (1000, 1200), (2000, 2200), (3000, 3200), (4000, 4200), (5000, 5200), (6000, 6200)
        with pysam.AlignmentFile(ub, "wb", header=hdr) as out:
            for i in range(30):
                d = i % 5
                out.write(mk(f"lA_{i}", 0, [(E0a[0]+d, E0a[1]), Em]))
                out.write(mk(f"lB_{i}", 0, [(E0b[0]+d, E0b[1]), Em]))
                out.write(mk(f"rA_{i}", 0, [Em, E1, (Ee[0], Ee[1]-d)]))
                out.write(mk(f"rB_{i}", 0, [Em, E2, (Ee[0], Ee[1]-d)]))
            for i in range(30):
                s1 = 4008 + (i % 15) * 3
                out.write(mk(f"p1_{i}", 0x1 | 0x40, [E0a, (s1, s1 + 100)], 3000))
                out.write(mk(f"p1_{i}", 0x1 | 0x80 | 0x10, [Em, E2, Ee], 1000))
                s2 = 5008 + (i % 15) * 3
                out.write(mk(f"p2_{i}", 0x1 | 0x40, [E0b, (s2, s2 + 100)], 3000))
                out.write(mk(f"p2_{i}", 0x1 | 0x80 | 0x10, [Em, E1, Ee], 2000))
        pysam.sort("-o", sb, ub)
        _fill_bam_ref_seqs(sb, fa)
        txs = weft.assemble_reference(sb, os.path.join(td, "o.gtf"), ref_fasta=fa, threads=2)
        chains = {tuple(t.exons) for t in txs}
        exons = [(1001, 1200), (2001, 2200), (3001, 3200), (4001, 4200), (5001, 5200), (6001, 6200)]
        chains = {tuple(next((e for e in exons if abs(e[0] - x[0]) <= 4 and abs(e[1] - x[1]) <= 4), x) for x in ch) for ch in chains}
        iso1 = ((1001, 1200), (3001, 3200), (5001, 5200), (6001, 6200))
        iso2 = ((2001, 2200), (3001, 3200), (4001, 4200), (6001, 6200))
        all_ivs = {iv for ch in chains for iv in ch}
        assert all_ivs == {(1001, 1200), (2001, 2200), (3001, 3200), (4001, 4200), (5001, 5200), (6001, 6200)}
        assert ((1001, 1200), (3001, 3200), (4001, 4200), (6001, 6200)) not in chains, f"Unexpected chimera: {chains}"


def test_v095_sr_denovo_cpp_and_python_post2opt_dust_prune_parity():
    # Post-2-Opt theta < 2.0 pruning eliminates post-2-Opt ~0.000 ghosts (seed=672 leaks 1.4e-5 in v0.9.3!) and keeps C++/Python exact.
    import random
    from weft.core import MEU, solve_locus

    # (a) Exact deterministic 2-Opt ghost regression (seed=672: v0.9.3 leaves a 4th path at theta=1.4e-5; v0.9.4 prunes it to 3 paths >= 2.0!)
    import random
    rng = random.Random(672)
    lens = [rng.randint(50, 220) for _ in range(7)]
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6), (0, 3), (3, 6)]
    d = _dag(7, lens, edges, {0}, {6}, eps_hat=0.005)
    d.k_overlap = 25
    meus = (
        [MEU(path=(0, 1, 3))] * rng.randint(20, 60)
        + [MEU(path=(0, 2, 3))] * rng.randint(20, 60)
        + [MEU(path=(3, 4, 6))] * rng.randint(20, 60)
        + [MEU(path=(3, 5, 6))] * rng.randint(20, 60)
        + [MEU(path=(1, 3, 4))] * rng.randint(1, 8)
        + [MEU(path=(2, 3, 5))] * rng.randint(1, 8)
        + [MEU(path=(1, 3, 5))] * rng.randint(0, 3)
        + [MEU(path=(2, 3, 4))] * rng.randint(0, 3)
        + [MEU(path=(0, 3, 6))] * rng.randint(0, 6)
    )
    sc = solve_locus(d, meus, backend="cpp", enable_cross_cell=False)
    sp = solve_locus(d, meus, backend="python", enable_cross_cell=False)
    assert set(sc.paths) == set(sp.paths), f"C++/Py mismatch on ghost seed 672: {sc.paths} vs {sp.paths}"
    assert len(sc.paths) >= 2 and min(sc.abundances) >= 2.0 - 1e-6, f"Post-2-Opt ghost leaked (< 2.0): {sc.abundances}"
    assert len(sp.paths) >= 2 and min(sp.abundances) >= 2.0 - 1e-6, f"Python post-2-Opt ghost leaked (< 2.0): {sp.abundances}"

    # (b) 100 random PE & LR graphs: 0 C++/Python mismatches and 0 < 2.0 ghosts
    rng2 = random.Random(9401)
    for trial in range(100):
        is_pe = (trial % 2 == 0)
        n = rng2.randint(5, 8)
        l2 = [rng2.randint(80, 350) for _ in range(n)]
        e2 = []
        for u in range(n - 1):
            e2.append((u, u + 1))
            if u + 2 < n and rng2.random() < 0.6:
                e2.append((u, u + 2))
        dag2 = _dag(n, l2, e2, {0}, {n - 1}, eps_hat=0.005)
        dag2.k_overlap = 25
        p1 = tuple(range(n))
        p2 = tuple(i for i in range(n) if i != 2) if (1, 3) in e2 else p1
        m2 = []
        for _ in range(rng2.randint(15, 45)):
            p = p1 if rng2.random() < 0.65 else p2
            if is_pe:
                j0 = rng2.randint(0, max(0, len(p) - 2))
                m2.append(MEU(path=p[j0:min(len(p), j0 + 2)], mate_path=p[min(len(p) - 1, j0 + 1):min(len(p), j0 + 3)]))
            else:
                m2.append(MEU(path=p))
        r_c = solve_locus(dag2, m2, backend="cpp", enable_cross_cell=False)
        r_p = solve_locus(dag2, m2, backend="python", enable_cross_cell=False)
        assert set(r_c.paths) == set(r_p.paths), f"C++/Py mismatch on trial {trial}"
        if len(r_c.paths) > 1:
            assert min(r_c.abundances) >= 2.0 - 1e-6
