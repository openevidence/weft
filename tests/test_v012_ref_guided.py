"""Regression, null-calibration, and single-cell/BGZF tests for the unified reference-guided engine."""
from __future__ import annotations

import hashlib
import os
import random
import tempfile

import numpy as np
import pysam
import pytest
import weft


def _dna(n: int, seed: int) -> str:
    return "".join(np.random.default_rng(seed).choice(list("ACGT"), size=n))


def _write_fa(path: str, chroms: dict[str, str]) -> None:
    with open(path, "w") as f:
        for name, seq in chroms.items():
            f.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                f.write(seq[i:i + 80] + "\n")


def _sha256(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_v012_structureless_uniform_and_decoy_guide_gtf_zero_fps():
    """Uniform unspliced background at three constant-density sizes emits zero transcripts both default and with decoy -G."""
    rng = np.random.default_rng(202612)
    with tempfile.TemporaryDirectory() as td:
        for n_reads in (5_000, 15_000, 30_000):
            glen = n_reads * 20
            gseq = _dna(glen, seed=n_reads)
            fa = os.path.join(td, f"u_{n_reads}.fa")
            _write_fa(fa, {"chr1": gseq})
            decoy_gtf = os.path.join(td, f"decoy_{n_reads}.gtf")
            with open(decoy_gtf, "w") as gf:
                for g in range(50):
                    b0 = 500 + g * (glen // 60)
                    gf.write(f'chr1\tdecoy\texon\t{b0}\t{b0 + 180}\t.\t+\t.\tgene_id "D{g}"; transcript_id "D{g}.1";\n')
                    gf.write(f'chr1\tdecoy\texon\t{b0 + 500}\t{b0 + 680}\t.\t+\t.\tgene_id "D{g}"; transcript_id "D{g}.1";\n')
            ubam = os.path.join(td, f"u_{n_reads}.u.bam")
            sbam = os.path.join(td, f"u_{n_reads}.bam")
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": glen}]}
            starts = np.sort(rng.integers(0, glen - 150, size=n_reads))
            with pysam.AlignmentFile(ubam, "wb", header=hdr) as bf:
                for i, st in enumerate(starts):
                    st = int(st)
                    a = pysam.AlignedSegment()
                    a.query_name = f"r{i}"; a.flag = 0; a.reference_id = 0; a.reference_start = st
                    a.mapping_quality = 60; a.cigar = [(0, 100)]
                    a.query_sequence = gseq[st:st + 100]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 100)
                    bf.write(a)
            pysam.sort("-o", sbam, ubam); os.remove(ubam)
            tx_def = weft.assemble_reference(sbam, os.path.join(td, f"o_{n_reads}.gtf"), ref_fasta=fa, threads=2)
            tx_dec = weft.assemble_reference(sbam, os.path.join(td, f"og_{n_reads}.gtf"), ref_fasta=fa, guide_gtf=decoy_gtf, threads=2)
            assert len(tx_def) == 0, f"Uniform null n={n_reads} leaked {len(tx_def)} transcripts"
            assert len(tx_dec) == 0, f"Decoy -G uniform null n={n_reads} leaked {len(tx_dec)} transcripts"


def test_v012_depth_gradients_and_recurrent_gtag_null_zero_fps():
    """Smooth and clumpy depth gradients plus recurrent 2-3 read GT-AG splice artifacts in 20x background emit zero calls."""
    rng = np.random.default_rng(202612)
    with tempfile.TemporaryDirectory() as td:
        glen = 500_000
        gseq = _dna(glen, seed=202612)
        fa = os.path.join(td, "grad.fa")
        _write_fa(fa, {"chr1": gseq})
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": glen}]}

        pos = list(rng.integers(0, glen - 200, size=60_000))
        for k in range(20):
            c = 15_000 + k * 22_000
            pos.extend(rng.integers(c, c + 2000, size=250))
        pos.sort()
        cbam = os.path.join(td, "clumpy.bam")
        with pysam.AlignmentFile(cbam, "wb", header=hdr) as bf:
            for i, st in enumerate(pos):
                st = int(st)
                a = pysam.AlignedSegment()
                a.query_name = f"c{i}"; a.flag = 0; a.reference_id = 0; a.reference_start = st
                a.mapping_quality = 60; a.cigar = [(0, 100)]
                a.query_sequence = gseq[st:st + 100]
                a.query_qualities = pysam.qualitystring_to_array("I" * 100)
                bf.write(a)
        tx_clump = weft.assemble_reference(cbam, os.path.join(td, "clump.gtf"), ref_fasta=fa, threads=2)
        assert len(tx_clump) == 0, f"Clumpy depth gradient leaked {len(tx_clump)} transcripts"

        gts = [i for i in range(200, glen - 2000) if gseq[i:i + 2] == "GT"]
        ags = np.array([i + 2 for i in range(200, glen - 2000) if gseq[i:i + 2] == "AG"], dtype=np.int64)
        recs = [(int(st), [(0, 100)], gseq[int(st):int(st) + 100]) for st in rng.integers(0, glen - 200, size=100_000)]
        for d in rng.choice(gts, size=200, replace=False):
            d = int(d)
            idx = int(np.searchsorted(ags, d + 80))
            if idx < len(ags) and ags[idx] - d < 1200:
                ac = int(ags[idx])
                for k in range(int(rng.choice([2, 3]))):
                    off = k * 5
                    recs.append((d - 50 + off, [(0, 50 - off), (3, ac - d), (0, 50 + off)], gseq[d - 50 + off:d] + gseq[ac:ac + 50 + off]))
        recs.sort(key=lambda z: z[0])
        rbam = os.path.join(td, "rec.bam")
        with pysam.AlignmentFile(rbam, "wb", header=hdr) as bf:
            for i, (st, cig, sq) in enumerate(recs):
                a = pysam.AlignedSegment()
                a.query_name = f"q{i}"; a.flag = 0; a.reference_id = 0; a.reference_start = st
                a.mapping_quality = 60; a.cigar = cig; a.query_sequence = sq
                a.query_qualities = pysam.qualitystring_to_array("I" * len(sq))
                bf.write(a)
        tx_rec = weft.assemble_reference(rbam, os.path.join(td, "rec.gtf"), ref_fasta=fa, threads=2)
        assert len(tx_rec) == 0, f"Recurrent GT-AG null leaked {len(tx_rec)} transcripts"


def test_v012_shuffle_sq_reversal_xs_z_and_thread_determinism():
    """Record/name shuffling, @SQ contig reversal, XS:Z tags without --ref, and thread counts produce bit-exact GTFs."""
    with tempfile.TemporaryDirectory() as td:
        s1 = list(_dna(5000, seed=101))
        s2 = list(_dna(5000, seed=202))
        for seq in (s1, s2):
            seq[500:502] = list("GT"); seq[898:900] = list("AG")
            seq[1200:1202] = list("GT"); seq[1698:1700] = list("AG")
        str1, str2 = "".join(s1), "".join(s2)
        fa = os.path.join(td, "two.fa")
        _write_fa(fa, {"chrA": str1, "chrB": str2})

        def mk_recs(seq, rid_id, prefix):
            out = []
            for i in range(40):
                off = i % 6
                sq = seq[300 + off:500] + seq[900:1200] + seq[1700:2000]
                out.append((f"{prefix}_{i}", rid_id, 300 + off, [(0, 200 - off), (3, 400), (0, 300), (3, 500), (0, 300)], sq))
            return out

        r_ab = mk_recs(str1, 0, "a") + mk_recs(str2, 1, "b")
        hdr_ab = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrA", "LN": 5000}, {"SN": "chrB", "LN": 5000}]}
        bam_ab = os.path.join(td, "ab.bam")
        with pysam.AlignmentFile(bam_ab, "wb", header=hdr_ab) as bf:
            for qn, tid, st, cig, sq in sorted(r_ab, key=lambda x: (x[1], x[2])):
                a = pysam.AlignedSegment()
                a.query_name = qn; a.flag = 0; a.reference_id = tid; a.reference_start = st
                a.mapping_quality = 60; a.cigar = cig; a.query_sequence = sq
                a.query_qualities = pysam.qualitystring_to_array("I" * len(sq))
                a.set_tag("XS", "+", value_type="Z")
                bf.write(a)

        r_shuf = list(r_ab)
        random.Random(42).shuffle(r_shuf)
        hdr_uns = {"HD": {"VN": "1.6", "SO": "unsorted"}, "SQ": [{"SN": "chrA", "LN": 5000}, {"SN": "chrB", "LN": 5000}]}
        bam_shuf = os.path.join(td, "shuf.bam")
        with pysam.AlignmentFile(bam_shuf, "wb", header=hdr_uns) as bf:
            for idx, (_, tid, st, cig, sq) in enumerate(r_shuf):
                a = pysam.AlignedSegment()
                a.query_name = f"sh_{idx}"; a.flag = 0; a.reference_id = tid; a.reference_start = st
                a.mapping_quality = 60; a.cigar = cig; a.query_sequence = sq
                a.query_qualities = pysam.qualitystring_to_array("I" * len(sq))
                a.set_tag("XS", "+", value_type="Z")
                bf.write(a)

        hdr_ba = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrB", "LN": 5000}, {"SN": "chrA", "LN": 5000}]}
        bam_ba = os.path.join(td, "ba.bam")
        r_ba = [(qn, 1 - tid, st, cig, sq) for qn, tid, st, cig, sq in r_ab]
        with pysam.AlignmentFile(bam_ba, "wb", header=hdr_ba) as bf:
            for qn, tid, st, cig, sq in sorted(r_ba, key=lambda x: (x[1], x[2])):
                a = pysam.AlignedSegment()
                a.query_name = qn; a.flag = 0; a.reference_id = tid; a.reference_start = st
                a.mapping_quality = 60; a.cigar = cig; a.query_sequence = sq
                a.query_qualities = pysam.qualitystring_to_array("I" * len(sq))
                a.set_tag("XS", "+", value_type="Z")
                bf.write(a)

        g1 = os.path.join(td, "g_t1.gtf")
        g4 = os.path.join(td, "g_t4.gtf")
        gs = os.path.join(td, "g_shuf.gtf")
        gr = os.path.join(td, "g_rev.gtf")
        gn = os.path.join(td, "g_noref.gtf")
        tx1 = weft.assemble_reference(bam_ab, g1, ref_fasta=fa, threads=1)
        weft.assemble_reference(bam_ab, g4, ref_fasta=fa, threads=4)
        weft.assemble_reference(bam_shuf, gs, ref_fasta=fa, threads=2)
        weft.assemble_reference(bam_ba, gr, ref_fasta=fa, threads=2)
        txn = weft.assemble_reference(bam_ab, gn, ref_fasta=None, threads=2)

        assert len(tx1) == 2 and {t.chrom for t in tx1} == {"chrA", "chrB"}
        assert len(txn) == 2 and all(t.strand == "+" for t in txn)
        assert _sha256(g1) == _sha256(g4) == _sha256(gs) == _sha256(gr)


def test_v012_umi_paired_end_mate_gap_not_invented_as_intron():
    """Paired-end UMI collapse preserves unsequenced mate gaps (never inventing fake splice introns)."""
    with tempfile.TemporaryDirectory() as td:
        g = list(_dna(4000, seed=811))
        g[1100:1102] = list("GT"); g[1348:1350] = list("AG")
        gs = "".join(g)
        fa = os.path.join(td, "g.fa")
        _write_fa(fa, {"chr1": gs})
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 4000}]}
        ubam, bam = os.path.join(td, "u.bam"), os.path.join(td, "pe_umi.bam")
        with pysam.AlignmentFile(ubam, "wb", header=hdr) as bf:
            for u_i in range(30):
                umi = "".join("ACGT"[(u_i >> (2 * k)) & 3] for k in range(8))
                off = u_i % 5
                for dup in range(2):
                    qn = f"p_{u_i}_{dup}"
                    r1 = pysam.AlignedSegment()
                    r1.query_name = qn; r1.flag = 0x1 | 0x2 | 0x20 | 0x40
                    r1.reference_id = 0; r1.reference_start = 1000 + off
                    r1.next_reference_id = 0; r1.next_reference_start = 1350
                    r1.mapping_quality = 60; r1.cigar = [(0, 100 - off)]
                    r1.query_sequence = gs[1000 + off:1100]
                    r1.query_qualities = pysam.qualitystring_to_array("I" * (100 - off))
                    r1.set_tag("XS", "+"); r1.set_tag("CB", "C1"); r1.set_tag("UB", umi)
                    bf.write(r1)
                    r2 = pysam.AlignedSegment()
                    r2.query_name = qn; r2.flag = 0x1 | 0x2 | 0x10 | 0x80
                    r2.reference_id = 0; r2.reference_start = 1350
                    r2.next_reference_id = 0; r2.next_reference_start = 1000 + off
                    r2.mapping_quality = 60; r2.cigar = [(0, 100 + dup * 4)]
                    r2.query_sequence = gs[1350:1450 + dup * 4]
                    r2.query_qualities = pysam.qualitystring_to_array("I" * (100 + dup * 4))
                    r2.set_tag("XS", "+"); r2.set_tag("CB", "C1"); r2.set_tag("UB", umi)
                    bf.write(r2)
        pysam.sort("-o", bam, ubam); os.remove(ubam)
        tx = weft.assemble_reference(bam, os.path.join(td, "peu.gtf"), ref_fasta=fa, use_umi=True, threads=2)
        assert len(tx) == 0, f"Unspliced paired-end UMI duplicates invented fake spliced transcript(s): {tx}"


def test_v012_umi_and_cell_matrix_long_read_tail_extension_safety():
    """Long reads with invalid/missing UMI or untagged fragment 0 triggering tail extension never crash or shift CBs."""
    with tempfile.TemporaryDirectory() as td:
        g = list(_dna(5000, seed=812))
        g[1500:1502] = list("GT"); g[1798:1800] = list("AG")
        gs = "".join(g)
        fa = os.path.join(td, "g.fa")
        _write_fa(fa, {"chr1": gs})
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 5000}]}

        b1 = os.path.join(td, "u_lr.bam")
        with pysam.AlignmentFile(b1, "wb", header=hdr) as bf:
            a = pysam.AlignedSegment()
            a.query_name = "lr0"; a.flag = 0; a.reference_id = 0; a.reference_start = 1090
            a.mapping_quality = 60; a.cigar = [(0, 408), (4, 27)]
            a.query_sequence = gs[1090:1498] + gs[1498:1500] + gs[1800:1825]
            a.query_qualities = pysam.qualitystring_to_array("I" * 435)
            a.set_tag("XS", "+"); a.set_tag("CB", "CELL1"); a.set_tag("UB", "ACGTNNNN")
            bf.write(a)
            for i in range(25):
                off = i % 5
                r = pysam.AlignedSegment()
                r.query_name = f"s{i}"; r.flag = 0; r.reference_id = 0; r.reference_start = 1100 + off
                r.mapping_quality = 60; r.cigar = [(0, 400 - off), (3, 300), (0, 200)]
                r.query_sequence = gs[1100 + off:1500] + gs[1800:2000]
                r.query_qualities = pysam.qualitystring_to_array("I" * (600 - off))
                r.set_tag("XS", "+"); r.set_tag("CB", "CELL1")
                r.set_tag("UB", "".join("ACGT"[(i >> (2 * k)) & 3] for k in range(8)))
                bf.write(r)
        tx1 = weft.assemble_reference(b1, os.path.join(td, "u1.gtf"), ref_fasta=fa, use_umi=True, threads=2)
        assert len(tx1) == 1

        b2 = os.path.join(td, "cm_lr.bam")
        with pysam.AlignmentFile(b2, "wb", header=hdr) as bf:
            a = pysam.AlignedSegment()
            a.query_name = "ext0"; a.flag = 0; a.reference_id = 0; a.reference_start = 1090
            a.mapping_quality = 60; a.cigar = [(0, 408), (4, 27)]
            a.query_sequence = gs[1090:1498] + gs[1498:1500] + gs[1800:1825]
            a.query_qualities = pysam.qualitystring_to_array("I" * 435)
            a.set_tag("XS", "+")
            bf.write(a)
            for i in range(25):
                off = i % 5
                r = pysam.AlignedSegment()
                r.query_name = f"c{i}"; r.flag = 0; r.reference_id = 0; r.reference_start = 1100 + off
                r.mapping_quality = 60; r.cigar = [(0, 400 - off), (3, 300), (0, 200)]
                r.query_sequence = gs[1100 + off:1500] + gs[1800:2000]
                r.query_qualities = pysam.qualitystring_to_array("I" * (600 - off))
                r.set_tag("XS", "+"); r.set_tag("CB", "CELL1")
                bf.write(r)
        cm = os.path.join(td, "cm.tsv")
        tx2 = weft.assemble_reference(b2, os.path.join(td, "cm.gtf"), ref_fasta=fa, out_cell_matrix=cm, threads=2)
        assert len(tx2) == 1
        rows = [ln.split("\t") for ln in open(cm).read().splitlines()[1:]]
        assert len(rows) == 1 and rows[0][0] == "CELL1" and float(rows[0][3]) >= 20.0


def test_v012_two_identical_reads_null_spliced_decoy_guide_leading_n_and_out_fasta_error():
    """Verify 1/2 identical-read null, misaligned spliced decoy -G rejection, leading-N exon preservation, and --out-fasta without --ref error."""
    with tempfile.TemporaryDirectory() as td:
        g = list(_dna(30_000, seed=813))
        g[300:302] = list("AA"); g[598:600] = list("AA")
        for gi in range(10):
            b0 = 1300 + gi * 2500
            g[b0 + 200:b0 + 202] = list("GT"); g[b0 + 498:b0 + 500] = list("AG")
        gs = "".join(g)
        fa = os.path.join(td, "g.fa")
        _write_fa(fa, {"chr1": gs})
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 30_000}]}

        for n_dup in (1, 2):
            b = os.path.join(td, f"dup_{n_dup}.bam")
            with pysam.AlignmentFile(b, "wb", header=hdr) as bf:
                for i in range(n_dup):
                    a = pysam.AlignedSegment()
                    a.query_name = f"id{i}"; a.flag = 0; a.reference_id = 0; a.reference_start = 1300
                    a.mapping_quality = 60; a.cigar = [(0, 200), (3, 300), (0, 200)]
                    a.query_sequence = gs[1300:1500] + gs[1800:2000]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 400)
                    a.set_tag("XS", "+"); bf.write(a)
            tx = weft.assemble_reference(b, os.path.join(td, f"dup_{n_dup}.gtf"), ref_fasta=fa, threads=2)
            assert len(tx) == 0, f"{n_dup} identical un-replicated read(s) leaked {tx}"

        dgtf = os.path.join(td, "decoy.gtf")
        open(dgtf, "w").write(
            'chr1\tdec\texon\t101\t300\t.\t+\t.\tgene_id "D1"; transcript_id "D1.1";\n'
            'chr1\tdec\texon\t601\t800\t.\t+\t.\tgene_id "D1"; transcript_id "D1.1";\n'
        )
        flip = str.maketrans("ACGT", "TGCA")
        b_dec = os.path.join(td, "dec_sp.bam")
        with pysam.AlignmentFile(b_dec, "wb", header=hdr) as bf:
            a = pysam.AlignedSegment()
            a.query_name = "mis0"; a.flag = 0; a.reference_id = 0; a.reference_start = 100
            a.mapping_quality = 60; a.cigar = [(0, 200), (3, 300), (0, 200)]
            a.query_sequence = gs[100:292] + gs[292:300].translate(flip) + gs[600:608].translate(flip) + gs[608:800]
            a.query_qualities = pysam.qualitystring_to_array("I" * 400)
            a.set_tag("XS", "+"); bf.write(a)
            for gi in range(10):
                b0 = 1300 + gi * 2500
                for i in range(25):
                    off = i % 5
                    r = pysam.AlignedSegment()
                    r.query_name = f"real{gi}_{i}"; r.flag = 0; r.reference_id = 0; r.reference_start = b0 + off
                    r.mapping_quality = 60; r.cigar = [(0, 200 - off), (3, 300), (0, 200)]
                    r.query_sequence = gs[b0 + off:b0 + 200] + gs[b0 + 500:b0 + 700]
                    r.query_qualities = pysam.qualitystring_to_array("I" * (400 - off))
                    r.set_tag("XS", "+"); bf.write(r)
        tx_dec = weft.assemble_reference(b_dec, os.path.join(td, "dec_sp.gtf"), ref_fasta=fa, guide_gtf=dgtf, threads=2)
        assert len(tx_dec) == 10 and all(t.exons[0][0] >= 1300 for t in tx_dec), f"Misaligned decoy -G read leaked: {tx_dec}"

        g[300:302] = list("GT"); g[598:600] = list("AG")
        gs = "".join(g)
        fa = os.path.join(td, "g_ln.fa")
        _write_fa(fa, {"chr1": gs})
        b_ln = os.path.join(td, "leadn.bam")
        with pysam.AlignmentFile(b_ln, "wb", header=hdr) as bf:
            for i in range(20):
                off = i % 5
                a = pysam.AlignedSegment()
                a.query_name = f"ln{i}"; a.flag = 0; a.reference_id = 0; a.reference_start = 50 + off
                a.mapping_quality = 60; a.cigar = [(3, 50), (0, 200 - off), (3, 300), (0, 200)]
                a.query_sequence = gs[100 + off:300] + gs[600:800]
                a.query_qualities = pysam.qualitystring_to_array("I" * (400 - off))
                a.set_tag("XS", "+"); bf.write(a)
        tx_ln = weft.assemble_reference(b_ln, os.path.join(td, "ln.gtf"), ref_fasta=fa, threads=2)
        assert len(tx_ln) == 1 and len(tx_ln[0].exons) == 2 and tx_ln[0].exons[0][0] <= 105, f"Leading-N dropped outer exon: {tx_ln}"

        with pytest.raises(RuntimeError):
            weft.assemble_reference(b_ln, os.path.join(td, "of.gtf"), ref_fasta=None, out_fasta=os.path.join(td, "of.fa"), threads=2)


def test_v012_terminal_insertion_cigar_preserves_outer_exons():
    """Spliced long reads with leading/trailing I, S+I, and N ops preserve both outer exons without coordinate shifts."""
    with tempfile.TemporaryDirectory() as td:
        g = list(_dna(5000, seed=820))
        g[1200:1202] = list("GT"); g[1498:1500] = list("AG")
        gs = "".join(g)
        fa = os.path.join(td, "g.fa")
        _write_fa(fa, {"chr1": gs})
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 5000}]}
        cases = [
            ("clean",    1000, [(0, 200), (3, 300), (0, 200)], "", ""),
            ("lead_n",    950, [(3, 50), (0, 200), (3, 300), (0, 200)], "", ""),
            ("lead_2i",  1000, [(1, 2), (0, 200), (3, 300), (0, 200)], "AC", ""),
            ("s10_2i",   1000, [(4, 10), (1, 2), (0, 200), (3, 300), (0, 200)], "GCTAGCTAGCAC", ""),
            ("trail_2i", 1000, [(0, 200), (3, 300), (0, 200), (1, 2)], "", "TG"),
            ("2i_s10",   1000, [(0, 200), (3, 300), (0, 200), (1, 2), (4, 10)], "", "TGGCTAGCTAGC"),
        ]
        for tag, rstart, base_cig, pre_seq, post_seq in cases:
            bp = os.path.join(td, f"{tag}.bam")
            with pysam.AlignmentFile(bp, "wb", header=hdr) as bf:
                for i in range(25):
                    off = i % 5
                    cig = list(base_cig)
                    for k, (op, ln) in enumerate(cig):
                        if op == 0:
                            cig[k] = (0, ln - off)
                            break
                    sq = pre_seq + gs[1000 + off:1200] + gs[1500:1700] + post_seq
                    a = pysam.AlignedSegment()
                    a.query_name = f"{tag}_{i}"; a.flag = 0; a.reference_id = 0
                    a.reference_start = rstart + off; a.mapping_quality = 60; a.cigar = cig
                    a.query_sequence = sq; a.query_qualities = pysam.qualitystring_to_array("I" * len(sq))
                    a.set_tag("XS", "+"); bf.write(a)
            tx = weft.assemble_reference(bp, os.path.join(td, f"{tag}.gtf"), ref_fasta=fa, threads=2)
            assert len(tx) == 1 and len(tx[0].exons) == 2 and tx[0].exons[0][0] <= 1005 and tx[0].exons[1][1] >= 1695, (
                f"Terminal CIGAR case {tag!r} dropped or shifted outer exon: {tx}"
            )


def test_v012_long_read_and_cell_matrix_nh_fractional_weighting():
    """Spliced long reads (> 300 bp) with NH=10 receive exact 1/10 fractional weight in both GTF abundance and --cell-matrix."""
    with tempfile.TemporaryDirectory() as td:
        g = list(_dna(5000, seed=821))
        g[1300:1302] = list("GT"); g[1598:1600] = list("AG")
        gs = "".join(g)
        fa = os.path.join(td, "g.fa")
        _write_fa(fa, {"chr1": gs})
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 5000}]}
        bp = os.path.join(td, "lr_nh10.bam")
        with pysam.AlignmentFile(bp, "wb", header=hdr) as bf:
            for i in range(40):
                off = i % 5
                sq = gs[1100 + off:1300] + gs[1600:1800]
                a = pysam.AlignedSegment()
                a.query_name = f"lr_{i}"; a.flag = 0; a.reference_id = 0
                a.reference_start = 1100 + off; a.mapping_quality = 60
                a.cigar = [(0, 200 - off), (3, 300), (0, 200)]
                a.query_sequence = sq; a.query_qualities = pysam.qualitystring_to_array("I" * len(sq))
                a.set_tag("XS", "+"); a.set_tag("NH", 10); a.set_tag("CB", "CELL1")
                bf.write(a)
        cm = os.path.join(td, "cm.tsv")
        tx = weft.assemble_reference(bp, os.path.join(td, "lr_nh10.gtf"), ref_fasta=fa, out_cell_matrix=cm, threads=2)
        assert len(tx) == 1 and 3.0 <= tx[0].abundance <= 5.0, f"Long-read NH=10 GTF abundance not 1/10 weighted: {tx}"
        rows = [ln.split("\t") for ln in open(cm).read().splitlines()[1:]]
        assert len(rows) == 1 and 3.0 <= float(rows[0][3]) <= 5.0, f"Long-read NH=10 cell-matrix count not 1/10 weighted: {rows}"


def test_v012_single_cell_identical_coord_and_stranded_umi_shuffle():
    """Distinct cells/UMIs at identical alignment coords assemble cleanly and --umi --stranded preserves opposite strands identically across read renamings."""
    with tempfile.TemporaryDirectory() as td:
        g = list(_dna(6000, seed=822))
        g[1200:1202] = list("GT"); g[1498:1500] = list("AG")
        g[3200:3202] = list("GT"); g[3498:3500] = list("AG")  # an intron of the forward strand
        g[3220:3222] = list("CT"); g[3478:3480] = list("AC")  # and one of the other strand within it
        gs = "".join(g)
        fa = os.path.join(td, "g.fa")
        _write_fa(fa, {"chr1": gs})
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 6000}]}
        bases = "ACGT"

        b_mc = os.path.join(td, "mc40.bam")
        b_mc_shuf = os.path.join(td, "mc40_shuf.bam")
        recs = []
        for ci in range(40):
            umi = "".join(bases[(ci >> (2 * k)) & 3] for k in range(10))
            recs.append((f"r_{ci:03d}", f"CELL_{ci:04d}", umi))
        for bp, order in [(b_mc, recs), (b_mc_shuf, list(reversed(recs)))]:
            with pysam.AlignmentFile(bp, "wb", header=hdr) as bf:
                for qn, cb, umi in order:
                    a = pysam.AlignedSegment()
                    a.query_name = qn; a.flag = 0; a.reference_id = 0; a.reference_start = 1000
                    a.mapping_quality = 60; a.cigar = [(0, 200), (3, 300), (0, 200)]
                    a.query_sequence = gs[1000:1200] + gs[1500:1700]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 400)
                    a.set_tag("XS", "+"); a.set_tag("CB", cb); a.set_tag("UB", umi)
                    bf.write(a)
        g_mc1, g_mc2 = os.path.join(td, "mc1.gtf"), os.path.join(td, "mc2.gtf")
        cm1, cm2 = os.path.join(td, "cm1.tsv"), os.path.join(td, "cm2.tsv")
        tx1 = weft.assemble_reference(b_mc, g_mc1, ref_fasta=fa, use_umi=True, out_cell_matrix=cm1, threads=2)
        weft.assemble_reference(b_mc_shuf, g_mc2, ref_fasta=fa, use_umi=True, out_cell_matrix=cm2, threads=2)
        assert len(tx1) == 1 and tx1[0].abundance >= 35.0, f"40-cell identical-coord gene dropped: {tx1}"
        assert _sha256(g_mc1) == _sha256(g_mc2) and _sha256(cm1) == _sha256(cm2)
        assert len(open(cm1).read().splitlines()) == 41

        b_mu = os.path.join(td, "mu30.bam")
        with pysam.AlignmentFile(b_mu, "wb", header=hdr) as bf:
            for ui in range(30):
                umi = "".join(bases[(ui >> (2 * k)) & 3] for k in range(10))
                a = pysam.AlignedSegment()
                a.query_name = f"u_{ui:03d}"; a.flag = 0; a.reference_id = 0; a.reference_start = 1000
                a.mapping_quality = 60; a.cigar = [(0, 200), (3, 300), (0, 200)]
                a.query_sequence = gs[1000:1200] + gs[1500:1700]
                a.query_qualities = pysam.qualitystring_to_array("I" * 400)
                a.set_tag("XS", "+"); a.set_tag("CB", "CELL_ONE"); a.set_tag("UB", umi)
                bf.write(a)
        tx_u = weft.assemble_reference(b_mu, os.path.join(td, "mu30.gtf"), ref_fasta=fa, use_umi=True, threads=2)
        assert len(tx_u) == 1 and tx_u[0].abundance >= 25.0, f"30-UMI identical-coord gene dropped: {tx_u}"

        # genes of both strands whose reads begin and end at the same places and have the same UMIs
        g_sa, g_sb = os.path.join(td, "sa.gtf"), os.path.join(td, "sb.gtf")
        for g_out, p_fwd, p_rev in [(g_sa, "a_fwd", "z_rev"), (g_sb, "z_fwd", "a_rev")]:
            bp = g_out + ".bam"
            with pysam.AlignmentFile(bp, "wb", header=hdr) as bf:
                for i in range(25):
                    umi = "".join(bases[(i >> (2 * k)) & 3] for k in range(10))
                    for flg, pref in [(0, p_fwd), (16, p_rev)]:
                        a = pysam.AlignedSegment()
                        a.query_name = f"{pref}_{i:02d}"; a.flag = flg; a.reference_id = 0; a.reference_start = 3000
                        n = 220 if flg else 200
                        a.mapping_quality = 60; a.cigar = [(0, n), (3, 700 - 2 * n), (0, n)]
                        a.query_sequence = gs[3000:3000 + n] + gs[3700 - n:3700]
                        a.query_qualities = pysam.qualitystring_to_array("I" * (2 * n))
                        a.set_tag("CB", "C1"); a.set_tag("UB", umi)
                        bf.write(a)
            txs = weft.assemble_reference(bp, g_out, ref_fasta=fa, stranded="forward", use_umi=True, threads=2)
            assert len(txs) == 2 and {t.strand for t in txs} == {"+", "-"}, f"Stranded UMI merged opposite strands: {txs}"
            assert all(20.0 <= t.abundance <= 30.0 for t in txs), f"Stranded UMI abundances skewed: {txs}"
        assert _sha256(g_sa) == _sha256(g_sb), "Stranded UMI output changed on query-name rename!"


def test_v012_guide_gtf_differential_rescue_multigene():
    """In a multi-gene GT-AG background, -G genuinely rescues a minor annotated AT-AC alternative donor absent without -G."""
    with tempfile.TemporaryDirectory() as td:
        g = list(_dna(80_000, seed=823))
        for gi in range(20):
            b0 = 500 + gi * 3000
            g[b0 + 200:b0 + 202] = list("GT"); g[b0 + 598:b0 + 600] = list("AG")
        b0 = 500
        g[b0 + 225:b0 + 227] = list("AT"); g[b0 + 623:b0 + 625] = list("AC")
        gs = "".join(g)
        fa = os.path.join(td, "mg.fa")
        _write_fa(fa, {"chr1": gs})
        guide = os.path.join(td, "alt_u12.gtf")
        open(guide, "w").write(
            f'chr1\tref\texon\t{b0 + 1}\t{b0 + 225}\t.\t+\t.\tgene_id "ALT"; transcript_id "ALT.1";\n'
            f'chr1\tref\texon\t{b0 + 626}\t{b0 + 825}\t.\t+\t.\tgene_id "ALT"; transcript_id "ALT.1";\n'
        )
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 80_000}]}
        bp = os.path.join(td, "mg.bam")
        with pysam.AlignmentFile(bp, "wb", header=hdr) as bf:
            for gi in range(20):
                g0 = 500 + gi * 3000
                n_r = 40 if gi == 0 else 25
                for j in range(n_r):
                    off = j % 5
                    a = pysam.AlignedSegment()
                    a.query_name = f"g{gi}_{j}"; a.flag = 0; a.reference_id = 0; a.reference_start = g0 + off
                    a.mapping_quality = 60; a.cigar = [(0, 200 - off), (3, 400), (0, 200)]
                    a.query_sequence = gs[g0 + off:g0 + 200] + gs[g0 + 600:g0 + 800]
                    a.query_qualities = pysam.qualitystring_to_array("I" * (400 - off))
                    a.set_tag("XS", "+"); bf.write(a)
                if gi == 0:
                    for j in range(3):
                        off = j * 3
                        a = pysam.AlignedSegment()
                        a.query_name = f"alt_{j}"; a.flag = 0; a.reference_id = 0; a.reference_start = g0 + off
                        a.mapping_quality = 60; a.cigar = [(0, 225 - off), (3, 400), (0, 200)]
                        a.query_sequence = gs[g0 + off:g0 + 225] + gs[g0 + 625:g0 + 825]
                        a.query_qualities = pysam.qualitystring_to_array("I" * (425 - off))
                        a.set_tag("XS", "+"); bf.write(a)
        tx_raw = weft.assemble_reference(bp, os.path.join(td, "raw.gtf"), ref_fasta=fa, threads=2)
        tx_g = weft.assemble_reference(bp, os.path.join(td, "g.gtf"), ref_fasta=fa, guide_gtf=guide, threads=2)
        has_alt = lambda lst: any(any((t.exons[i][1], t.exons[i + 1][0]) == (b0 + 225, b0 + 626) for i in range(len(t.exons) - 1)) for t in lst)
        sure = lambda lst: max([t.found_again for t in lst if has_alt([t])], default=0.0)
        assert has_alt(tx_g), f"-G failed to rescue annotated minor AT-AC alt intron: {len(tx_g)}"
        assert sure(tx_g) > sure(tx_raw), f"-G adds nothing to 3 reads of a minor AT-AC alt intron: {sure(tx_raw)}, {sure(tx_g)}"


def test_v012_shared_umi_across_cells_sq_cell_matrix_and_output_independence():
    """40 cells sharing one UMI assemble cleanly; @SQ reversal gives byte-identical cell_matrix.tsv; --cell-matrix alone never changes GTF; multi-BAM --umi deduplicates across files."""
    with tempfile.TemporaryDirectory() as td:
        gA = list(_dna(5000, seed=830)); gA[1200:1202] = list("GT"); gA[1498:1500] = list("AG")
        gB = list(_dna(5000, seed=831)); gB[1200:1202] = list("GT"); gB[1498:1500] = list("AG")
        sA, sB = "".join(gA), "".join(gB)
        fa = os.path.join(td, "ab.fa")
        _write_fa(fa, {"chrA": sA, "chrB": sB})
        hdr_ab = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrA", "LN": 5000}, {"SN": "chrB", "LN": 5000}]}
        hdr_ba = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrB", "LN": 5000}, {"SN": "chrA", "LN": 5000}]}

        b_ab, b_ba = os.path.join(td, "ab.bam"), os.path.join(td, "ba.bam")
        for bp, hdr, order in [(b_ab, hdr_ab, [(0, sA), (1, sB)]), (b_ba, hdr_ba, [(0, sB), (1, sA)])]:
            with pysam.AlignmentFile(bp, "wb", header=hdr) as bf:
                for rid_c, seq in order:
                    for ci in range(40):
                        a = pysam.AlignedSegment()
                        a.query_name = f"c{rid_c}_{ci:03d}"; a.flag = 0; a.reference_id = rid_c; a.reference_start = 1000
                        a.mapping_quality = 60; a.cigar = [(0, 200), (3, 300), (0, 200)]
                        a.query_sequence = seq[1000:1200] + seq[1500:1700]
                        a.query_qualities = pysam.qualitystring_to_array("I" * 400)
                        a.set_tag("XS", "+"); a.set_tag("CB", f"CELL_{ci:04d}"); a.set_tag("UB", "AAAAAAAAAA")
                        bf.write(a)
        g1, g2 = os.path.join(td, "g1.gtf"), os.path.join(td, "g2.gtf")
        cm1, cm2 = os.path.join(td, "cm1.tsv"), os.path.join(td, "cm2.tsv")
        tx1 = weft.assemble_reference(b_ab, g1, ref_fasta=fa, use_umi=True, out_cell_matrix=cm1, threads=2)
        weft.assemble_reference(b_ba, g2, ref_fasta=fa, use_umi=True, out_cell_matrix=cm2, threads=2)
        assert len(tx1) == 2 and all(t.abundance >= 35.0 for t in tx1), f"Shared-UMI 40-cell genes dropped: {tx1}"
        assert _sha256(g1) == _sha256(g2), "GTF changed under @SQ reversal!"
        assert _sha256(cm1) == _sha256(cm2), "cell_matrix.tsv row order changed under @SQ reversal!"
        assert len(open(cm1).read().splitlines()) == 81

        b_ind = os.path.join(td, "ind.bam")
        with pysam.AlignmentFile(b_ind, "wb", header=hdr_ab) as bf:
            for ci in range(30):
                off = ci % 5
                a = pysam.AlignedSegment()
                a.query_name = f"r_{ci}"; a.flag = 0; a.reference_id = 0; a.reference_start = 1000 + off
                a.mapping_quality = 60; a.cigar = [(0, 200 - off), (3, 300), (0, 200)]
                a.query_sequence = sA[1000 + off:1200] + sA[1500:1700]
                a.query_qualities = pysam.qualitystring_to_array("I" * (400 - off))
                a.set_tag("XS", "+"); a.set_tag("CB", f"CELL_{ci:04d}")
                bf.write(a)
        g_nocm, g_cm = os.path.join(td, "nocm.gtf"), os.path.join(td, "withcm.gtf")
        weft.assemble_reference(b_ind, g_nocm, ref_fasta=fa, use_umi=False, threads=2)
        weft.assemble_reference(b_ind, g_cm, ref_fasta=fa, use_umi=False, out_cell_matrix=os.path.join(td, "ind_cm.tsv"), threads=2)
        assert _sha256(g_nocm) == _sha256(g_cm), "Requesting --cell-matrix altered assembled GTF when use_umi=False!"

        b_m1, b_m2 = os.path.join(td, "m1.bam"), os.path.join(td, "m2.bam")
        for bp in (b_m1, b_m2):
            with pysam.AlignmentFile(bp, "wb", header=hdr_ab) as bf:
                for ci in range(25):
                    a = pysam.AlignedSegment()
                    a.query_name = f"dup_{os.path.basename(bp)}_{ci}"; a.flag = 0; a.reference_id = 0; a.reference_start = 1000
                    a.mapping_quality = 60; a.cigar = [(0, 200), (3, 300), (0, 200)]
                    a.query_sequence = sA[1000:1200] + sA[1500:1700]
                    a.query_qualities = pysam.qualitystring_to_array("I" * 400)
                    a.set_tag("XS", "+"); a.set_tag("CB", f"CELL_{ci:04d}"); a.set_tag("UB", "ACGTACGTAC")
                    bf.write(a)
        gm12, gm21 = os.path.join(td, "m12.gtf"), os.path.join(td, "m21.gtf")
        tx_m12 = weft.assemble_reference([b_m1, b_m2], gm12, ref_fasta=fa, use_umi=True, threads=2)
        weft.assemble_reference([b_m2, b_m1], gm21, ref_fasta=fa, use_umi=True, threads=2)
        assert len(tx_m12) == 1 and 20.0 <= tx_m12[0].abundance <= 30.0, f"Multi-BAM UMI failed to collapse across files: {tx_m12}"
        assert _sha256(gm12) == _sha256(gm21), "Multi-BAM UMI output changed on file-order swap!"


def test_v012_malformed_huge_cigar_1bp_n_and_bgzf_eof_safety():
    """1-bp N CIGAR ops never read OOB in Bam::strand; huge corrupt CIGARs never overflow signed int32."""
    import struct, zlib
    with tempfile.TemporaryDirectory() as td:
        gs = _dna(5000, seed=832)
        fa = os.path.join(td, "g.fa")
        _write_fa(fa, {"chr1": gs})
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 5000}]}

        b_1n = os.path.join(td, "one_bp_n.bam")
        with pysam.AlignmentFile(b_1n, "wb", header=hdr) as bf:
            for i in range(10):
                a = pysam.AlignedSegment()
                a.query_name = f"n1_{i}"; a.flag = 0; a.reference_id = 0; a.reference_start = 0
                a.mapping_quality = 60; a.cigar = [(0, 1), (3, 1), (0, 50)]
                a.query_sequence = gs[0:1] + gs[2:52]; a.query_qualities = pysam.qualitystring_to_array("I" * 51)
                bf.write(a)
        tx_1n = weft.assemble_reference(b_1n, os.path.join(td, "one_bp_n.gtf"), ref_fasta=fa, threads=2)
        assert isinstance(tx_1n, list)

        def bgzf_block(payload: bytes) -> bytes:
            co = zlib.compressobj(6, zlib.DEFLATED, -15)
            cdata = co.compress(payload) + co.flush()
            bsize = 18 + len(cdata) + 8 - 1
            crc = zlib.crc32(payload) & 0xffffffff
            return struct.pack("<BBBBIBBHBBHH", 31, 139, 8, 4, 0, 0, 255, 6, 66, 67, 2, bsize) + cdata + struct.pack("<II", crc, len(payload))
        bam_hdr = b"BAM\x01" + struct.pack("<i", 0) + struct.pack("<i", 1) + struct.pack("<i", 5) + b"chr1\x00" + struct.pack("<i", 5000)
        qname = b"badcig\x00"
        cigar = struct.pack("<9I", *([(0x0fffffff << 4) | 4] * 9))
        seq_bytes = b"\x11" * 10
        qual_bytes = b"\x28" * 20
        rec_body = struct.pack("<iiBBHHHiiii", 0, 100, len(qname), 60, 0, 9, 0, 20, -1, -1, 0) + qname + cigar + seq_bytes + qual_bytes
        rec = struct.pack("<i", len(rec_body)) + rec_body
        b_huge = os.path.join(td, "huge_cig.bam")
        open(b_huge, "wb").write(bgzf_block(bam_hdr + rec) + bgzf_block(b""))
        tx_huge = weft.assemble_reference(b_huge, os.path.join(td, "huge.gtf"), ref_fasta=fa, threads=2)
        assert tx_huge == []

        eof_blk = bgzf_block(b"")
        target = 1 << 21
        for extra in range(0, 200):
            pad = hashlib.sha256(str(extra).encode()).hexdigest().encode() * ((extra // 32) + 1)
            cand = b"@CO\t" + pad[:extra] + b"\n"
            bh = b"BAM\x01" + struct.pack("<i", len(cand)) + cand + struct.pack("<i", 1) + struct.pack("<i", 5) + b"chr1\x00" + struct.pack("<i", 5000)
            hb = bgzf_block(bh)
            if (target - len(hb)) % len(eof_blk) == 0:
                b_exact = os.path.join(td, "exact_2m.bam")
                open(b_exact, "wb").write(hb + eof_blk * ((target - len(hb)) // len(eof_blk)))
                assert os.path.getsize(b_exact) == target
                tx_ex = weft.assemble_reference(b_exact, os.path.join(td, "exact_2m.gtf"), ref_fasta=fa, threads=1)
                assert tx_ex == []
                break
        else:
            raise AssertionError("Could not construct exact 2 MiB BGZF BAM")
