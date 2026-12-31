"""Introns, starts and ends judged by the whole sample: what looks like one but is none, and what is easily missed."""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pysam
import weft


def _genome(n, seed):
    return np.random.default_rng(seed).choice(list("ACGT"), size=n)


def _write(td, g, reads, name="x"):
    """The genome as FASTA, and reads as (start, blocks and gaps, strand or None) with the bases of the genome as BAM."""
    fa, bam = os.path.join(td, name + ".fa"), os.path.join(td, name + ".bam")
    seq = "".join(g)
    with open(fa, "w") as f:
        f.write(">chr1\n" + seq + "\n")
    pysam.faidx(fa)
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
    with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
        for i, (at, blocks, strand) in sorted(enumerate(reads), key=lambda r: r[1][0]):
            a = pysam.AlignedSegment()
            a.query_name, a.flag, a.reference_id, a.reference_start, a.mapping_quality = f"r{i}", 0, 0, at, 60
            a.cigar = [(3 if k % 2 else 0, n) for k, n in enumerate(blocks)]
            x, s = at, []
            for k, n in enumerate(blocks):
                if k % 2 == 0:
                    s.append(seq[x:x + n])
                x += n
            a.query_sequence = "".join(s)
            a.query_qualities = pysam.qualitystring_to_array("I" * len(a.query_sequence))
            a.set_tag("NM", 0)
            if strand:
                a.set_tag("XS", strand)
            out.write(a)
    return fa, bam


def _run(td, g, reads, name="x", guide=None):
    fa, bam = _write(td, g, reads, name)
    return weft.assemble_reference(bam, os.path.join(td, name + ".gtf"), ref_fasta=fa, guide_gtf=guide, threads=2)


def _read(exons, first, last):
    """An alignment that shows the bases first .. last of a transcript."""
    at, blocks, gone = None, [], 0
    for k, (a, b) in enumerate(exons):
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


def _chain(exons):
    return tuple((a[1], b[0]) for a, b in zip(exons, exons[1:]))


def _chains(txs):
    return {_chain([(a - 1, b) for a, b in t.exons]) for t in txs}


def test_false_junctions_seen_by_a_few_reads_each_give_no_transcript():
    """200 junctions between GT and AG at random places, each with 2 to 5 reads that fit the genome without a mistake."""
    for few, seed in (((2, 3), 11), ((5, 5), 12)):
        rng = np.random.default_rng(seed)
        g = _genome(1_000_000, seed)
        reads = []
        for i in range(200):
            left = 2000 + 4900 * i + int(rng.integers(0, 500))
            right = left + int(rng.integers(100, 3500))
            while "".join(g[left:left + 2]) != "GT":
                left += 1
            while "".join(g[right - 2:right]) != "AG":
                right += 1
            for _ in range(int(rng.integers(few[0], few[1] + 1))):
                a = int(rng.integers(20, 80))
                reads.append((left - a, [a, right - left, 100 - a], "+"))
        with tempfile.TemporaryDirectory() as td:
            txs = _run(td, g, reads)
        assert sum(len(t.exons) > 1 for t in txs) == 0, f"{few} reads each: {len(txs)} of 200 false junctions called"


def test_gaps_between_a_sample_and_its_genome_are_no_introns():
    """Genomic DNA at 12-fold depth of a sample that lacks 150 pieces of the genome: every read there shows the gap."""
    rng = np.random.default_rng(21)
    n = 600_000
    g = _genome(n, 21)
    gaps = [(2000 + 3900 * i + int(rng.integers(0, 300)), int(rng.integers(40, 3000))) for i in range(150)]
    reads = []
    for at in np.sort(rng.integers(0, n - 4000, size=n * 12 // 150)):
        at = int(at)
        blocks, x, left = [], at, 150
        for a, size in gaps:
            if a + size <= x:
                continue
            if a <= x:  # within a gap there is no read
                left = 0
                break
            if a >= x + left:
                break
            blocks += [a - x, size]
            left -= a - x
            x = a + size
        if left < 5 or (blocks and blocks[0] < 5):
            continue
        reads.append((at, blocks + [left], None))
    assert sum(len(b) > 1 for _, b, _ in reads) > 1000
    with tempfile.TemporaryDirectory() as td:
        txs = _run(td, g, reads)
    assert sum(len(t.exons) > 1 for t in txs) == 0, f"{len(txs)} transcripts from gaps in genomic DNA"


def test_transcripts_that_begin_at_different_places_of_one_exon():
    """Two transcripts begin in an exon of two others; the introns of the shortest one are all in a longer one."""
    exon = [(1000, 1150), (1400, 1520), (1800, 2050), (2400, 2500), (2800, 3100), (3500, 3800)]
    short = (2800, 2950)
    true = [exon, exon[:4] + [short], [(1840, 2050)] + exon[3:], [(1960, 2050), exon[3], short]]
    g = _genome(6000, 31)
    for (_, a), (b, _) in list(zip(exon, exon[1:])):
        g[a:a + 2], g[b - 2:b] = list("GT"), list("AG")
    rng = np.random.default_rng(3)
    reads = []
    for t, n in zip(true, (60, 60, 50, 40)):
        size = sum(b - a for a, b in t)
        for _ in range(n):
            reads.append((*_read(t, int(rng.integers(0, 6)), size - int(rng.integers(0, 6))), "+"))
    with tempfile.TemporaryDirectory() as td:
        txs = _run(td, g, reads)
    got = {_chain([(a - 1, b) for a, b in t.exons]): t for t in txs}
    assert set(got) == {_chain(t) for t in true}, f"{[t.exons for t in txs]}"
    assert abs(got[_chain(true[2])].exons[0][0] - 1841) <= 10, f"{got[_chain(true[2])].exons}"


def _gene(g, rng, at, n, five, three):
    """n exons from one place on, with these bases around the splice sites."""
    exon = []
    for _ in range(n):
        size = int(rng.integers(150, 260))
        exon.append((at, at + size))
        at += size + int(rng.integers(300, 600))
    for (_, a), (b, _) in zip(exon, exon[1:]):
        g[a - len(five) + 6:a + 6], g[b - len(three) + 1:b + 1] = list(five), list(three)
    return exon


def test_genes_with_splice_sites_of_another_kind_beside_ordinary_ones():
    """As spike-ins, a virus or a second species: nothing but GT and AG is at the introns of three of 63 genes."""
    rng = np.random.default_rng(41)
    g = _genome(65 * 6000, 41)
    other = set(rng.choice(63, 3, replace=False).tolist())
    genes, reads = [], []
    for k in range(63):
        exon = _gene(g, rng, 6000 * (k + 1), 6, "CAGGTAAGT", "TTTTTCTTTTCCTTTTGCAGG")
        if k in other:
            for (_, a), (b, _) in zip(exon, exon[1:]):
                g[a - 3:a], g[a + 2:a + 6], g[b - 20:b - 2] = _genome(3, a), _genome(4, b), _genome(18, a + b)
        size = sum(b - a for a, b in exon)
        for _ in range(20):
            reads.append((*_read(exon, int(rng.integers(0, 12)), size - int(rng.integers(0, 12))), "+"))
        genes.append(exon)
    with tempfile.TemporaryDirectory() as td:
        got = _chains(_run(td, g, reads))
    missed = [k for k, exon in enumerate(genes) if _chain(exon) not in got]
    assert not missed, f"genes missed: {missed}, of another kind are {sorted(other)}"


def test_transcripts_that_begin_where_more_molecules_do_than_by_chance():
    """In each of 20 genes, 9 of 69 molecules begin at one place inside an exon; a few of the others are broken anywhere."""
    rng = np.random.default_rng(51)
    g = _genome(22 * 6000, 51)
    whole, short, reads = set(), set(), []
    for k in range(20):
        exon = _gene(g, rng, 6000 * (k + 1), 7, "CAGGTAAGT", "TTTTTCTTTTCCTTTTGCAGG")
        q = int(rng.integers(2, 5))
        part = [(exon[q][0] + int(rng.integers(60, 100)), exon[q][1])] + exon[q + 1:]
        whole.add(_chain(exon)), short.add(_chain(part))
        for t, n in ((exon, 60), (part, 9)):
            size = sum(b - a for a, b in t)
            for _ in range(n):
                first = int(rng.integers(0, 4)) if rng.random() > 0.05 else int(rng.integers(0, size - 120))
                reads.append((*_read(t, first, size - int(rng.integers(0, 4))), "+"))
    with tempfile.TemporaryDirectory() as td:
        got = _chains(_run(td, g, reads))
    assert whole <= got
    assert len(short & got) >= 18, f"{len(short & got)} of 20 short transcripts found"
    assert len(got - whole - short) <= 2, f"{len(got - whole - short)} others"


def test_genome_length_mismatch_reports_real_error_detail():
    """BAM-vs-FASTA contig-length mismatch reports the actual length mismatch, not a generic BAM error."""
    import pytest
    g = _genome(4000, 91)
    with tempfile.TemporaryDirectory() as td:
        _, bam = _write(td, g, [(3200, [100], "+")], name="ok")
        bad_fa = os.path.join(td, "short.fa")
        with open(bad_fa, "w") as f:
            f.write(">chr1\n" + "".join(g[:3000]) + "\n")
        pysam.faidx(bad_fa)
        with pytest.raises(OSError) as excinfo:
            weft.assemble_reference(bam, os.path.join(td, "out.gtf"), ref_fasta=bad_fa, threads=1)
        msg = str(excinfo.value).lower()
        assert "chr1" in msg and "length" in msg, f"Expected contig-length mismatch detail, got: {excinfo.value!r}"


def test_truncated_aux_tags_ts_dot_and_unterminated_z_are_memory_safe():
    """Malformed aux tags (truncated int/short, unterminated Z, ts:A:.) never OOB-read or invent a strand."""
    import struct, zlib

    def bgzf_block(payload: bytes) -> bytes:
        co = zlib.compressobj(6, zlib.DEFLATED, -15)
        cdata = co.compress(payload) + co.flush()
        bsize = 18 + len(cdata) + 8 - 1
        crc = zlib.crc32(payload) & 0xffffffff
        return struct.pack("<BBBBIBBHBBHH", 31, 139, 8, 4, 0, 0, 255, 6, 66, 67, 2, bsize) + cdata + struct.pack("<II", crc, len(payload))

    g = _genome(5000, 92)
    g[1200:1202], g[1498:1500] = list("GT"), list("AG")
    seq_full = "".join(g)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        with open(fa, "w") as f:
            f.write(">chr1\n" + seq_full + "\n")
        pysam.faidx(fa)
        bam_hdr = b"BAM\x01" + struct.pack("<i", 0) + struct.pack("<i", 1) + struct.pack("<i", 5) + b"chr1\x00" + struct.pack("<i", 5000)
        qname = b"trunc\x00"
        cigar = struct.pack("<I", (100 << 4) | 0)
        seq_b = b"\x11" * 50
        qual_b = b"\x28" * 100
        base_rec = struct.pack("<iiBBHHHiiii", 0, 100, len(qname), 60, 0, 1, 0, 100, -1, -1, 0) + qname + cigar + seq_b + qual_b
        # Truncated 'i' tag (only 2 bytes), truncated 's' tag (1 byte), unterminated 'Z' tag
        recs = b""
        for bad_aux in (b"NHi\x01\x00", b"NMs\x01", b"XSZ+"):
            rb = base_rec + bad_aux
            recs += struct.pack("<i", len(rb)) + rb
        b_tr = os.path.join(td, "trunc_aux.bam")
        with open(b_tr, "wb") as f:
            f.write(bgzf_block(bam_hdr + recs) + bgzf_block(b""))
        txs = weft.assemble_reference(b_tr, os.path.join(td, "trunc_aux.gtf"), ref_fasta=fa, threads=1)
        assert isinstance(txs, list)

        # ts:A:. (unknown strand from minimap2) must NOT override GT-AG motif strand on forward exon!
        b_ts = os.path.join(td, "ts_dot.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 5000}]}
        with pysam.AlignmentFile(b_ts, "wb", header=hdr) as out:
            for i in range(25):
                a = pysam.AlignedSegment()
                a.query_name = f"ts_{i}"; a.flag = 0; a.reference_id = 0; a.reference_start = 1000 + (i % 5)
                a.mapping_quality = 60; a.cigar = [(0, 200 - (i % 5)), (3, 300), (0, 200)]
                a.query_sequence = seq_full[1000 + (i % 5):1200] + seq_full[1500:1700]
                a.query_qualities = pysam.qualitystring_to_array("I" * len(a.query_sequence))
                a.set_tag("ts", ".", value_type="A"); a.set_tag("NM", 0)
                out.write(a)
        tx_ts = weft.assemble_reference(b_ts, os.path.join(td, "ts_dot.gtf"), ref_fasta=fa, threads=2)
        assert len(tx_ts) == 1 and tx_ts[0].strand == "+", f"ts:A:. corrupted GT-AG strand: {tx_ts}"


def test_reciprocal_mate_matching_and_empty_tmpdir_fallback():
    """Non-reciprocal pnext does not falsely pair mates across distant genes, and empty WEFT_TMPDIR falls back cleanly."""
    g = _genome(12000, 93)
    g[1200:1202], g[1498:1500] = list("GT"), list("AG")
    g[4200:4202], g[4498:4500] = list("GT"), list("AG")
    seq_full = "".join(g)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        with open(fa, "w") as f:
            f.write(">chr1\n" + seq_full + "\n")
        pysam.faidx(fa)
        b_pe = os.path.join(td, "pe.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 12000}]}
        recs = []
        for i in range(25):
            off = i % 5
            recs.append((1000 + off, 0x1 | 0x40, 4000 + off, f"nr_{i}", [(0, 200 - off), (3, 300), (0, 200)], seq_full[1000 + off:1200] + seq_full[1500:1700]))
            recs.append((4000 + off, 0x1 | 0x80 | 0x10, 9000, f"nr_{i}", [(0, 200 - off), (3, 300), (0, 200)], seq_full[4000 + off:4200] + seq_full[4500:4700]))
        with pysam.AlignmentFile(b_pe, "wb", header=hdr) as out:
            for pos, flg, pnext, qn, cig, sq in sorted(recs, key=lambda r: r[0]):
                a = pysam.AlignedSegment()
                a.query_name = qn; a.flag = flg; a.reference_id = 0; a.reference_start = pos
                a.next_reference_id = 0; a.next_reference_start = pnext
                a.mapping_quality = 60; a.cigar = cig
                a.query_sequence = sq; a.query_qualities = pysam.qualitystring_to_array("I" * len(sq))
                a.set_tag("XS", "+"); a.set_tag("NM", 0)
                out.write(a)
        old_wt = os.environ.get("WEFT_TMPDIR")
        os.environ["WEFT_TMPDIR"] = ""
        try:
            txs = weft.assemble_reference(b_pe, os.path.join(td, "pe.gtf"), ref_fasta=fa, threads=2)
        finally:
            if old_wt is None:
                os.environ.pop("WEFT_TMPDIR", None)
            else:
                os.environ["WEFT_TMPDIR"] = old_wt
        assert len(txs) == 2 and all(len(t.exons) == 2 and t.strand == "+" for t in txs), f"Non-reciprocal mate falsely bridged or empty WEFT_TMPDIR failed: {txs}"


def test_a_guide_helps_on_both_strands_alike():
    """Rare forms of 40 genes that an annotation holds, and the mirror image of all of it."""
    rng = np.random.default_rng(14)
    size = 5000
    g = _genome(42 * size, 14)
    genes, reads = [], []
    for k in range(40):
        x, exon = size * (k + 1), []
        for _ in range(5):
            w = int(rng.integers(150, 260))
            exon.append((x, x + w))
            x += w + int(rng.integers(200, 600))
        for (_, a), (b, _) in zip(exon, exon[1:]):
            g[a - 3:a + 6], g[b - 20:b + 1] = list("CAGGTAAGT"), list("TTTTTCTTTTCCTTTTGCAGG")
        gone = int(rng.integers(1, 4))
        rare = exon[:gone] + exon[gone + 1:]
        genes += [exon, rare]
        for t, n in ((exon, 40), (rare, int(rng.choice((1, 1, 1, 2, 2, 3))))):
            length = sum(b - a for a, b in t)
            for _ in range(n):
                reads.append((*_read(t, int(rng.integers(0, 4)), length - int(rng.integers(0, 4))), "+"))
    end, other = len(g), dict(zip("ACGT", "TGCA"))
    mirror = [other[x] for x in reversed(g)]
    back = [(end - at - sum(blocks), blocks[::-1], "-") for at, blocks, _ in reads]
    found = {}
    with tempfile.TemporaryDirectory() as td:
        for strand, seq, r in (("+", g, reads), ("-", mirror, back)):
            guide = os.path.join(td, "guide.gtf")
            with open(guide, "w") as f:
                for i, t in enumerate(genes):
                    for a, b in t if strand == "+" else [(end - b, end - a) for a, b in t]:
                        f.write(f'chr1\tx\texon\t{a + 1}\t{b}\t.\t{strand}\t.\tgene_id "g{i}"; transcript_id "t{i}";\n')
            for name in (None, guide):
                chains = _chains(_run(td, seq, r, guide=name))
                if strand == "-":
                    chains = {tuple((end - b, end - a) for a, b in reversed(c)) for c in chains}
                found[strand, name is not None] = chains
    assert found["+", False] == found["-", False] and found["+", True] == found["-", True]
    common, rare = {_chain(t) for t in genes[::2]}, {_chain(t) for t in genes[1::2]}
    assert common <= found["+", False] and common <= found["+", True] <= common | rare
    assert len(found["+", True]) >= len(found["+", False]) + 10, f"{[len(x) for x in found.values()]}"


def test_zero_exon_block_leading_d_cigar_negative_pnext_and_65536_umi_blocks_memory_safe():
    """Zero-block CIGARs (2S18I), leading/trailing D+N CIGARs, pnext=INT32_MIN, and >=65536-block UMI merges are ASan/UBSan safe."""
    import struct, zlib

    def bgzf_block(payload: bytes) -> bytes:
        co = zlib.compressobj(6, zlib.DEFLATED, -15)
        cdata = co.compress(payload) + co.flush()
        bsize = 18 + len(cdata) + 8 - 1
        crc = zlib.crc32(payload) & 0xffffffff
        return struct.pack("<BBBBIBBHBBHH", 31, 139, 8, 4, 0, 0, 255, 6, 66, 67, 2, bsize) + cdata + struct.pack("<II", crc, len(payload))

    g = _genome(160_000, 99)
    for base_pos in (1000, 4000):
        g[base_pos + 200:base_pos + 202] = list("GT")
        g[base_pos + 498:base_pos + 500] = list("AG")
    seq = "".join(g)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        with open(fa, "w") as f:
            f.write(">chr1\n" + seq + "\n>chr2\n" + seq[:10_000] + "\n")
        pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}, {"SN": "chr2", "LN": 10_000}]}

        # 1. Zero-exon-block read (2S 18I, NM:i:18) both alone and preceded by valid reads
        b_z = os.path.join(td, "zero_blk.bam")
        with pysam.AlignmentFile(b_z, "wb", header=hdr) as out:
            a = pysam.AlignedSegment()
            a.query_name = "z0"; a.flag = 0; a.reference_id = 0; a.reference_start = 1000
            a.mapping_quality = 60; a.cigar = [(4, 2), (1, 18)]
            a.query_sequence = "A" * 20; a.query_qualities = pysam.qualitystring_to_array("I" * 20)
            a.set_tag("NM", 18); out.write(a)
        assert weft.assemble_reference(b_z, os.path.join(td, "zero_blk.gtf"), ref_fasta=fa, threads=1) == []

        # 2. Leading/trailing D+N CIGARs (10D 100N 300M, 300M 100N 10D, 100N 2M 100N 310M 100N 2M)
        b_dn = os.path.join(td, "dn_cig.bam")
        with pysam.AlignmentFile(b_dn, "wb", header=hdr) as out:
            for nm, cig, qlen in [
                ("d0", [(2, 10), (3, 100), (0, 300)], 300),
                ("d1", [(0, 300), (3, 100), (2, 10)], 300),
                ("d2", [(3, 100), (0, 2), (3, 100), (0, 310), (3, 100), (0, 2)], 314),
            ]:
                a = pysam.AlignedSegment()
                a.query_name = nm; a.flag = 0; a.reference_id = 0; a.reference_start = 1000
                a.mapping_quality = 60; a.cigar = cig
                a.query_sequence = "A" * qlen; a.query_qualities = pysam.qualitystring_to_array("I" * qlen)
                a.set_tag("NM", 0); out.write(a)
        assert isinstance(weft.assemble_reference(b_dn, os.path.join(td, "dn_cig.gtf"), ref_fasta=fa, threads=1), list)

        # 3. Malformed negative pnext = INT32_MIN (must not trigger UBSan signed overflow)
        bam_hdr = b"BAM\x01" + struct.pack("<i", 0) + struct.pack("<i", 1) + struct.pack("<i", 5) + b"chr1\x00" + struct.pack("<i", len(seq))
        qn = b"negpn\x00"
        cig = struct.pack("<I", (100 << 4) | 0)
        rec_b = struct.pack("<iiBBHHHiiii", 0, 1000, len(qn), 60, 0, 1, 0x41, 100, 0, -2147483648, 0) + qn + cig + (b"\x11" * 50) + (b"\x28" * 100)
        b_pn = os.path.join(td, "neg_pnext.bam")
        open(b_pn, "wb").write(bgzf_block(bam_hdr + struct.pack("<i", len(rec_b)) + rec_b) + bgzf_block(b""))
        assert isinstance(weft.assemble_reference(b_pn, os.path.join(td, "neg_pnext.gtf"), ref_fasta=fa, threads=1), list)

        # 4. >= 65,536 exon blocks via standard 16-bit BAM records under --umi (tests int Molecules::cut widening!)
        b_65k = os.path.join(td, "umi_65k.bam")
        n_blk = 21846  # 3 overlapping reads -> 21846*3 - 2 = 65,536 blocks!
        with pysam.AlignmentFile(b_65k, "wb", header=hdr) as out:
            for idx, start_blk in enumerate((0, n_blk - 1, 2 * (n_blk - 1))):
                pos = 100 + 2 * start_blk
                a = pysam.AlignedSegment()
                a.query_name = f"u65k_{idx}"; a.flag = 0; a.reference_id = 0; a.reference_start = pos
                a.mapping_quality = 60
                cig_ops = [(4, 10)] + [(0, 1) if k % 2 == 0 else (3, 1) for k in range(2 * n_blk - 1)] + [(4, 10)]
                a.cigar = cig_ops
                a.query_sequence = "A" * (n_blk + 20)
                a.query_qualities = pysam.qualitystring_to_array("I" * (n_blk + 20))
                a.set_tag("XS", "+"); a.set_tag("CB", "C1"); a.set_tag("UB", "ACGTACGTAC"); a.set_tag("NM", 0)
                out.write(a)
            # Two valid multi-exon genes on chr2 so Clues runs over chr1's 65,536-block molecule
            for base_pos in (1000, 4000):
                for i in range(20):
                    off = i % 5
                    a = pysam.AlignedSegment()
                    a.query_name = f"g_{base_pos}_{i}"; a.flag = 0; a.reference_id = 1; a.reference_start = base_pos + off
                    a.mapping_quality = 60; a.cigar = [(0, 200 - off), (3, 300), (0, 200)]
                    a.query_sequence = seq[base_pos + off:base_pos + 200] + seq[base_pos + 500:base_pos + 700]
                    a.query_qualities = pysam.qualitystring_to_array("I" * len(a.query_sequence))
                    a.set_tag("XS", "+"); a.set_tag("CB", f"C{i%4}"); a.set_tag("UB", f"ACGTACGT{i:02d}".replace("0","A").replace("1","C").replace("2","G").replace("3","T")[:10])
                    a.set_tag("NM", 0); out.write(a)
        tx_65k = weft.assemble_reference(b_65k, os.path.join(td, "umi_65k.gtf"), ref_fasta=fa, use_umi=True, threads=2)
        assert isinstance(tx_65k, list)
