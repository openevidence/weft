"""What one part of a sample shows must not undo what the molecules of a gene show themselves."""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pysam
import pytest
import weft
from test_v013_introns_and_starts import _chain, _chains, _gene, _genome, _read, _run, _write
from test_v014_annotation import ACCEPTOR, DONOR, _guide, _whole


def _size(exon):
    return sum(b - a for a, b in exon)


def _found(txs):
    return {_chain([(a - 1, b) for a, b in t.exons]): t.found_again for t in txs if len(t.exons) > 1}


def _coding(g, rng, exon):
    """Codons and no stop but the last one in these exons; the bases at the splice sites stay."""
    codon = ["GCT", "GCC", "GAA", "GAG", "CAA", "CAG", "AAA", "AAG", "GGT", "GGC", "CTT", "CTG", "ATT", "ATC", "GTT", "ACC", "CCT"]
    bases = list("ATG" + "".join(codon[i] for i in rng.integers(0, len(codon), size=_size(exon) // 3)))
    at = [x for k, (a, b) in enumerate(exon) for x in range(a + (k > 0), b - 3 * (k + 1 < len(exon)))]
    kept = [x for a, b in exon for x in range(a, b)]
    for x, c in zip(kept, bases):
        if x in set(at):
            g[x] = c
    g[exon[-1][1] - 30:exon[-1][1] - 27] = list("TAA")


def test_introns_beside_much_that_is_not_spliced():
    """20 genes with 80 molecules each, 40 with two, and 20 longer ones with 200, beside single molecules of the genome itself
    over 0 or 16 million bases. A copy of a gene without its introns would be as deep as the genome."""
    rng = np.random.default_rng(1610)
    g = _genome(17_000_000, 1610)
    some = [_gene(g, rng, 2000 + 9000 * k, 4, DONOR, ACCEPTOR) for k in range(20)]
    long_ = [_gene(g, rng, 200_000 + 12000 * k, 12, DONOR, ACCEPTOR) for k in range(20)]
    few = [_gene(g, rng, 450_000 + 4000 * k, 2, DONOR, ACCEPTOR) for k in range(40)]
    reads = [r for n, genes in ((80, some), (200, long_), (2, few)) for x in genes for r in _whole(rng, x, n)]
    dna = [(at, [2000], "+") for at in range(700_000, 16_700_000, 2000)]
    with tempfile.TemporaryDirectory() as td:
        for more in ([], dna):
            for guide in (None, _guide(td, [(x, "+") for x in some])):
                p = _found(_run(td, g, reads + more, guide=guide))
                n = sum(_chain(x) in p for x in some + long_)
                assert n == 40, f"{n} of 40 genes with {len(more)} molecules of the genome beside them"
                weak = [p[_chain(x)] for x in few if _chain(x) in p]
                assert min(p[_chain(x)] for x in long_) > max(weak, default=0), "two molecules count for more than 200"


def test_genes_that_are_spliced_beside_genes_that_are_not_yet():
    """In 60 genes every second molecule keeps an intron, in no order. In 30 others half of the molecules keep the same one,
    begin within it or end within it, and none keeps another one: these are transcripts of their own."""
    rng = np.random.default_rng(1620)
    g = _genome(92 * 6000, 1620)
    own, reads = [], []
    for k in range(90):
        exon = _gene(g, rng, 6000 * (k + 1), 6, DONOR, ACCEPTOR)
        reads += _whole(rng, exon, 100 if k < 60 else 300)
        if k < 60:
            for _ in range(25):
                reads.append((exon[0][0], [exon[-1][1] - exon[0][0]], "+"))
            for i in range(40):
                q = i % 5
                reads += _whole(rng, exon[:q] + [(exon[q][0], exon[q + 1][1])] + exon[q + 2:], 1)
            continue
        a, b = exon[2][1], exon[3][0]
        form = [exon[:2] + [(exon[2][0], exon[3][1])] + exon[4:], [((a + b) // 2, exon[3][1])] + exon[4:],
                exon[:2] + [(exon[2][0], (a + b) // 2)]][k % 3]
        own.append(form)
        reads += _whole(rng, form, 40)
    with tempfile.TemporaryDirectory() as td:
        got = _chains(_run(td, g, reads))
    missed = [k for k, x in enumerate(own) if _chain(x) not in got]
    assert not missed, f"{len(missed)} of 30 missed: {missed}"


def test_a_long_transcript_beside_many_molecules_of_a_short_one():
    """Molecules break every 1,500 bases or so, and none of 340 of a transcript of 3,600 bases is whole. The gene has a short
    one, too, that skips the long exon, and most of its molecules are whole. That says nothing about the long one."""
    rng = np.random.default_rng(1630)
    g = _genome(30 * 9000 + 20_000, 1630)
    both, reads = [], []
    for k in range(30):
        exon = _gene(g, rng, 9000 * (k + 1), 5, DONOR, ACCEPTOR)
        a, b = exon[2]
        more = 3000  # bases by which the third exon is longer
        exon = exon[:2] + [(a, b + more)] + [(c + more, d + more) for c, d in exon[3:]]
        for (_, x), (y, _) in list(zip(exon, exon[1:]))[2:]:
            g[x - 3:x + 6], g[y - 20:y + 1] = list(DONOR), list(ACCEPTOR)
        short = exon[:2] + exon[3:]
        both.append((exon, short))
        for form, n in ((exon, 340), (short, 400)):
            size = _size(form)
            for _ in range(n):
                last = size
                first = max(0, size - 100 - int(rng.exponential(1500))) if form is exon else int(rng.integers(0, 6))
                if form is exon and first < 400:
                    first = int(rng.integers(400, 1500))
                reads.append((*_read(form, first, last - int(rng.integers(0, 6))), "+"))
            if form is exon:  # and as many that hold its beginning
                for _ in range(n):
                    reads.append((*_read(form, int(rng.integers(0, 6)), int(rng.integers(size // 2, size - 400))), "+"))
    with tempfile.TemporaryDirectory() as td:
        for guide in (None, _guide(td, [(s, "+") for _, s in both])):
            got = _chains(_run(td, g, reads, guide=guide))
            n = [sum(_chain(x[i]) in got for x in both) for i in (0, 1)]
            assert n[0] >= 28 and n[1] == 30, f"{n[0]} long and {n[1]} short ones of 30"


@pytest.mark.parametrize("case", ["two introns", "one intron", "few molecules"])
def test_genes_that_the_annotation_lacks(case):
    """It holds 180 6-exon coding genes. 20 others have fewer exons (noncoding or 2-exon coding) or lower expression."""
    rng = np.random.default_rng(1640)
    g = _genome(205 * 10_000, 1640)
    known, new, reads = [], [], []
    for k in range(200):
        start = 10_000 * (k + 1)
        if k < 180 or case == "few molecules":
            lens = [210, 181, 182, 180, 180, 210]
        elif case == "two introns":
            lens = [300, 300, 400]
        else:
            lens = [450, 450]
        exon, pos = [], start
        for el in lens:
            exon.append((pos, pos + el))
            pos += el + 450
        if k < 180 or case != "two introns":
            _coding(g, rng, exon)
        else:
            for a, b in exon:
                for off in range(a + 15, b - 20, 25):
                    g[off:off + 3] = list("TAA")
                    if off + 7 < b - 10:
                        g[off + 4:off + 7] = list("TAG")
                    if off + 11 < b - 10:
                        g[off + 8:off + 11] = list("TGA")
        for (_, x), (y, _) in zip(exon, exon[1:]):
            g[x - 3:x - 3 + len(DONOR)] = list(DONOR)
            g[y - len(ACCEPTOR) + 1:y + 1] = list(ACCEPTOR)
        (known if k < 180 else new).append(exon)
        depth = int(np.clip(rng.lognormal(np.log(35), 0.65), 10, 150)) if k < 180 else (
            5 + (k % 3) * 3 if case == "few molecules" else 10 + (k % 4) * 10
        )
        reads += _whole(rng, exon, depth)
        if k < 180:
            for i in (1, 2):  # and one molecule each of two frameshifting mistakes
                reads += _whole(rng, exon[:i] + exon[i + 1:], 1)
    with tempfile.TemporaryDirectory() as td:
        got = _chains(_run(td, g, reads, guide=_guide(td, [(x, "+") for x in known])))
    n = sum(_chain(x) in got for x in new)
    assert n == 20, f"{n} of 20 genes that the annotation lacks"
    assert len(got - {_chain(x) for x in known + new}) == 0


@pytest.mark.parametrize("share", [0.03, 0.3])
def test_shifted_splice_sites_that_the_annotation_lacks(share):
    """Of 700 genes some have a second transcript with a splice site 12 to 40 bases before the usual one, with 5, 20 or 60
    molecules. The annotation lacks all of these. It holds others that skip an exon, half of which are there."""
    rng = np.random.default_rng(1650)
    g = _genome(702 * 7000, 1650)
    known, new, reads = [], {5: [], 20: [], 60: []}, []
    for k in range(700):
        exon = _gene(g, rng, 7000 * (k + 1), 7, DONOR, ACCEPTOR)
        i, j = sorted(rng.choice(np.arange(1, 6), 2, replace=False))
        n = [5, 20, 60][k % 3]
        known.append((exon, "+"))
        reads += _whole(rng, exon, [2, 5, 10, 20, 40][k // 3 % 5])
        if rng.random() < share:
            a, b = exon[j]
            form = exon[:j] + [(a, b - int(rng.integers(12, 40)))] + exon[j + 1:]
            g[form[j][1] - 3:form[j][1] + 6] = list(DONOR)
            new[n].append(form)
            reads += _whole(rng, form, n)
        else:
            form = exon[:i] + exon[i + 1:]
            known.append((form, "+"))
            if rng.random() < 0.5:
                reads += _whole(rng, form, n)
    with tempfile.TemporaryDirectory() as td:
        got = _chains(_run(td, g, reads, guide=_guide(td, known)))
    found = {n: (sum(_chain(x) in got for x in v), len(v)) for n, v in new.items()}
    assert all(a >= 0.95 * b for a, b in found.values()), f"found, and all, by their molecules: {found}"


def test_genes_without_introns_among_long_reads():
    """25 genes of 900 bases without introns beside 25 of 2,400 bases with some, by 30 whole molecules each; and the same with
    one short read elsewhere."""
    rng = np.random.default_rng(1660)
    g = _genome(2_000_000, 1660)
    reads, single = [], []
    for k in range(25):
        reads += _whole(rng, _gene(g, rng, 2000 + 12000 * k, 11, DONOR, ACCEPTOR), 30)
        exon = [(400_000 + 10000 * k, 400_900 + 10000 * k)]
        _coding(g, rng, exon)
        single.append(exon[0])
        reads += [(at, blocks, None) for at, blocks, _ in _whole(rng, exon, 30)]
    for more in ([], [(1_900_000, [250], None)]):
        with tempfile.TemporaryDirectory() as td:
            got = [(t.exons[0][0] - 1, t.exons[0][1]) for t in _run(td, g, reads + more) if len(t.exons) == 1]
        n = sum(any(min(b, d) - max(a, c) > 600 for c, d in got) for a, b in single)
        assert n == 25, f"{n} of 25 with {len(more)} short reads"


def test_a_species_whose_introns_begin_with_ga_as_well():
    """Every seventh intron of 500 genes begins with GA; all else around these is as usual."""
    rng = np.random.default_rng(1670)
    g = _genome(502 * 4500, 1670)
    odd, plain, reads = [], [], []
    for k in range(500):
        exon = _gene(g, rng, 4500 * (k + 1), 6, DONOR, ACCEPTOR)
        some = rng.random(5) < 1 / 7
        for (_, a), x in zip(exon, some):
            if x:
                g[a + 1] = "A"
        (odd if some.any() else plain).append(exon)
        reads += _whole(rng, exon, int(rng.integers(6, 40)))
        reads.append((exon[0][0], [exon[-1][1] - exon[0][0]], "+"))
    with tempfile.TemporaryDirectory() as td:
        p = _found(_run(td, g, reads))
    n = [sum(_chain(x) in p for x in v) for v in (odd, plain)]
    assert n[0] >= 0.97 * len(odd) and n[1] >= 0.97 * len(plain), f"{n} of {len(odd)} with such an intron and {len(plain)} others"


def test_a_gap_of_a_few_bases_is_a_deletion():
    """Annotations leave out one to three bases where the genome breaks a reading frame, as if there were an intron. Reads of
    genomic DNA that lacks these bases show them as one, too."""
    rng = np.random.default_rng(1690)
    g = _genome(400_000, 1690)
    known, reads = [], []
    for k in range(60):
        at, size = 3000 + 6000 * k, 1 + k % 3
        known.append(([(at, at + 600), (at + 600 + size, at + 1300)], "+"))
        for _ in range(400):
            a = at - 500 + int(rng.integers(0, 2200))
            across = a + 5 <= at + 600 <= a + 95
            reads.append((a, [at + 600 - a, size, 100 - (at + 600 - a)], "+") if across else (a, [100], None))
    with tempfile.TemporaryDirectory() as td:
        for guide in (None, _guide(td, known)):
            got = [t.exons for t in _run(td, g, reads, guide=guide) if len(t.exons) > 1]
            assert not got, f"{len(got)} transcripts with such an intron: {got[:3]}"


def test_reads_that_fit_as_well_without_an_intron():
    """The annotation holds 100 genes that are there and 600 that are not, but genomic DNA covers them 30-fold. Where a read of it
    ends up to three bases past a splice site and these are the same in the next exon, the aligner puts them there."""
    rng = np.random.default_rng(1700)
    g = _genome(100 * 6000 + 602 * 1800, 1700)
    there = [_gene(g, rng, 6000 * k + 1000, 6, DONOR, ACCEPTOR) for k in range(100)]
    absent = [_gene(g, rng, 600_000 + 1800 * k, 2, DONOR, ACCEPTOR) for k in range(600)]
    reads = [r for x in there for r in _whole(rng, x, int(rng.integers(5, 60)))]
    first, last = {}, {}  # introns by the places of their first and last bases
    for (_, a), (b, _) in absent:
        for n in range(1, 4):
            if list(g[a:a + n]) == list(g[b:b + n]):
                first[a + n] = (n, b - a)
            if list(g[b - n:b]) == list(g[a - n:a]):
                last[b - n] = (n, b - a)
    moved = 0
    for at in np.sort(rng.integers(600_000, len(g) - 200, size=(len(g) - 600_000) * 30 // 100)):
        at = int(at)
        if at + 100 in first:
            n, size = first[at + 100]
            reads.append((at, [100 - n, size, n], "+"))
        elif at in last:
            n, size = last[at]
            reads.append((at - size, [n, size, 100 - n], "+"))
        else:
            reads.append((at, [100], None))
        moved += len(reads[-1][1]) > 1
    assert moved > 150
    with tempfile.TemporaryDirectory() as td:
        for guide in (None, _guide(td, [(x, "+") for x in there + absent])):
            got = _chains(_run(td, g, reads, guide=guide))
            n = sum(_chain(x) in got for x in there)
            assert n == 100 and len(got - {_chain(x) for x in there} - {()}) == 0, f"{n} of 100 and {len(got) - n} others"


@pytest.mark.parametrize("many", [30, 100])
def test_an_annotation_of_a_few_genes(many):
    """800 genes, of which an annotation holds so many: the best known ones, with more molecules than most and one transcript each.
    The others have a second one, by a few molecules, and there are some mistakes. What the annotation lacks is found as well as
    without it."""
    rng = np.random.default_rng(1710)
    g = _genome(802 * 7000, 1710)
    known, true, reads = [], set(), []
    for k in range(800):
        exon = _gene(g, rng, 7000 * (k + 1), 8, DONOR, ACCEPTOR)
        i, j = sorted(rng.choice(np.arange(1, 7), 2, replace=False))
        true.add(_chain(exon))
        if k % (800 // many) == 0:
            known.append((exon, "+"))
            reads += _whole(rng, exon, int(rng.integers(60, 300)))
            continue
        n = int(np.clip(rng.lognormal(np.log(8), 1), 1, 100))
        less = exon[:i] + exon[i + 1:]
        true.add(_chain(less))
        reads += _whole(rng, exon, n) + _whole(rng, less, max(1, n // 5))
        for _ in range(int(rng.integers(0, 3))):
            a, b = sorted(rng.choice(np.arange(1, 8), 2, replace=False))
            reads += _whole(rng, exon[:a] + exon[b:], 1)
    with tempfile.TemporaryDirectory() as td:
        f = []
        for guide in (None, _guide(td, known)):
            got = _chains(_run(td, g, reads, guide=guide))
            f.append(200 * len(got & true) / (len(got) + len(true)))
    print("FEW", many, [round(x, 1) for x in f])
    assert f[1] > f[0] - 1, f"F1 {f[1]:.1f} with an annotation of {many} genes, and {f[0]:.1f} without one"


def test_the_order_of_alignments_at_one_place():
    """40 genes with three transcripts, which differ in the ends of two introns. A pair of reads that spans both could be of each
    of them, and has three alignments that begin at the same places. Those can come in any order."""
    rng = np.random.default_rng(1720)
    g = _genome(42 * 5000, 1720)
    lines = []  # (start, name, mate, number of the alignment, blocks, start of the mate)
    for k in range(40):
        exon = _gene(g, rng, 5000 * (k + 1), 5, DONOR, ACCEPTOR)
        for q in (1, 3):
            for more in (30, 60):
                g[exon[q][0] + more - 20:exon[q][0] + more + 1] = list(ACCEPTOR)
        for i in range(90):
            a, b = int(rng.integers(20, 80)), int(rng.integers(20, 80))
            at = [exon[0][1] - a, exon[2][1] - b]
            for j in range(3):  # the first one is the main one
                more = 30 * ((i + j) % 3)
                blocks = [[a, exon[1][0] + more - exon[0][1], 100 - a], [b, exon[3][0] + more - exon[2][1], 100 - b]]
                lines += [(at[mate], f"p{k}_{i}", mate, j, blocks[mate], at[1 - mate]) for mate in (0, 1)]
    out = []
    with tempfile.TemporaryDirectory() as td:
        fa, _ = _write(td, g, [])
        seq = "".join(g)
        for turn in range(3):
            order = rng.permutation(len(lines)) if turn else np.arange(len(lines))
            bam = os.path.join(td, f"o{turn}.bam")
            with pysam.AlignmentFile(bam, "wb", header={"HD": {"VN": "1.6", "SO": "coordinate"},
                                                        "SQ": [{"SN": "chr1", "LN": len(seq)}]}) as f:
                for at, name, mate, j, blocks, other in sorted((lines[i] for i in order), key=lambda x: x[0]):
                    a = pysam.AlignedSegment()
                    a.query_name, a.reference_id, a.reference_start, a.mapping_quality = name, 0, at, 60
                    a.flag = 1 | 2 | (0x80 | 0x10 if mate else 0x40 | 0x20) | (0x100 if j else 0)
                    a.cigar = [(3 if q % 2 else 0, n) for q, n in enumerate(blocks)]
                    x, bases = at, []
                    for q, n in enumerate(blocks):
                        bases.append("" if q % 2 else seq[x:x + n])
                        x += n
                    a.query_sequence = "".join(bases)
                    a.next_reference_id, a.next_reference_start = 0, other
                    a.set_tags([("NM", 0), ("NH", 3), ("XS", "+")])
                    f.write(a)
            gtf = os.path.join(td, f"o{turn}.gtf")
            weft.assemble_reference(bam, gtf, ref_fasta=fa, threads=2)
            with open(gtf) as f:
                out.append([x for x in f if x[0] != "#"])
    assert len(out[0]) > 40 and out[1] == out[0] and out[2] == out[0], "another order gives another result"


def test_short_unstranded_multiblock_in_dual_strand_locus_no_nan_ub():
    """Unstranded multi-block molecules whose blocks are all shorter than off=min(D, span/2) must not divide INF/INF in Sides::count."""
    rng = np.random.default_rng(1691)
    g = _genome(30_000, 1691)
    plus = _gene(g, rng, 2000, 4, DONOR, ACCEPTOR)
    minus = [(2100, 2360), (2750, 3010), (3400, 3660), (4050, 4310)]
    rc_d = {"A": "T", "T": "A", "C": "G", "G": "C"}
    rc_donor = [rc_d[c] for c in reversed(DONOR)]
    rc_acc = [rc_d[c] for c in reversed(ACCEPTOR)]
    for (_, x), (y, _) in zip(minus, minus[1:]):
        g[x - 1:x - 1 + len(rc_acc)] = rc_acc
        g[y - len(rc_donor) + 3:y + 3] = rc_donor
    reads = _whole(rng, plus, 25) + [(at, bl, "-") for at, bl, _ in _whole(rng, minus, 25)]
    for _ in range(8):
        reads.append((2150, [6, 194, 6], None))
    with tempfile.TemporaryDirectory() as td:
        got = _chains(_run(td, g, reads))
    assert _chain(plus) in got and _chain(minus) in got


def test_stranded_forward_unspliced_reads_keep_exact_strand_counts():
    """Forward-stranded BAM with repeated unspliced reads must assemble cleanly without antisense strand leakage."""
    rng = np.random.default_rng(1692)
    g = _genome(40_000, 1692)
    plus = _gene(g, rng, 2000, 4, DONOR, ACCEPTOR)
    seq = "".join(g)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "ref.fa")
        bam = os.path.join(td, "in.bam")
        gtf = os.path.join(td, "out.gtf")
        with open(fa, "w") as f:
            f.write(f">chr1\n{seq}\n")
        pysam.faidx(fa)
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        recs = []
        for at, blocks, _ in _whole(rng, plus, 30):
            recs.append((at, blocks, 0))
        for _ in range(20):
            recs.append((plus[0][0], [plus[0][1] - plus[0][0]], 0))
        recs.sort(key=lambda r: r[0])
        with pysam.AlignmentFile(bam, "wb", header=hdr) as f:
            for idx, (at, blocks, flag) in enumerate(recs):
                a = pysam.AlignedSegment()
                a.query_name, a.flag, a.reference_id, a.reference_start, a.mapping_quality = f"r{idx}", flag, 0, at, 60
                a.cigar = [(3 if k % 2 else 0, n) for k, n in enumerate(blocks)]
                x, parts = at, []
                for k, n in enumerate(blocks):
                    if k % 2 == 0:
                        parts.append(seq[x:x + n])
                    x += n
                a.query_sequence = "".join(parts)
                a.query_qualities = pysam.qualitystring_to_array("I" * len(a.query_sequence))
                a.set_tag("NM", 0)
                f.write(a)
        txs = weft.assemble_reference(bam, gtf, ref_fasta=fa, stranded="forward", threads=2)
    assert any(t.strand == "+" and _chain([(a - 1, b) for a, b in t.exons]) == _chain(plus) for t in txs)
    assert all(t.strand == "+" for t in txs), f"Antisense leakage in forward-stranded BAM: {[t.strand for t in txs]}"
