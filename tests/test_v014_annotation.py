"""An annotation, if one is given: it tells which transcripts there may be, and the molecules tell which of them there are."""
from __future__ import annotations

import os
import random
import tempfile

import numpy as np
import pysam
import weft
from test_v013_introns_and_starts import _chain, _chains, _gene, _genome, _read, _run, _write

DONOR, ACCEPTOR = "CAGGTAAGT", "TTTTTCTTTTCCTTTTGCAGG"


def _guide(td, transcripts, name="guide", shuffle=None):
    """Transcripts, as (exons, strand), in a GTF file."""
    rows = []
    for i, (exon, strand) in enumerate(transcripts):
        for a, b in exon:
            rows.append(f'chr1\tx\texon\t{a + 1}\t{b}\t.\t{strand}\t.\tgene_id "g{i}"; transcript_id "t{i}";\n')
    if shuffle is not None:
        random.Random(shuffle).shuffle(rows)
    path = os.path.join(td, name + ".gtf")
    with open(path, "w") as f:
        f.writelines(rows)
    return path


def _whole(rng, exon, n, loose=6):
    """n reads of a whole transcript."""
    size = sum(b - a for a, b in exon)
    return [(*_read(exon, int(rng.integers(0, loose)), size - int(rng.integers(0, loose))), "+") for _ in range(n)]


def _aligned(td, g, reads, name, strand="+", turned=2):
    """Reads with bases of their own, as (start, CIGAR, bases), in a BAM file; and the genome. strand: of all, of every
    second one, as "+x", or of none. turned: every second read, from this one on, was read from the other end"""
    fa, bam = _write(td, g, [], name)
    seq = "".join(g)
    with pysam.AlignmentFile(bam, "wb", header={"HD": {"VN": "1.6", "SO": "coordinate"},
                                                "SQ": [{"SN": "chr1", "LN": len(seq)}]}) as out:
        for i, (at, cigar, bases) in sorted(enumerate(reads), key=lambda r: r[1][0]):
            a = pysam.AlignedSegment()
            a.query_name, a.flag, a.reference_id, a.reference_start, a.mapping_quality = f"r{i}", 16 * (i % 2 == turned), 0, at, 60
            a.cigar, a.query_sequence = cigar, bases
            a.query_qualities = pysam.qualitystring_to_array("I" * len(bases))
            x, q, wrong = at, 0, 0
            for op, n in cigar:
                if op == 0:
                    wrong += sum(seq[x + k] != bases[q + k] for k in range(n))
                wrong += n * (op in (1, 2))
                x += n * (op in (0, 2, 3))
                q += n * (op in (0, 1, 4))
            a.set_tag("NM", wrong)
            if strand and (strand == "+" or i % 2):
                a.set_tag("XS", strand[0])
            out.write(a)
    return fa, bam


def test_the_annotation_says_which_distant_exons_go_together():
    """Two exons far apart are skipped or not in each of 60 genes. No read shows both, and two of the four forms exist."""
    rng = np.random.default_rng(1401)
    size = 7000
    g = _genome(62 * size, 1401)
    known, reads = [], []
    for k in range(60):
        exon = _gene(g, rng, size * (k + 1), 9, DONOR, ACCEPTOR)
        forms = [exon, [e for i, e in enumerate(exon) if i not in (2, 6)]]
        if k % 2:
            forms = [[e for i, e in enumerate(exon) if i != 2], [e for i, e in enumerate(exon) if i != 6]]
        known += forms
        for t in forms:
            length = sum(b - a for a, b in t)
            for at in np.sort(rng.integers(-150, length - 150, size=90)):
                first, last = max(0, int(at)), min(length, int(at) + 450)
                reads.append((*_read(t, first, last), "+"))
    with tempfile.TemporaryDirectory() as td:
        got = _chains(_run(td, g, reads, guide=_guide(td, [(t, "+") for t in known])))
    true = {_chain(t) for t in known}
    assert len(true & got) >= 0.95 * len(true), f"{len(true & got)} of {len(true)} found"
    assert len(got - true) <= 0.05 * len(true), f"{len(got - true)} others"


def test_annotated_transcripts_that_are_not_there_are_not_reported():
    """Every gene has three annotated transcripts, and molecules, a few of them broken, of one."""
    rng = np.random.default_rng(1402)
    size = 6500
    g = _genome(82 * size, 1402)
    there, absent, reads = [], [], []
    for k in range(80):
        exon = _gene(g, rng, size * (k + 1), 8, DONOR, ACCEPTOR)
        there.append(exon)
        absent += [exon[:3] + exon[4:], [(exon[3][0] + 40, exon[3][1])] + exon[4:]]
        length = sum(b - a for a, b in exon)
        for _ in range(int(rng.integers(5, 60))):
            first = int(rng.integers(0, 6)) if rng.random() > 0.2 else int(rng.integers(0, length - 200))
            reads.append((*_read(exon, first, length - int(rng.integers(0, 6))), "+"))
    with tempfile.TemporaryDirectory() as td:
        got = _chains(_run(td, g, reads, guide=_guide(td, [(t, "+") for t in there + absent])))
    true, false = {_chain(t) for t in there}, {_chain(t) for t in absent}
    assert true <= got, f"{len(true - got)} of {len(true)} missed"
    assert len(got & false) <= 2 and len(got - true) <= 2, f"{len(got & false)} absent ones reported, {len(got - true)} in all"


def test_transcripts_that_the_annotation_lacks_are_reported_beside_it():
    """The annotation holds one of two transcripts of every second gene, and nothing of the others."""
    rng = np.random.default_rng(1403)
    size = 6000
    g = _genome(82 * size, 1403)
    known, new, reads = [], [], []
    for k in range(80):
        exon = _gene(g, rng, size * (k + 1), 7, DONOR, ACCEPTOR)
        other = exon[:4] + exon[5:]
        (new if k % 2 else known).append(exon)
        new.append(other)
        reads += _whole(rng, exon, 25) + _whole(rng, other, 12)
    with tempfile.TemporaryDirectory() as td:
        got = _chains(_run(td, g, reads, guide=_guide(td, [(t, "+") for t in known])))
    true = {_chain(t) for t in known + new}
    assert len(got & true) >= 0.97 * len(true) and len(got - true) <= 2, f"{len(got & true)} of {len(true)}, {len(got - true)} others"


def test_a_sort_of_isoform_that_the_annotation_lacks_altogether():
    """Every gene has an annotated transcript, with 0 to 40 molecules. In some genes there is another one, too, which skips an
    exon or keeps an intron, and is not annotated. The other genes have one that skips an exon in the annotation, but no
    molecule of it. So the annotation holds none of the others that are there. Many molecules show them: that must count."""
    size, missed = 3800, []
    for sort, seed in (("skips", 1500), ("skips", 1505), ("keeps", 1501)):
        rng = np.random.default_rng(seed)
        g = _genome(1002 * size, seed)
        known, new, reads = [], [], []
        for k in range(1000):
            exon = _gene(g, rng, size * (k + 1), 7, DONOR, ACCEPTOR)
            i, j = (int(x) for x in rng.choice(range(1, 6), 2, replace=False))
            known.append(exon)
            there = [(exon, (0, 1, 2, 3, 5, 10, 20, 40)[k % 8])]
            if rng.random() < 0.15:
                new.append(exon[:j] + ([(exon[j][0], exon[j + 1][1])] + exon[j + 2:] if sort == "keeps" else exon[j + 1:]))
                there.append((new[-1], (5, 20, 60)[k % 3]))
            else:
                known.append(exon[:i] + exon[i + 1:])
            for t, n in there:
                length = sum(b - a for a, b in t)
                for _ in range(n):
                    first = int(rng.integers(0, 6)) if rng.random() > 0.35 else int(rng.integers(0, length - 150))
                    reads.append((*_read(t, first, length - int(rng.integers(0, 6))), "+"))
        with tempfile.TemporaryDirectory() as td:
            got = _chains(_run(td, g, reads, guide=_guide(td, [(t, "+") for t in known])))
        missed.append((sum(_chain(t) not in got for t in new), len(new)))
    assert all(m <= 0.05 * n for m, n in missed), f"missed, and all: {missed}"


def test_introns_that_every_alignment_puts_beside_their_place():
    """In every second gene the fourth intron lies 3 to 8 bases beside its place in all alignments, where the bases differ."""
    rng = np.random.default_rng(1404)
    size = 5000
    g = _genome(62 * size, 1404)
    genes, reads, moved = [], [], []
    for k in range(60):
        exon = _gene(g, rng, size * (k + 1), 6, DONOR, ACCEPTOR)
        genes.append(exon)
        seen = list(exon)
        if k % 2:
            by = int(rng.integers(3, 9)) * int(rng.choice((-1, 1)))
            seen[3], seen[4] = (exon[3][0], exon[3][1] + by), (exon[4][0] + by, exon[4][1])
            moved.append(k)
        bases = "".join("".join(g[a:b]) for a, b in exon)
        cigar = []
        for (a, b), after in zip(seen, seen[1:] + [None]):
            cigar.append((0, b - a))
            if after:
                cigar.append((3, after[0] - b))
        reads += [(exon[0][0], cigar, bases)] * 12
    with tempfile.TemporaryDirectory() as td:
        fa, bam = _aligned(td, g, reads, "x")
        got = _chains(weft.assemble_reference(bam, os.path.join(td, "x.gtf"), ref_fasta=fa,
                                              guide_gtf=_guide(td, [(t, "+") for t in genes]), threads=2))
    missed = [k for k, t in enumerate(genes) if _chain(t) not in got]
    assert not missed, f"genes missed: {missed}; moved are {moved}"
    assert len(got) == len(genes)


def test_tiny_exons_that_every_alignment_leaves_out():
    """In every second gene an exon of 8 to 14 bases is annotated; the alignments have one intron there and too many bases."""
    rng = np.random.default_rng(1405)
    size = 5000
    g = _genome(62 * size, 1405)
    genes, reads, tiny = [], [], []
    for k in range(60):
        exon = _gene(g, rng, size * (k + 1), 6, DONOR, ACCEPTOR)
        seen, more = list(exon), 0
        if k % 2:
            more = int(rng.integers(8, 15))
            at = (exon[2][1] + exon[3][0]) // 2
            g[at - 20:at + 1], g[at + more - 3:at + more + 6] = list(ACCEPTOR), list(DONOR)
            exon = exon[:3] + [(at, at + more)] + exon[3:]
            tiny.append(k)
        genes.append(exon)
        bases = "".join("".join(g[a:b]) for a, b in exon)
        cigar = []
        for i, (a, b) in enumerate(seen):
            cigar.append((0, b - a))
            if i == 2 and more:
                cigar.append((1, more))
            if i + 1 < len(seen):
                cigar.append((3, seen[i + 1][0] - b))
        reads += [(exon[0][0], cigar, bases)] * 12
    with tempfile.TemporaryDirectory() as td:
        fa, bam = _aligned(td, g, reads, "x")
        got = _chains(weft.assemble_reference(bam, os.path.join(td, "x.gtf"), ref_fasta=fa,
                                              guide_gtf=_guide(td, [(t, "+") for t in genes]), threads=2))
    missed = [k for k, t in enumerate(genes) if _chain(t) not in got]
    assert not missed, f"genes missed: {missed}; with a tiny exon are {tiny}"
    assert len(got) == len(genes)


def test_an_annotation_made_of_the_mistakes_of_the_same_reads():
    """Genomic DNA whose alignments have gaps, from GT to AG or anywhere, and an annotation that holds every one of them."""
    for seed in (1406, 1407):
        rng = np.random.default_rng(seed)
        n = 1_500_000
        g = _genome(n, seed)
        reads, gaps = [], []
        for i in range(300):
            left = 3000 + 4900 * i + int(rng.integers(0, 500))
            right = left + int(rng.integers(100, 3500))
            if i % 3:
                while "".join(g[left:left + 2]) != "GT":
                    left += 1
                while "".join(g[right - 2:right]) != "AG":
                    right += 1
            gaps.append([(left - 100, left), (right, right + 100)])
            for _ in range(int(rng.integers(1, 7))):
                a = int(rng.integers(20, 80))
                reads.append((left - a, [a, right - left, 100 - a], "+"))
        reads += [(int(at), [100], None) for at in rng.integers(0, n - 100, size=30_000)]
        with tempfile.TemporaryDirectory() as td:
            txs = _run(td, g, reads, guide=_guide(td, [(t, "+") for t in gaps]))
        assert not [t for t in txs if len(t.exons) > 1], f"{len(txs)} transcripts from an annotation of mistakes"


def test_the_order_of_the_rows_and_the_number_of_threads_change_nothing():
    rng = np.random.default_rng(1408)
    size = 6000
    g = _genome(42 * size, 1408)
    known, reads = [], []
    for k in range(40):
        exon = _gene(g, rng, size * (k + 1), 7, DONOR, ACCEPTOR)
        known += [exon, exon[:3] + exon[4:], exon[2:]]
        reads += _whole(rng, exon, 15) + (_whole(rng, exon[:3] + exon[4:], 3) if k % 2 else []) + _whole(rng, exon[3:], 4)
    out = []
    with tempfile.TemporaryDirectory() as td:
        for i, (threads, seed) in enumerate(((1, None), (4, 1), (3, 2))):
            some = list(reads)
            if seed is not None:
                random.Random(seed).shuffle(some)
            fa, bam = _write(td, g, some, f"x{i}")
            path = os.path.join(td, f"x{i}.out.gtf")
            weft.assemble_reference(bam, path, ref_fasta=fa, guide_gtf=_guide(td, [(t, "+") for t in known], f"g{i}", seed),
                                    threads=threads)
            out.append(open(path).read())
    assert out[0] == out[1] == out[2] and out[0].count("\ttranscript\t") >= 40


def test_annotated_transcripts_with_one_exon():
    """A hundred of them, molecules of sixty, and genomic DNA everywhere; beside ordinary genes. And without these: nothing."""
    rng = np.random.default_rng(1409)
    n = 1_200_000
    g = _genome(n, 1409)
    single, genes, reads = [], [], []
    for k in range(100):
        at = 2000 + 4000 * k + int(rng.integers(0, 900))
        single.append([(at, at + int(rng.integers(500, 2000)))])
        if k < 60:
            for _ in range(int(rng.integers(4, 40))):
                a, b = single[-1][0]
                reads.append((a + int(rng.integers(0, 20)), [b - a - int(rng.integers(20, 60))], None))
    dna = [(int(at), [int(rng.integers(300, 3000))], None) for at in rng.integers(0, n - 3000, size=800)]
    for k in range(120):
        exon = _gene(g, rng, 420_000 + 6000 * k, 6, DONOR, ACCEPTOR)
        genes.append(exon)
        reads += _whole(rng, exon, int(rng.integers(4, 30)))
    with tempfile.TemporaryDirectory() as td:
        guide = _guide(td, [(t, "+") for t in single + genes])
        got = {t.exons[0] for t in _run(td, g, reads + dna, guide=guide) if len(t.exons) == 1}
        none = [t for t in _run(td, g, dna, "dna", guide=guide)]
    there = {(a + 1, b) for (a, b), in single[:60]}
    assert len(got & there) >= 55 and len(got - there) <= 3, f"{len(got & there)} of 60 found, and {len(got - there)} others"
    assert not none, f"{len(none)} transcripts from genomic DNA"


def test_annotated_transcripts_carry_the_names_of_the_annotation():
    """Two annotated transcripts have the same introns: the one whose ends lie nearest gives its name. On both strands."""
    rng = np.random.default_rng(1409)
    size, genes = 6000, 24
    g = _genome((genes + 2) * size, 1409)
    long_, other, reads = [], [], []
    for k in range(genes):
        exon = _gene(g, rng, size * (k + 1), 7, DONOR, ACCEPTOR)
        there = [(exon[0][0] + 80 * (k % 2), exon[0][1])] + exon[1:]
        long_.append(exon), other.append(there[:3] + there[4:])
        reads += _whole(rng, there, 30) + _whole(rng, other[-1], 30)
    rows = []
    for k, exon in enumerate(long_):
        for name, first in (("far", exon[0][0]), ("near", exon[0][0] + 80)):
            for a, b in [(first, exon[0][1])] + exon[1:]:
                rows.append((a, b, "+", f'gene_id "g{k}"; transcript_id "{name}{k}"; gene_name "Gene{k}";'))
    one = (size // 2, size // 2 + 900)  # and one with a single exon
    rows.append((*one, "+", 'gene_id "single"; transcript_id "one";'))
    reads += [(*_read([one], int(rng.integers(0, 6)), 900 - int(rng.integers(0, 6))), "+") for _ in range(40)]
    length, pair = len(g), {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}
    turned = [pair[x] for x in reversed(g)]
    for back in (False, True):
        with tempfile.TemporaryDirectory() as td:
            guide = os.path.join(td, "guide.gtf")
            with open(guide, "w") as f:
                for a, b, s, names in rows:
                    a, b, s = (length - b, length - a, "-") if back else (a, b, s)
                    f.write(f"chr1\tx\texon\t{a + 1}\t{b}\t.\t{s}\t.\t{names}\n")
            use = [(length - at - sum(blocks), blocks[::-1], "-") for at, blocks, _ in reads] if back else reads
            got = _run(td, turned if back else g, use, guide=guide)
        turn = (lambda exon: [(length - b, length - a) for a, b in reversed(exon)]) if back else (lambda exon: exon)
        name = {_chain(turn(exon)): ("near" if k % 2 else "far", k) for k, exon in enumerate(long_)}
        new = {_chain(turn(exon)) for exon in other}
        named = 0
        for t in got:
            c = _chain([(a - 1, b) for a, b in t.exons])
            if len(t.exons) == 1:
                assert (t.reference_id, t.ref_gene_id) == ("one", "single")
            elif c in name:
                assert (t.reference_id, t.ref_gene_id) == (f"{name[c][0]}{name[c][1]}", f"g{name[c][1]}")
                named += 1
            else:
                assert c in new and not t.reference_id and not t.ref_gene_id
        assert named == genes and len(got) == 2 * genes + 1


def test_an_annotation_of_other_chromosomes_changes_nothing():
    """Whatever its transcripts are, the output is the same, byte for byte, as without any annotation."""
    rng = np.random.default_rng(1410)
    g = _genome(120_000, 1410)
    genes = [_gene(g, rng, 6000 * (k + 1), 6, DONOR, ACCEPTOR) for k in range(18)]
    reads = [r for exon in genes for r in _whole(rng, exon, int(rng.integers(2, 20)))]
    with tempfile.TemporaryDirectory() as td:
        fa, bam = _write(td, g, reads)
        guide = _guide(td, [(exon, "+") for exon in genes])
        with open(guide) as f:
            rows = f.read().replace("chr1\t", "1\t")
        with open(guide, "w") as f:
            f.write(rows)
        out = []
        for name, use in (("without", None), ("other", guide)):
            path = os.path.join(td, name + ".gtf")
            weft.assemble_reference(bam, path, ref_fasta=fa, guide_gtf=use, threads=2)
            with open(path) as f:
                out.append(f.read())
    assert out[0] == out[1] and out[0].count("\ttranscript\t") >= 15


def _both_ways(g, reads, known, tags=True):
    """What is found, and what is found if genome, reads and annotation are read from the other strand: places in g, with
    the probability and the name in the annotation."""
    length, pair, out = len(g), {"A": "T", "C": "G", "G": "C", "T": "A"}, []
    for back in (False, True):
        use, seq, said = reads, g, known
        if back:
            seq = [pair[x] for x in reversed(g)]
            use = [(length - at - sum(n for _, n in cigar), cigar[::-1], "".join(pair[x] for x in reversed(read)))
                   for at, cigar, read in reads]
            said = [([(length - b, length - a) for a, b in reversed(t)], "-" if s == "+" else "+") for t, s in known]
        with tempfile.TemporaryDirectory() as td:
            fa, bam = _aligned(td, seq, use, "x", *((("-x" if back else "+x"),) if tags else ("", int(back))))
            got = weft.assemble_reference(bam, os.path.join(td, "x.gtf"), ref_fasta=fa, guide_gtf=_guide(td, said), threads=2)
        out.append({tuple((length - b + 1, length - a + 1) for a, b in reversed(t.exons)) if back else tuple(t.exons):
                    (t.found_again, t.reference_id) for t in got})
    return out


def test_the_mirrored_genome_gives_the_mirrored_transcripts():
    """A short exon has three annotated places, and the alignments put its introns some bases off. The same comes out if
    genome, reads and annotation are read from the other strand."""
    rng = np.random.default_rng(1411)
    size, genes = 5000, 80
    g = _genome((genes + 2) * size, 1411)
    known, reads = [], []
    for k in range(genes):
        exon = _gene(g, rng, size * (k + 1), 7, DONOR, ACCEPTOR)
        at, forms = exon[3][0], []
        for _ in range(3):
            forms.append(exon[:3] + [(at + int(rng.integers(0, 12)), at + int(rng.integers(20, 36)))] + exon[4:])
        known += forms
        for form in forms:
            bases = "".join("".join(g[a:b]) for a, b in form)
            for _ in range(int(rng.integers(3, 12))):
                read = "".join(c if rng.random() > 0.04 else str(rng.choice(list("ACGT"))) for c in bases)
                s, t = int(rng.integers(-4, 5)), int(rng.integers(-4, 5))
                seen = form[:2] + [(form[2][0], form[2][1] + s), (form[3][0] + s, form[3][1] + t),
                                   (form[4][0] + t, form[4][1])] + form[5:]
                cigar = []
                for (a, b), after in zip(seen, seen[1:] + [None]):
                    cigar += [(0, b - a)] + ([(3, after[0] - b)] if after else [])
                reads.append((form[0][0], cigar, read))
    out = _both_ways(g, reads, [(t, "+") for t in known])
    assert len(out[0]) > genes and out[0] == out[1]


def test_two_genes_without_introns_on_both_strands_of_one_place():
    """Molecules without introns or a strand lie at one place, where a protein is encoded. A gene on each strand is
    annotated there, and one of them reaches into the first exon of a third gene beside it. The same comes out if all is
    read from the other strand."""
    rng = np.random.default_rng(1412)
    codons = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    size, genes = 8000, 60
    g = _genome((genes + 2) * size, 1412)
    known, reads = [], []
    for k in range(genes):
        at = size * (k + 1)
        exon = _gene(g, rng, at + 1700, 5, DONOR, ACCEPTOR)
        g[at + 400:at + 970] = list("ATG" + "".join(rng.choice(codons, 188)) + "TAA")
        known += [([(at, at + 1000)], "+"), ([(at + 350, exon[0][1] - 60)], "-"), (exon, "+")]
        molecules = [([(at, at + 1000)], 25), ([(at + 350, at + 1500)], 25), (exon, 12)]
        for form, n in molecules:
            for _ in range(n):
                part = [(form[0][0] + int(rng.integers(0, 6)), form[0][1])] + form[1:]
                part[-1] = (part[-1][0], part[-1][1] - int(rng.integers(0, 6)))
                cigar = [(0, part[0][1] - part[0][0])]
                for (_, end), (a, b) in zip(part, part[1:]):
                    cigar += [(3, a - end), (0, b - a)]
                reads.append((part[0][0], cigar, "".join("".join(g[a:b]) for a, b in part)))
    out = _both_ways(g, reads, known, tags=False)
    assert out[0] == out[1] and {name for _, name in out[0].values()} == {f"t{i}" for i in range(len(known))}


def test_v014_bgzf_recompression_invariance():
    """Different BGZF block boundaries / compression levels (-l 1 vs -l 9) yield bit-identical GTF."""
    import hashlib
    import struct
    import tempfile
    import zlib
    import numpy as _np
    import pysam as _pysam
    import weft as _weft

    rng = _np.random.default_rng(266)
    n_genes = 20
    seq = list("".join(rng.choice(list("ACGT"), 250_000)))
    for g in range(n_genes):
        base = 2000 + g * 8000
        for d, a in ((base + 300, base + 800), (base + 1100, base + 1700), (base + 300, base + 1700)):
            seq[d:d + 2] = list("GT")
            seq[a - 2:a] = list("AG")
            seq[d + 2:d + 6] = list("AAGT")
            seq[a - 14:a - 2] = list("TTTTCCTTCCTT")
    seq_s = "".join(seq)
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        with open(fa, "w") as f:
            f.write(f">chr1\n{seq_s}\n")
        _pysam.faidx(fa)
        b_raw = os.path.join(td, "raw.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq_s)}]}
        with _pysam.AlignmentFile(b_raw, "wb", header=hdr) as out:
            for g in range(n_genes):
                base = 2000 + g * 8000
                for k in range(30):
                    a = _pysam.AlignedSegment()
                    a.query_name = f"r_{g}_{k}"
                    a.flag = 0
                    a.reference_id = 0
                    a.reference_start = base
                    a.mapping_quality = 60
                    a.cigar = [(0, 300), (3, 500), (0, 300), (3, 600), (0, 300)]
                    s_rd = seq_s[base:base + 300] + seq_s[base + 800:base + 1100] + seq_s[base + 1700:base + 2000]
                    a.query_sequence = s_rd
                    a.query_qualities = _pysam.qualitystring_to_array("I" * len(s_rd))
                    a.set_tag("XS", "+")
                    a.set_tag("NM", 0)
                    out.write(a)
        with _pysam.BGZFile(b_raw, "rb") as fin:
            payload = fin.read()

        def pack_bgzf(raw_bytes: bytes, chunk: int, level: int) -> bytes:
            parts = []
            for off in range(0, len(raw_bytes), chunk):
                blk = raw_bytes[off:off + chunk]
                co = zlib.compressobj(level, zlib.DEFLATED, -15)
                cd = co.compress(blk) + co.flush()
                bsize = 18 + len(cd) + 8 - 1
                crc = zlib.crc32(blk) & 0xFFFFFFFF
                parts.append(struct.pack("<BBBBIBBHBBHH", 31, 139, 8, 4, 0, 0, 255, 6, 66, 67, 2, bsize) + cd + struct.pack("<II", crc, len(blk)))
            co = zlib.compressobj(level, zlib.DEFLATED, -15)
            cd = co.compress(b"") + co.flush()
            parts.append(struct.pack("<BBBBIBBHBBHH", 31, 139, 8, 4, 0, 0, 255, 6, 66, 67, 2, 18 + len(cd) + 8 - 1) + cd + struct.pack("<II", 0, 0))
            return b"".join(parts)

        hashes = []
        for idx, (chunk, lvl) in enumerate(((20000, 1), (60000, 9))):
            bp = os.path.join(td, f"re_{idx}.bam")
            open(bp, "wb").write(pack_bgzf(payload, chunk, lvl))
            gp = os.path.join(td, f"out_{idx}.gtf")
            txs = _weft.assemble_reference(bp, gp, ref_fasta=fa, threads=2)
            assert len(txs) >= 15
            hashes.append(hashlib.sha256(open(gp, "rb").read()).hexdigest())
        assert hashes[0] == hashes[1], f"BGZF recompression changed GTF: {hashes}"


def test_v014_malformed_guide_gtf_and_edge_cases_asan_safe():
    """Malformed -G GTF (huge coords, start>end, NUL bytes, 1-bp single-exon read) & broken==0 are ASan/UBSan clean."""
    import tempfile
    import pysam as _pysam
    import weft as _weft

    seq = "ACGT" * 2000
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "g.fa")
        with open(fa, "w") as f:
            f.write(f">chr1\n{seq}\n")
        _pysam.faidx(fa)
        gtf = os.path.join(td, "bad.gtf")
        with open(gtf, "wb") as f:
            f.write(b"\x00\n")
            f.write(b'chr1\tsrc\texon\t-9223372036854775808\t200\t.\t+\t.\tgene_id "GM"; transcript_id "TM";\n')
            f.write(b'chr1\tsrc\texon\t100abc\t200\t.\t+\t.\tgene_id "GT"; transcript_id "TT";\n')
            f.write(b'chr1\tsrc\texon\t100\t300\t.\t+\t.\tgene_id "GN"; transcript_id "TN";\n')
            f.write(b'chr1\tsrc\texon\t150\t200\t.\t+\t.\tgene_id "GN"; transcript_id "TN";\n')
            f.write(b'chr1\tsrc\texon\t3000000000\t3000000500\t.\t+\t.\tgene_id "G0"; transcript_id "T0";\n')
            f.write(b'chr1\tsrc\texon\t500\t400\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
            f.write(b'chr1\tsrc\texon\t1000\t1200\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n')
            f.write(b'chr1\tsrc\texon\t1500\t1700\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n')
            f.write(b'chr1\tsrc\texon\t2500\t2800\t.\t+\t.\tgene_id "G3"; transcript_id "T3";\n')
        bam = os.path.join(td, "edge.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        with _pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            a = _pysam.AlignedSegment()
            a.query_name = "onebp"; a.flag = 0; a.reference_id = 0; a.reference_start = 2800
            a.mapping_quality = 60; a.cigar = [(0, 1)]; a.query_sequence = "A"
            a.query_qualities = _pysam.qualitystring_to_array("I"); a.set_tag("XS", "+")
            out.write(a)
            for i in range(12):
                r = _pysam.AlignedSegment()
                r.query_name = f"s_{i}"; r.flag = 0; r.reference_id = 0; r.reference_start = 999
                r.mapping_quality = 60; r.cigar = [(0, 201), (3, 299), (0, 201)]
                s_rd = seq[999:1200] + seq[1499:1700]
                r.query_sequence = s_rd; r.query_qualities = _pysam.qualitystring_to_array("I" * len(s_rd))
                r.set_tag("XS", "+"); r.set_tag("NM", 0)
                out.write(r)
        txs = _weft.assemble_reference(bam, os.path.join(td, "out.gtf"), ref_fasta=fa, guide_gtf=gtf, threads=1)
        assert isinstance(txs, list)


def test_v014_zero_surviving_introns_emits_diagnostic_warning():
    """When spliced reads exist yet all observed introns are rejected, emit a clear RuntimeWarning."""
    import tempfile
    import warnings as _w
    import numpy as _np
    import pysam as _pysam
    import weft as _weft

    rng = _np.random.default_rng(777)
    seq = "".join(rng.choice(list("ACGT"), 200_000))
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "rand.fa")
        with open(fa, "w") as f:
            f.write(f">chr1\n{seq}\n")
        _pysam.faidx(fa)
        bam = os.path.join(td, "nonsplice.bam")
        hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
        with _pysam.AlignmentFile(bam, "wb", header=hdr) as out:
            for g in range(40):
                p = 1000 + g * 4000
                for k in range(3):
                    a = _pysam.AlignedSegment()
                    a.query_name = f"ns_{g}_{k}"; a.flag = 0; a.reference_id = 0; a.reference_start = p
                    a.mapping_quality = 60; a.cigar = [(0, 60), (3, 250), (0, 60)]
                    rd = seq[p:p + 60] + seq[p + 310:p + 370]
                    a.query_sequence = rd; a.query_qualities = _pysam.qualitystring_to_array("I" * len(rd))
                    a.set_tag("XS", "+"); a.set_tag("NM", 0)
                    out.write(a)
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            txs = _weft.assemble_reference(bam, os.path.join(td, "out.gtf"), ref_fasta=fa, threads=1)
        assert txs == []
        assert any("rejected" in str(w.message) for w in caught), f"Expected diagnostic warning, got: {[str(w.message) for w in caught]}"
