"""Where transcripts begin and end, how many molecules each one has, and annotated ones that the molecules show in part."""
from __future__ import annotations

import os
import tempfile

import numpy as np
from test_v013_introns_and_starts import _chain, _gene, _genome, _read, _run
from test_v014_annotation import ACCEPTOR, DONOR, _guide

SIZE = 7000  # bases between the genes of a test


def _length(exon):
    return sum(b - a for a, b in exon)


def _fragments(rng, exon, n, size=100, strand="+"):
    """n reads of so many bases from anywhere on a transcript; those over an intron know its strand."""
    reads = []
    for at in rng.integers(0, _length(exon) - size, size=n):
        at, blocks = _read(exon, int(at), int(at) + size)
        reads.append((at, blocks, strand if len(blocks) > 1 else None))
    return reads


def _by_chain(txs):
    return {_chain([(a - 1, b) for a, b in t.exons]): t for t in txs}


def test_transcripts_begin_and_end_where_most_molecules_do():
    """Of 60 molecules of each of 80 genes 36 are whole, 22 are broken somewhere, and 2 begin before the others and end
    after them, as if what lies there had been read on."""
    rng = np.random.default_rng(1510)
    g = _genome(82 * SIZE, 1510)
    genes, reads = [], []
    for k in range(80):
        exon = _gene(g, rng, SIZE * (k + 1), 6, DONOR, ACCEPTOR)
        size = _length(exon)
        for i in range(60):
            first, last = int(rng.integers(0, 6)), size - int(rng.integers(0, 6))
            if i < 22:
                first, last = (int(rng.integers(0, size // 2)), last) if i % 2 else (first, int(rng.integers(size // 2, size)))
            far = 60 + int(rng.integers(0, 100)) if i >= 58 else 0
            reads.append((*_read([(exon[0][0] - far, exon[0][1])] + exon[1:-1] + [(exon[-1][0], exon[-1][1] + far)],
                                 first, last + 2 * far), "+"))
        genes.append(exon)
    with tempfile.TemporaryDirectory() as td:
        got = _by_chain(_run(td, g, reads))
    off = [max(abs(got[_chain(x)].exons[0][0] - 1 - x[0][0]), abs(got[_chain(x)].exons[-1][1] - x[-1][1]))
           for x in genes if _chain(x) in got]
    print("ENDS", len(off), np.percentile(off, [50, 80, 90, 95, 100]))
    assert len(off) >= 78 and np.mean(np.array(off) <= 10) >= 0.95, f"bases beside the true ends: {sorted(off)[-10:]}"


def test_the_molecules_of_genes_on_both_strands_of_one_place():
    """90 pairs of genes, of which the last three exons of one lie over the last three of the other one. Reads within an
    exon do not tell their strand. Every gene has 30 to 3,000 of them."""
    rng = np.random.default_rng(1520)
    g = _genome(92 * SIZE, 1520)
    known, true, reads = [], {}, []
    for k in range(90):
        one = _gene(g, rng, SIZE * (k + 1), 6, DONOR, ACCEPTOR)
        other = []
        for a, b in one[3:]:  # the same places, some bases away
            other.append((a + 40, b + 30))
        at = one[-1][1] + 500
        for _ in range(3):
            size = int(rng.integers(150, 260))
            other.append((at, at + size))
            at += size + int(rng.integers(300, 500))
        for (_, a), (b, _) in zip(other, other[1:]):  # on the reverse strand an intron ends where this one begins
            g[a:a + 2], g[b - 2:b] = list("CT"), list("AC")
        for exon, strand in ((one, "+"), (other, "-")):
            n = int(30 * 100 ** rng.random())
            known.append((exon, strand))
            true[_chain(exon)] = n
            reads += _fragments(rng, exon, n, strand=strand)
    with tempfile.TemporaryDirectory() as td:
        got = _by_chain(_run(td, g, reads, guide=_guide(td, known)))
    n = [(true[c], got[c].abundance * _length([(a - 1, b) for a, b in got[c].exons]) / 100) for c in true if c in got]
    wrong = np.abs(np.log2([b / a for a, b in n]))
    print("BOTH", len(n), np.percentile(wrong, [50, 80, 90, 95, 100]).round(2))
    assert len(n) >= 178 and np.percentile(wrong, 90) < 0.4, f"90% of the numbers are right within a factor of {2 ** np.percentile(wrong, 90):.2f}"


def _sparse(seed, genes=500):
    """Genes of nine exons, all in the annotation. Six of ten are there, with 4 to 400 reads of 100 bases; at the others
    there are only some reads from the genome itself. Beside each lies a false one in the annotation, with an exon more."""
    rng = np.random.default_rng(seed)
    g = _genome((genes + 2) * SIZE, seed)
    known, there, absent, false, reads = [], {}, set(), set(), []
    for k in range(genes):
        exon = _gene(g, rng, SIZE * (k + 1), 9, DONOR, ACCEPTOR)
        i = int(rng.integers(1, 7))
        at = exon[i][1] + 90
        known += [(exon, "+"), (exon[:i + 1] + [(at, at + 80)] + exon[i + 1:], "+")]
        false.add(_chain(known[-1][0]))
        if rng.random() < 0.6:
            there[_chain(exon)] = n = int(4 * 100 ** rng.random())
            reads += _fragments(rng, exon, n)
        else:
            absent.add(_chain(exon))
            for at in rng.integers(exon[0][0], exon[-1][1] - 100, size=int(rng.integers(0, 12))):
                reads.append((int(at), [100], None))
    return g, known, there, absent, false, reads


def test_annotated_transcripts_that_are_shown_in_part():
    """What few molecules show of a transcript is enough if the annotation knows the rest, and it is marked. Those that
    are not there are not reported, and neither are the false ones beside them."""
    g, known, there, absent, false, reads = _sparse(1530)
    with tempfile.TemporaryDirectory() as td:
        got = _by_chain(_run(td, g, reads, guide=_guide(td, known)))
    part = {c for c, t in got.items() if t.introns_shown} if any(hasattr(t, "introns_shown") for t in got.values()) else set()
    some = [c for c, n in there.items() if 15 <= n < 60]
    print("PART", len(got), "in part", len(part), "right", len(part & set(there)), "| 15 to 60 reads:", len(some), "found", sum(c in got for c in some),
          "| absent", len(absent), "reported", len(absent & set(got)), "| false", len(false & set(got)), "| all there", len(there), "found", sum(c in got for c in there))
    assert sum(c in got for c in some) >= 0.8 * len(some)
    assert len(part & set(there)) >= 0.9 * len(part) and len(part) >= 30
    assert len(absent & set(got)) <= 0.02 * len(absent) and len(false & set(got)) <= 0.02 * len(false)
    for c in part:
        shown, all_ = map(int, got[c].introns_shown.split("/"))
        assert shown < all_ == len(c)


def test_genomic_dna_shows_no_annotated_transcript_in_part():
    """Reads from the genome itself lie in the exons of every annotated gene, but none goes over an intron."""
    rng = np.random.default_rng(1540)
    g, known, *_ = _sparse(1540, genes=200)
    for depth in (1, 12):
        reads = [(int(at), [100], None) for at in rng.integers(0, len(g) - 100, size=len(g) * depth // 100)]
        with tempfile.TemporaryDirectory() as td:
            txs = _run(td, g, reads, guide=_guide(td, known))
        assert not [t for t in txs if len(t.exons) > 1], f"{len(txs)} transcripts from genomic DNA"
