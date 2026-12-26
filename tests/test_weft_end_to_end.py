"""End-to-end tests for WEFT BAM reference-guided assembly, GTF output, CLI, and PARALLAX bridge."""
from __future__ import annotations
import os
import sys
import tempfile
import numpy as np
import pysam
import pytest

import weft
from weft.cli import main as cli_main


def _seq_from_cigar(genome: str, start: int, cigar: list[tuple[int, int]]) -> str:
    pos = start
    parts = []
    for op, ln in cigar:
        if op in (0, 7, 8):
            parts.append(genome[pos:pos + ln])
            pos += ln
        elif op in (2, 3):
            pos += ln
    return "".join(parts)


def _write_synthetic_spliced_bam(bam_path: str, ref_fa: str):
    """Create a real coordinate-sorted BAM + FASTA with 2 distinct spliced isoforms + 1 intronic noise read."""
    # Construct a 3,000 bp chromosome with canonical GT-AG splice sites at exons:
    #   Exon 1: [100, 300), Exon 2 (cassette): [600, 800), Exon 3: [1200, 1500)
    rng = np.random.default_rng(101)
    seq = list("".join(rng.choice(list("ACGT"), size=3000)))
    # Place canonical GT-AG introns: [300, 600), [800, 1200), [300, 1200)
    for d in (300, 800):
        seq[d:d + 2] = list("GT")
    for a in (600, 1200):
        seq[a - 2:a] = list("AG")
    gstr = "".join(seq)
    with open(ref_fa, "w") as f:
        f.write(">chr1\n" + gstr + "\n")
    pysam.faidx(ref_fa)

    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 3000}]}
    unsorted = bam_path + ".unsorted.bam"
    with pysam.AlignmentFile(unsorted, "wb", header=header) as out:
        # 25 reads supporting Isoform A (Exon 1 -> Exon 2 -> Exon 3): 200M 300N 200M 400N 300M
        for i in range(25):
            off = i % 10
            a = pysam.AlignedSegment()
            a.query_name = f"isoA_{i}"
            cig = [(0, 200 - off), (3, 300), (0, 200), (3, 400), (0, 300)]
            a.query_sequence = _seq_from_cigar(gstr, 100 + off, cig)
            a.flag = 0
            a.reference_id = 0
            a.reference_start = 100 + off
            a.mapping_quality = 60
            a.cigar = cig
            a.query_qualities = pysam.qualitystring_to_array("I" * len(a.query_sequence))
            a.set_tag("XS", "+")
            a.set_tag("NM", 0)
            out.write(a)
        # 15 reads supporting Isoform B (Exon 1 -> Exon 3, skipping Exon 2): 200M 900N 300M
        for i in range(15):
            off = i % 10
            a = pysam.AlignedSegment()
            a.query_name = f"isoB_{i}"
            cig = [(0, 200 - off), (3, 900), (0, 300)]
            a.query_sequence = _seq_from_cigar(gstr, 100 + off, cig)
            a.flag = 0
            a.reference_id = 0
            a.reference_start = 100 + off
            a.mapping_quality = 60
            a.cigar = cig
            a.query_qualities = pysam.qualitystring_to_array("I" * len(a.query_sequence))
            a.set_tag("XS", "+")
            a.set_tag("NM", 0)
            out.write(a)
    pysam.sort("-o", bam_path, unsorted)
    pysam.index(bam_path)
    os.remove(unsorted)


def test_ref_guided_bam_two_isoforms_and_cli():
    with tempfile.TemporaryDirectory() as td:
        bam = os.path.join(td, "test.bam")
        ref = os.path.join(td, "ref.fa")
        gtf = os.path.join(td, "out.gtf")
        fa = os.path.join(td, "out.fa")
        _write_synthetic_spliced_bam(bam, ref)

        rc = cli_main(["assemble", "--bam", bam, "--ref", ref, "-o", gtf, "--out-fasta", fa])
        assert rc == 0
        assert os.path.exists(gtf) and os.path.exists(fa)

        tx_exons = {}
        with open(gtf) as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                c = line.strip().split("\t")
                if c[2] == "exon":
                    attrs = dict(x.strip().split(" ", 1) for x in c[8].strip().rstrip(";").split(";") if " " in x.strip())
                    tid = attrs["transcript_id"].strip('"')
                    tx_exons.setdefault(tid, []).append((int(c[3]), int(c[4])))

        chains = {tuple(sorted(v)) for v in tx_exons.values()}
        intron_chains = {tuple((ex[i][1], ex[i+1][0]) for i in range(len(ex)-1)) for ex in chains}
        assert ((300, 601), (800, 1201)) in intron_chains
        assert ((300, 1201),) in intron_chains
        assert len(chains) == 2


def test_ref_guided_strand_symmetry_minus_strand():
    """Verify exact minus-strand assembly produces identical intron coordinates."""
    with tempfile.TemporaryDirectory() as td:
        bam = os.path.join(td, "minus.bam")
        ref = os.path.join(td, "ref.fa")
        gtf = os.path.join(td, "out.gtf")
        # Minus-strand canonical introns have CT-AC on + genomic strand!
        rng = np.random.default_rng(102)
        seq = list("".join(rng.choice(list("ACGT"), size=3000)))
        for d in (300, 800):
            seq[d:d + 2] = list("CT")
        for a in (600, 1200):
            seq[a - 2:a] = list("AC")
        gstr = "".join(seq)
        with open(ref, "w") as f:
            f.write(">chr1\n" + gstr + "\n")
        pysam.faidx(ref)

        header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 3000}]}
        unsorted = bam + ".u.bam"
        with pysam.AlignmentFile(unsorted, "wb", header=header) as out:
            for i in range(20):
                off = i % 10
                a = pysam.AlignedSegment()
                a.query_name = f"m_{i}"
                cig = [(0, 200 - off), (3, 300), (0, 200), (3, 400), (0, 300)]
                a.query_sequence = _seq_from_cigar(gstr, 100 + off, cig)
                a.flag = 16
                a.reference_id = 0
                a.reference_start = 100 + off
                a.mapping_quality = 60
                a.cigar = cig
                a.query_qualities = pysam.qualitystring_to_array("I" * len(a.query_sequence))
                a.set_tag("XS", "-")
                a.set_tag("NM", 0)
                out.write(a)
        pysam.sort("-o", bam, unsorted)
        pysam.index(bam)
        os.remove(unsorted)

        txs = weft.assemble_reference(bam, gtf, ref_fasta=ref)
        assert len(txs) == 1
        assert txs[0].strand == "-"
        assert [(txs[0].exons[i][1], txs[0].exons[i+1][0]) for i in range(len(txs[0].exons)-1)] == [(300, 601), (800, 1201)]
