"""Regression tests reproducing and verifying cures for all 4 P0 workflow blockers."""
from __future__ import annotations

import gzip
import os
import re
import tempfile

import numpy as np
import pysam
import pytest

import weft
from weft.cli import main as cli_main
from weft.ref_graph import assemble_reference


def _make_genome_with_genes(length: int = 20000, seed: int = 42):
    rng = np.random.default_rng(seed)
    seq = list("".join(rng.choice(["A", "C", "G", "T"], size=length)))
    # + strand gene: 3 exons (500..700), (1200..1450), (2000..2300) -> GT..AG
    plus_exons = [(500, 700), (1200, 1450), (2000, 2300)]
    for (_, e1), (s2, _) in zip(plus_exons, plus_exons[1:]):
        seq[e1:e1 + 2] = list("GT")
        seq[s2 - 2:s2] = list("AG")
    # + strand isoform B (skips middle exon): (500..700), (2000..2300) -> GT..AG already set!
    plus_iso_b = [(500, 700), (2000, 2300)]

    # - strand gene: 3 exons (5500..5750), (6300..6500), (7100..7400) -> CT..AC
    minus_exons = [(5500, 5750), (6300, 6500), (7100, 7400)]
    for (_, e1), (s2, _) in zip(minus_exons, minus_exons[1:]):
        seq[e1:e1 + 2] = list("CT")
        seq[s2 - 2:s2] = list("AC")

    # + strand gene 2 (for sample 2 novel isoform): (11000..11250), (11800..12050), (12600..12900)
    gene2_exons = [(11000, 11250), (11800, 12050), (12600, 12900)]
    for (_, e1), (s2, _) in zip(gene2_exons, gene2_exons[1:]):
        seq[e1:e1 + 2] = list("GT")
        seq[s2 - 2:s2] = list("AG")

    # + strand gene 3 (unexpressed reference gene): (15500..15750), (16300..16600)
    gene3_exons = [(15500, 15750), (16300, 16600)]
    for (_, e1), (s2, _) in zip(gene3_exons, gene3_exons[1:]):
        seq[e1:e1 + 2] = list("GT")
        seq[s2 - 2:s2] = list("AG")

    return "".join(seq), {
        "plus_a": plus_exons,
        "plus_b": plus_iso_b,
        "minus": minus_exons,
        "gene2": gene2_exons,
        "gene3": gene3_exons,
    }


def _write_fasta(path: str, chrom: str, seq: str, fai: bool = True):
    with open(path, "w") as f:
        f.write(f">{chrom}\n")
        for i in range(0, len(seq), 80):
            f.write(seq[i:i + 80] + "\n")
    if fai:
        pysam.faidx(path)


def _cigar_and_seq_for_tx(seq: str, exons, start_offset: int, end_trim: int):
    # Build full-length spliced read across exons[0][0]+start_offset .. exons[-1][1]-end_trim
    ex = list(exons)
    ex[0] = (ex[0][0] + start_offset, ex[0][1])
    ex[-1] = (ex[-1][0], ex[-1][1] - end_trim)
    cigar = []
    qseq = []
    for idx, (s, e) in enumerate(ex):
        if idx > 0:
            cigar.append((3, s - ex[idx - 1][1]))
        cigar.append((0, e - s))
        qseq.append(seq[s:e])
    return ex[0][0], cigar, "".join(qseq)


def _write_alignments(
    out_path: str,
    seq: str,
    tx_specs,
    *,
    fmt: str = "bam",
    ref_fasta: str | None = None,
    with_xs: bool = True,
    flag_mode: str = "unstranded",
    strip_seq: bool = False,
):
    """Write coordinate-sorted BAM, CRAM, or SAM from list of (exons, strand, count)."""
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": len(seq)}]}
    records = []
    rid = 0
    for exons, strand, count in tx_specs:
        for i in range(count):
            off = i % 6
            trim = (i // 6) % 6
            rstart, cigar, qseq = _cigar_and_seq_for_tx(seq, exons, off, trim)
            if flag_mode == "unstranded":
                flag = 0 if (i % 2 == 0) else 16
            elif flag_mode == "forward":
                flag = 0 if strand == "+" else 16
            elif flag_mode == "reverse":
                flag = 16 if strand == "+" else 0
            else:
                raise ValueError(flag_mode)
            records.append((rstart, rid, f"r_{rid}", flag, cigar, qseq, strand))
            rid += 1
    records.sort(key=lambda x: (x[0], x[1]))

    if fmt == "bam":
        mode, kw = "wb", {}
    elif fmt == "cram":
        mode, kw = "wc", {"reference_filename": ref_fasta}
    elif fmt == "sam":
        mode, kw = "w", {}
    else:
        raise ValueError(fmt)

    with pysam.AlignmentFile(out_path, mode, header=header, **kw) as out:
        for rstart, _, qname, flag, cigar, qseq, strand in records:
            a = pysam.AlignedSegment()
            a.query_name = qname
            if not strip_seq:
                a.query_sequence = qseq
                a.query_qualities = pysam.qualitystring_to_array("I" * len(qseq))
            a.flag = flag
            a.reference_id = 0
            a.reference_start = rstart
            a.mapping_quality = 60
            a.cigar = cigar
            a.set_tag("NM", 0)
            if with_xs:
                a.set_tag("XS", strand)
            out.write(a)


def _write_gtf(path: str, entries):
    """entries: list of (gene_id, transcript_id, gene_name, strand, exons)."""
    with open(path, "w") as f:
        for gid, tid, gname, strand, exons in entries:
            attrs = f'gene_id "{gid}"; transcript_id "{tid}";'
            if gname:
                attrs += f' gene_name "{gname}";'
            f.write(f"chr1\tref\ttranscript\t{exons[0][0]+1}\t{exons[-1][1]}\t.\t{strand}\t.\t{attrs}\n")
            for idx, (s, e) in enumerate(exons, 1):
                f.write(f'chr1\tref\texon\t{s+1}\t{e}\t.\t{strand}\t.\t{attrs} exon_number "{idx}";\n')


def _write_gff3(path: str, entries, *, shared_exon_pair=None, append_fasta=True, gzipped=False):
    """Write real-world GFF3 with gene->mRNA->exon hierarchy, URL encoding, optional multi-parent exon & ##FASTA."""
    lines = ["##gff-version 3\n"]
    seen_genes = set()
    for gid, tid, gname, strand, exons in entries:
        if gid not in seen_genes:
            seen_genes.add(gid)
            g_start = min(e[0] for g, _, _, _, ex in entries if g == gid for e in ex) + 1
            g_end = max(e[1] for g, _, _, _, ex in entries if g == gid for e in ex)
            lines.append(
                f"chr1\tSCANSION\tgene\t{g_start}\t{g_end}\t.\t{strand}\t.\tID={gid};Name={gname}\n"
            )
        lines.append(
            f"chr1\tSCANSION\tmRNA\t{exons[0][0]+1}\t{exons[-1][1]}\t.\t{strand}\t.\t"
            f"ID={tid};Parent={gid};Note=isoform%20test%3Bverified\n"
        )
    # Emit exons (merging shared_exon_pair if requested)
    if shared_exon_pair:
        # Group identical (strand, s, e) across transcripts in shared_exon_pair
        by_exon = {}
        order = []
        for _, tid, _, strand, exons in entries:
            for s, e in exons:
                key = (strand, s, e)
                if key not in by_exon:
                    by_exon[key] = []
                    order.append(key)
                by_exon[key].append(tid)
        for idx, (strand, s, e) in enumerate(order, 1):
            parents = ",".join(by_exon[(strand, s, e)])
            lines.append(f"chr1\tSCANSION\texon\t{s+1}\t{e}\t.\t{strand}\t.\tID=ex{idx};Parent={parents}\n")
    else:
        idx = 0
        for _, tid, _, strand, exons in entries:
            for s, e in exons:
                idx += 1
                lines.append(f"chr1\tSCANSION\texon\t{s+1}\t{e}\t.\t{strand}\t.\tID=ex{idx};Parent={tid}\n")
    if append_fasta:
        lines.append("##FASTA\n>chr1\nACGTACGT\n")
    opener = gzip.open if gzipped else open
    with opener(path, "wt", encoding="utf-8") as f:
        f.writelines(lines)


# ===========================================================================
# P0 #1: Default STAR BAM (no XS/ts tag) without --ref must NOT silently emit
# strand='.' on spliced multi-exon transcripts
# ===========================================================================
def test_p0_1_star_no_xs_with_ref_and_without_ref(capsys):
    seq, genes = _make_genome_with_genes()
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "ref.fa")
        _write_fasta(fa, "chr1", seq)
        bam = os.path.join(td, "star_no_xs.bam")
        _write_alignments(
            bam, seq,
            [(genes["plus_a"], "+", 40), (genes["minus"], "-", 40)],
            fmt="bam", with_xs=False, flag_mode="unstranded",
        )

        # (a) With --ref: both + and - spliced transcripts recover exact strands in {+, -}
        out_with_ref = os.path.join(td, "with_ref.gtf")
        rc = cli_main(["assemble", "--bam", bam, "--ref", fa, "-o", out_with_ref, "-t", "2"])
        assert rc == 0
        txs = weft.ref_graph._parse_gtf_transcripts(out_with_ref)
        spliced = [t for t in txs if len(t.exons) > 1]
        assert len(spliced) == 2
        assert {t.strand for t in spliced} == {"+", "-"}

        # (b) With --ref and stripped SEQ (*): canonical splice sites still infer strand!
        bam_noseq = os.path.join(td, "star_no_xs_noseq.bam")
        _write_alignments(
            bam_noseq, seq,
            [(genes["plus_a"], "+", 40), (genes["minus"], "-", 40)],
            fmt="bam", with_xs=False, flag_mode="unstranded", strip_seq=True,
        )
        out_noseq = os.path.join(td, "noseq.gtf")
        txs_ns = assemble_reference(bam_noseq, out_noseq, ref_fasta=fa, threads=2)
        assert len([t for t in txs_ns if len(t.exons) > 1]) == 2
        assert {t.strand for t in txs_ns if len(t.exons) > 1} == {"+", "-"}

        # (c) Without --ref (and without -G or --stranded forward/reverse):
        # MUST fail closed with an explicit actionable error instead of emitting strand='.'!
        out_no_ref = os.path.join(td, "no_ref.gtf")
        with pytest.raises(ValueError, match=r"(?i)--ref|XS|strand"):
            assemble_reference(bam, out_no_ref, ref_fasta=None, threads=2)
        capsys.readouterr()
        rc_fail = cli_main(["assemble", "--bam", bam, "-o", out_no_ref, "-t", "2"])
        err = capsys.readouterr().err
        assert rc_fail != 0
        assert "--ref" in err and "XS" in err

        # (d) Without --ref, WITH -G guide annotation: recovers exact {+, -} strands from guide introns!
        guide = os.path.join(td, "guide.gtf")
        _write_gtf(guide, [
            ("GENE_P", "TX_P", "PLUS1", "+", genes["plus_a"]),
            ("GENE_M", "TX_M", "MINUS1", "-", genes["minus"]),
        ])
        out_guide_only = os.path.join(td, "guide_only.gtf")
        txs_g = assemble_reference(bam, out_guide_only, ref_fasta=None, guide_gtf=guide, threads=2)
        spliced_g = [t for t in txs_g if len(t.exons) > 1]
        assert len(spliced_g) == 2
        assert {t.strand for t in spliced_g} == {"+", "-"}


# ===========================================================================
# P0 #2: -G guide parser must natively parse GFF3 (including multi-parent exons,
# gene->mRNA->exon hierarchy, URL-escaped attributes, ##FASTA, and .gff3.gz)
# ===========================================================================
def test_p0_2_guide_gff3_native_support():
    seq, genes = _make_genome_with_genes()
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "ref.fa")
        _write_fasta(fa, "chr1", seq)
        bam = os.path.join(td, "reads.bam")
        _write_alignments(
            bam, seq,
            [(genes["plus_a"], "+", 45), (genes["plus_b"], "+", 25), (genes["minus"], "-", 40)],
            fmt="bam", with_xs=True,
        )
        entries = [
            ("GENE_PLUS", "TX_PLUS_A", "BRCA_SIM", "+", genes["plus_a"]),
            ("GENE_PLUS", "TX_PLUS_B", "BRCA_SIM", "+", genes["plus_b"]),
            ("GENE_MINUS", "TX_MINUS", "TP53_SIM", "-", genes["minus"]),
        ]
        gff3 = os.path.join(td, "ref.gff3")
        gff3_gz = os.path.join(td, "ref.gff3.gz")
        _write_gff3(gff3, entries, shared_exon_pair=True, append_fasta=True, gzipped=False)
        _write_gff3(gff3_gz, entries, shared_exon_pair=True, append_fasta=True, gzipped=True)

        for label, gpath in [("plain", gff3), ("gz", gff3_gz)]:
            out_gtf = os.path.join(td, f"out_{label}.gtf")
            rc = cli_main(["assemble", "--bam", bam, "--ref", fa, "-G", gpath, "-o", out_gtf, "-t", "2"])
            assert rc == 0
            txt = open(out_gtf).read()
            assert 'reference_id "TX_PLUS_A"' in txt, f"{label}: missing TX_PLUS_A in GTF"
            assert 'reference_id "TX_PLUS_B"' in txt, f"{label}: missing TX_PLUS_B (multi-parent exon!) in GTF"
            assert 'reference_id "TX_MINUS"' in txt, f"{label}: missing TX_MINUS in GTF"
            assert 'ref_gene_id "GENE_PLUS"' in txt
            assert 'ref_gene_id "GENE_MINUS"' in txt
            assert 'gene_name "BRCA_SIM"' in txt
            assert 'gene_name "TP53_SIM"' in txt


# ===========================================================================
# P0 #3: Native multi-threaded CRAM/SAM streaming with ZERO temporary .bam spill
# ===========================================================================
def test_p0_3_cram_and_sam_native_streaming_zero_bam_spill(monkeypatch):
    seq, genes = _make_genome_with_genes()
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "ref.fa")
        _write_fasta(fa, "chr1", seq, fai=True)
        bam = os.path.join(td, "sample.bam")
        cram = os.path.join(td, "sample.cram")
        sam = os.path.join(td, "sample.sam")
        specs = [(genes["plus_a"], "+", 40), (genes["minus"], "-", 40)]
        _write_alignments(bam, seq, specs, fmt="bam", with_xs=True)
        _write_alignments(cram, seq, specs, fmt="cram", ref_fasta=fa, with_xs=True)
        _write_alignments(sam, seq, specs, fmt="sam", with_xs=True)

        # Reference BAM output
        out_bam = os.path.join(td, "from_bam.gtf")
        assemble_reference(bam, out_bam, ref_fasta=fa, threads=2)
        bam_body = [l for l in open(out_bam) if not l.startswith("#")]

        # Monitor TemporaryDirectory creation & TMPDIR contents: ZERO .bam temp conversion!
        created_tmp_bams = []
        orig_align = pysam.AlignmentFile

        def _forbid_python_bam_write(*args, **kwargs):
            mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
            if isinstance(mode, str) and "w" in mode:
                created_tmp_bams.append((args, kwargs))
            return orig_align(*args, **kwargs)

        tiny_tmp = os.path.join(td, "tiny_tmp")
        os.makedirs(tiny_tmp)
        monkeypatch.setenv("TMPDIR", tiny_tmp)
        monkeypatch.setenv("WEFT_TMPDIR", tiny_tmp)
        monkeypatch.setattr(pysam, "AlignmentFile", _forbid_python_bam_write)

        out_cram_t4 = os.path.join(td, "from_cram_t4.gtf")
        out_cram_t1 = os.path.join(td, "from_cram_t1.gtf")
        out_sam = os.path.join(td, "from_sam.gtf")
        rc1 = cli_main(["assemble", "--bam", cram, "--ref", fa, "-o", out_cram_t4, "-t", "4"])
        assert rc1 == 0
        rc2 = cli_main(["assemble", "--bam", cram, "--ref", fa, "-o", out_cram_t1, "-t", "1"])
        assert rc2 == 0
        rc3 = cli_main(["assemble", "--bam", sam, "--ref", fa, "-o", out_sam, "-t", "2"])
        assert rc3 == 0

        assert created_tmp_bams == [], f"Python wrote temp BAM instead of native C++ streaming: {created_tmp_bams}"
        assert [f for f in os.listdir(tiny_tmp) if f.endswith(".bam")] == []

        cram_body_t4 = [l for l in open(out_cram_t4) if not l.startswith("#")]
        cram_body_t1 = [l for l in open(out_cram_t1) if not l.startswith("#")]
        sam_body = [l for l in open(out_sam) if not l.startswith("#")]
        assert cram_body_t4 == bam_body, "CRAM output must match BAM output bit-for-bit"
        assert cram_body_t1 == cram_body_t4, "CRAM -t 1 and -t 4 must match bit-for-bit"
        assert sam_body == bam_body, "SAM output must match BAM output bit-for-bit"


# ===========================================================================
# P0 #4: Multi-sample `weft merge` + `-e` reference-only quantification +
# `est_counts`/`FPKM`/`cov` + `-A gene_abund.tsv` + `-B ballgown/` (`tximport`)
# ===========================================================================
def test_p0_4_merge_and_estimate_only_and_abundance_tables():
    seq, genes = _make_genome_with_genes()
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "ref.fa")
        _write_fasta(fa, "chr1", seq)

        # Reference annotation has plus_a, plus_b (same gene), minus, and unexpressed gene3 (NOT gene2!)
        ref_gtf = os.path.join(td, "ref.gtf")
        _write_gtf(ref_gtf, [
            ("REF_G1", "REF_T1A", "GENE1", "+", genes["plus_a"]),
            ("REF_G1", "REF_T1B", "GENE1", "+", genes["plus_b"]),
            ("REF_G_M", "REF_TM", "GENEM", "-", genes["minus"]),
            ("REF_G3", "REF_T3", "GENE3", "+", genes["gene3"]),
        ])

        # Sample 1: expresses REF_T1A (80 reads) and REF_T1B (20 reads) -> 4:1 ratio; NO gene2, NO gene3
        s1_bam = os.path.join(td, "s1.bam")
        _write_alignments(s1_bam, seq, [(genes["plus_a"], "+", 80), (genes["plus_b"], "+", 20)], fmt="bam")
        # Sample 2: expresses novel gene2 (50 reads) and minus gene (40 reads); NO plus_a/b, NO gene3
        s2_bam = os.path.join(td, "s2.bam")
        _write_alignments(s2_bam, seq, [(genes["gene2"], "+", 50), (genes["minus"], "-", 40)], fmt="bam")

        s1_gtf = os.path.join(td, "s1.gtf")
        s2_gtf = os.path.join(td, "s2.gtf")
        assert cli_main(["assemble", "--bam", s1_bam, "--ref", fa, "-o", s1_gtf, "-t", "2"]) == 0
        assert cli_main(["assemble", "--bam", s2_bam, "--ref", fa, "-o", s2_gtf, "-t", "2"]) == 0

        # 1. Multi-sample cohort merge (`weft merge`) — and verify permutation invariance!
        merged = os.path.join(td, "merged.gtf")
        merged_rev = os.path.join(td, "merged_rev.gtf")
        assert cli_main(["merge", s1_gtf, s2_gtf, "-G", ref_gtf, "-o", merged]) == 0
        assert cli_main(["merge", s2_gtf, s1_gtf, "-G", ref_gtf, "-o", merged_rev]) == 0
        assert open(merged).read() == open(merged_rev).read(), "weft merge must be permutation-invariant!"

        # Check merged contains all 5 non-redundant isoforms (4 from ref + 1 novel gene2)
        m_txs = weft.ref_graph._parse_gtf_transcripts(merged)
        assert len(m_txs) == 5, f"Expected 5 merged transcripts, got {len(m_txs)}"

        # 2. `-e` without `-G` fails closed cleanly
        assert cli_main(["assemble", "--bam", s1_bam, "--ref", fa, "-e", "-o", os.path.join(td, "bad.gtf")]) != 0

        # 3. Quantify both samples with `-e -G merged.gtf -A gene_abund.tsv -B ballgown/`
        s1_q = os.path.join(td, "s1_quant.gtf")
        s2_q = os.path.join(td, "s2_quant.gtf")
        s1_a = os.path.join(td, "s1_gene_abund.tsv")
        s2_a = os.path.join(td, "s2_gene_abund.tsv")
        s1_b = os.path.join(td, "s1_ballgown")
        s2_b = os.path.join(td, "s2_ballgown")

        assert cli_main([
            "assemble", "--bam", s1_bam, "--ref", fa, "-e", "-G", merged,
            "-A", s1_a, "-B", s1_b, "-o", s1_q, "-t", "2",
        ]) == 0
        assert cli_main([
            "assemble", "--bam", s2_bam, "--ref", fa, "-e", "-G", merged,
            "-A", s2_a, "-B", s2_b, "-o", s2_q, "-t", "2",
        ]) == 0

        # Exact transcript_id and gene_id preservation across cohort
        q1 = weft.ref_graph._parse_gtf_transcripts(s1_q)
        q2 = weft.ref_graph._parse_gtf_transcripts(s2_q)
        assert [t.transcript_id for t in q1] == [t.transcript_id for t in m_txs]
        assert [t.transcript_id for t in q2] == [t.transcript_id for t in m_txs]
        assert [t.gene_id for t in q1] == [t.gene_id for t in m_txs]

        # Check GTF attributes: FPKM, TPM, cov, est_counts on transcript lines; cov on exon lines
        q1_txt = open(s1_q).read()
        tx_lines = [l for l in q1_txt.splitlines() if not l.startswith("#") and l.split("\t")[2] == "transcript"]
        ex_lines = [l for l in q1_txt.splitlines() if not l.startswith("#") and l.split("\t")[2] == "exon"]
        assert len(tx_lines) == 5
        for ln in tx_lines:
            assert 'cov "' in ln and 'FPKM "' in ln and 'TPM "' in ln and 'est_counts "' in ln
        for ln in ex_lines:
            assert 'cov "' in ln

        # Check 4:1 ratio on Gene1 isoforms in s1, and exact 0 on unexpressed gene3
        by_ref_s1 = {t.reference_id or "NOVEL": t for t in q1}
        by_ref_s2 = {t.reference_id or "NOVEL": t for t in q2}
        assert by_ref_s1["REF_T1A"].est_counts > 60.0
        assert by_ref_s1["REF_T1B"].est_counts > 10.0
        ratio = by_ref_s1["REF_T1A"].est_counts / by_ref_s1["REF_T1B"].est_counts
        assert 2.5 <= ratio <= 6.0, f"Expected ~4:1 est_counts ratio, got {ratio:.2f}"
        assert by_ref_s1["REF_T3"].est_counts == 0.0
        assert by_ref_s1["NOVEL"].est_counts == 0.0
        assert by_ref_s2["NOVEL"].est_counts > 35.0
        assert by_ref_s2["REF_TM"].est_counts > 25.0
        assert by_ref_s2["REF_T3"].est_counts == 0.0

        # Check -A gene abundance table format & consistency
        a_lines = [l.rstrip("\n").split("\t") for l in open(s1_a) if l.strip()]
        assert a_lines[0] == [
            "Gene ID", "Gene Name", "Reference", "Strand", "Start", "End", "Coverage", "FPKM", "TPM", "est_counts"
        ]
        assert len(a_lines) == 1 + len({t.gene_id for t in m_txs})
        a_map = {row[0]: row for row in a_lines[1:]}
        g1_id = by_ref_s1["REF_T1A"].gene_id
        assert float(a_map[g1_id][9]) == pytest.approx(
            by_ref_s1["REF_T1A"].est_counts + by_ref_s1["REF_T1B"].est_counts, rel=1e-2, abs=1e-2
        )

        # Check -B Ballgown / tximport(type="stringtie") directory
        for bdir in (s1_b, s2_b):
            for fname in ("t_data.ctab", "e_data.ctab", "i_data.ctab", "e2t.ctab", "i2t.ctab"):
                assert os.path.isfile(os.path.join(bdir, fname)), f"Missing {fname} in {bdir}"
        t1_rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(s1_b, "t_data.ctab")) if l.strip()]
        t2_rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(s2_b, "t_data.ctab")) if l.strip()]
        assert t1_rows[0] == [
            "t_id", "chr", "strand", "start", "end", "t_name", "num_exons", "length", "gene_id", "gene_name", "cov", "FPKM"
        ]
        assert [r[5] for r in t1_rows[1:]] == [r[5] for r in t2_rows[1:]] == [t.transcript_id for t in m_txs]


def test_p0_1_star_no_xs_stranded_forward_and_reverse_without_ref():
    """Without --ref or XS/ts tags, --stranded forward|reverse assigns exact {+, -} strands."""
    seq, genes = _make_genome_with_genes()
    with tempfile.TemporaryDirectory() as td:
        for mode in ("forward", "reverse"):
            bam = os.path.join(td, f"star_{mode}.bam")
            _write_alignments(
                bam, seq,
                [(genes["plus_a"], "+", 40), (genes["minus"], "-", 40)],
                fmt="bam", with_xs=False, flag_mode=mode,
            )
            out_gtf = os.path.join(td, f"out_{mode}.gtf")
            txs = assemble_reference(bam, out_gtf, ref_fasta=None, stranded=mode, threads=2)
            spliced = [t for t in txs if len(t.exons) > 1]
            assert len(spliced) == 2
            by_pos = {t.exons[0][0]: t.strand for t in spliced}
            assert any(s == "+" and p < 1000 for p, s in by_pos.items())
            assert any(s == "-" and p > 5000 for p, s in by_pos.items())


def test_p0_2_gff3_refseq_ensembl_and_out_of_order_features():
    """GFF3 parser handles RefSeq (gene=), Ensembl (transcript_id= + Name=), CDS skipping, and exon-before-mRNA order."""
    seq, genes = _make_genome_with_genes()
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "ref.fa")
        _write_fasta(fa, "chr1", seq)
        bam = os.path.join(td, "reads.bam")
        _write_alignments(bam, seq, [(genes["plus_a"], "+", 45), (genes["minus"], "-", 45)], fmt="bam", with_xs=True)
        gff3 = os.path.join(td, "dialects.gff3")
        with open(gff3, "w") as f:
            f.write("##gff-version 3\n")
            # Out-of-order: exons BEFORE mRNA and gene (RefSeq style for + gene)
            for idx, (s, e) in enumerate(genes["plus_a"], 1):
                f.write(f"chr1\tRefSeq\texon\t{s+1}\t{e}\t.\t+\t.\tID=exP{idx};Parent=rna-NM_001.1;gene=BRCA1\n")
                f.write(f"chr1\tRefSeq\tCDS\t{s+1}\t{e}\t.\t+\t0\tID=cdsP{idx};Parent=rna-NM_001.1\n")
            f.write(f"chr1\tRefSeq\tmRNA\t501\t2300\t.\t+\t.\tID=rna-NM_001.1;Parent=gene-BRCA1;transcript_id=NM_001.1;gene=BRCA1\n")
            f.write(f"chr1\tRefSeq\tgene\t501\t2300\t.\t+\t.\tID=gene-BRCA1;Name=BRCA1\n")
            # Ensembl style for - gene
            f.write(f"chr1\tEnsembl\tgene\t5501\t7400\t.\t-\t.\tID=gene:ENSG0002;gene_id=ENSG0002;Name=TP53\n")
            f.write(f"chr1\tEnsembl\tmRNA\t5501\t7400\t.\t-\t.\tID=transcript:ENST0002;Parent=gene:ENSG0002;transcript_id=ENST0002\n")
            for idx, (s, e) in enumerate(genes["minus"], 1):
                f.write(f"chr1\tEnsembl\texon\t{s+1}\t{e}\t.\t-\t.\tID=exM{idx};Parent=transcript:ENST0002\n")

        out_gtf = os.path.join(td, "out.gtf")
        txs = assemble_reference(bam, out_gtf, ref_fasta=fa, guide_gtf=gff3, threads=2)
        by_ref = {t.reference_id: t for t in txs}
        assert "NM_001.1" in by_ref and by_ref["NM_001.1"].gene_name == "BRCA1"
        assert "ENST0002" in by_ref and by_ref["ENST0002"].ref_gene_id == "ENSG0002" and by_ref["ENST0002"].gene_name == "TP53"


def test_p0_3_sam_gz_and_fa_gz_zero_tmp_spill(monkeypatch):
    """Gzipped .sam.gz and .fa.gz stream natively with zero temp .bam or .fa files written to TMPDIR."""
    seq, genes = _make_genome_with_genes()
    with tempfile.TemporaryDirectory() as td:
        fa_gz = os.path.join(td, "ref.fa.gz")
        with gzip.open(fa_gz, "wt") as f:
            f.write(">chr1\n")
            for i in range(0, len(seq), 80):
                f.write(seq[i:i + 80] + "\n")
        sam = os.path.join(td, "reads.sam")
        _write_alignments(sam, seq, [(genes["plus_a"], "+", 40), (genes["minus"], "-", 40)], fmt="sam", with_xs=True)
        sam_gz = os.path.join(td, "reads.sam.gz")
        with open(sam, "rb") as fin, gzip.open(sam_gz, "wb") as fout:
            fout.write(fin.read())

        tiny_tmp = os.path.join(td, "tiny_tmp")
        os.makedirs(tiny_tmp)
        monkeypatch.setenv("TMPDIR", tiny_tmp)
        monkeypatch.setenv("WEFT_TMPDIR", tiny_tmp)
        out_gtf = os.path.join(td, "out.gtf")
        txs = assemble_reference(sam_gz, out_gtf, ref_fasta=fa_gz, threads=2)
        assert len([t for t in txs if len(t.exons) > 1]) == 2
        assert [f for f in os.listdir(tiny_tmp) if f.endswith((".bam", ".fa"))] == []


def test_p0_4_merge_manifest_subchain_collapse_and_zero_read_estimate_null():
    """weft merge supports mergelist.txt, collapses strict partial sub-chain fragments, and -e emits exact 0 on empty BAMs."""
    seq, genes = _make_genome_with_genes()
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "ref.fa")
        _write_fasta(fa, "chr1", seq)
        # s1 has full 3-exon plus_a; s2 has partial 2-exon sub-chain of plus_a (exons 2 and 3, strictly contained) + gene2
        s1_gtf = os.path.join(td, "s1.gtf")
        s2_gtf = os.path.join(td, "s2.gtf")
        _write_gtf(s1_gtf, [("G1", "G1.1", "", "+", genes["plus_a"])])
        partial_sub = [(1210, 1450), (2000, 2290)]  # strict contiguous sub-chain of plus_a!
        _write_gtf(s2_gtf, [("G1", "G1.1", "", "+", partial_sub), ("G2", "G2.1", "", "+", genes["gene2"])])

        manifest = os.path.join(td, "mergelist.txt")
        with open(manifest, "w") as f:
            f.write(f"{s1_gtf}\n{s2_gtf}\n")
        merged = os.path.join(td, "merged.gtf")
        assert cli_main(["merge", manifest, "-o", merged, "-l", "MSTRG"]) == 0
        m_txs = weft.ref_graph._parse_gtf_transcripts(merged)
        assert len(m_txs) == 2, f"Partial sub-chain should have collapsed into full isoform, got {len(m_txs)}"
        assert all(t.gene_id.startswith("MSTRG.") for t in m_txs)

        # Empty (0-read) BAM with -e: exact 0.000 counts, FPKM, TPM, cov on every transcript, zero NaN!
        empty_bam = os.path.join(td, "empty.bam")
        _write_alignments(empty_bam, seq, [], fmt="bam")
        out_q = os.path.join(td, "empty_quant.gtf")
        out_a = os.path.join(td, "empty_abund.tsv")
        assert cli_main(["assemble", "--bam", empty_bam, "--ref", fa, "-e", "-G", merged, "-A", out_a, "-B", "-o", out_q, "-t", "2"]) == 0
        q_txs = weft.ref_graph._parse_gtf_transcripts(out_q)
        assert len(q_txs) == 2
        for t in q_txs:
            assert t.est_counts == 0.0 and t.fpkm == 0.0 and t.tpm == 0.0 and t.abundance == 0.0
        # StringTie no-arg -B writes t_data.ctab beside -o
        assert os.path.isfile(os.path.join(td, "t_data.ctab"))
        assert os.path.isfile(os.path.join(td, "e_data.ctab"))
        assert os.path.isfile(os.path.join(td, "i_data.ctab"))


def test_r2_estimate_only_extra_guide_chrom_with_out_fasta_no_oob():
    """-e -G with a guide chromosome absent from BAM @SQ + --out-fasta must extract exact chr2 sequence with zero OOB."""
    seq, genes = _make_genome_with_genes()
    rng2 = np.random.default_rng(999)
    seq2 = "".join(rng2.choice(["A", "C", "G", "T"], size=4000))
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "two_chr.fa")
        with open(fa, "w") as f:
            f.write(">chr1\n" + seq + "\n>chr2\n" + seq2 + "\n")
        pysam.faidx(fa)
        bam = os.path.join(td, "only_chr1.bam")
        _write_alignments(bam, seq, [(genes["plus_a"], "+", 40)], fmt="bam", with_xs=True)
        gtf = os.path.join(td, "multi_chr.gtf")
        with open(gtf, "w") as f:
            for s, e in genes["plus_a"]:
                f.write(f'chr1\tref\texon\t{s+1}\t{e}\t.\t+\t.\tgene_id "G1"; transcript_id "T1"; gene_name "GENE1";\n')
            f.write('chr2\tref\texon\t101\t300\t.\t+\t.\tgene_id "G2"; transcript_id "T2"; gene_name "GENE2";\n')
            f.write('chr3\tref\texon\t101\t200\t.\t+\t.\tgene_id "G3"; transcript_id "T3";\n')
        out_gtf = os.path.join(td, "out.gtf")
        out_fa = os.path.join(td, "out.fa")
        txs = assemble_reference(bam, out_gtf, ref_fasta=fa, guide_gtf=gtf, out_fasta=out_fa, estimate_only=True, threads=2)
        by_tid = {t.transcript_id: t for t in txs}
        assert set(by_tid) == {"T1", "T2", "T3"}
        seqs = {}
        cur = None
        for line in open(out_fa):
            if line.startswith(">"):
                cur = line[1:].split()[0]
                seqs[cur] = []
            elif cur:
                seqs[cur].append(line.strip())
        seqs = {k: "".join(v) for k, v in seqs.items()}
        assert seqs["T2"] == seq2[100:300]
        assert seqs["T3"] == "N" * 100


def test_r2_estimate_only_partial_guide_on_star_no_xs_bam_without_ref():
    """-e -G <partial.gtf> without --ref on a default STAR BAM (no XS) must NOT fail with NO_STRAND even when off-target reads outnumber target reads."""
    seq, genes = _make_genome_with_genes()
    with tempfile.TemporaryDirectory() as td:
        bam = os.path.join(td, "star_offtarget.bam")
        _write_alignments(
            bam, seq,
            [(genes["plus_a"], "+", 20), (genes["gene2"], "+", 80)],
            fmt="bam", with_xs=False,
        )
        gtf = os.path.join(td, "partial.gtf")
        with open(gtf, "w") as f:
            for s, e in genes["plus_a"]:
                f.write(f'chr1\tref\texon\t{s+1}\t{e}\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n')
        out_gtf = os.path.join(td, "e.gtf")
        txs = assemble_reference(bam, out_gtf, ref_fasta=None, guide_gtf=gtf, estimate_only=True, threads=2)
        assert len(txs) == 1 and txs[0].transcript_id == "T1" and txs[0].strand == "+" and txs[0].est_counts > 0


def test_r2_merge_manifest_missing_first_line_raises_and_gtf_gene_name_and_par_gene_abund():
    """weft merge raises FileNotFoundError if line 1 of mergelist.txt is missing, preserves GTF gene-line gene_name, and -A separates PAR genes by (chrom, strand, gene_id)."""
    from weft.merge import merge_transcripts

    with tempfile.TemporaryDirectory() as td:
        s1 = os.path.join(td, "s1.gtf")
        with open(s1, "w") as f:
            f.write('chr1\tref\tgene\t101\t600\t.\t+\t.\tgene_id "ENSG_G1"; gene_name "MYGENE";\n')
            f.write('chr1\tref\texon\t101\t300\t.\t+\t.\tgene_id "ENSG_G1"; transcript_id "ENST_1";\n')
            f.write('chr1\tref\texon\t451\t600\t.\t+\t.\tgene_id "ENSG_G1"; transcript_id "ENST_1";\n')

        bad_manifest = os.path.join(td, "mergelist.txt")
        with open(bad_manifest, "w") as f:
            f.write("does_not_exist_line1.gtf\n" + s1 + "\n")
        with pytest.raises(FileNotFoundError):
            merge_transcripts([bad_manifest], os.path.join(td, "bad_out.gtf"))

        merged_gtf = os.path.join(td, "merged.gtf")
        merge_transcripts([s1], merged_gtf)
        assert 'gene_name "MYGENE"' in open(merged_gtf).read()

        seq, genes = _make_genome_with_genes()
        bam = os.path.join(td, "par.bam")
        _write_alignments(bam, seq, [(genes["plus_a"], "+", 30)], fmt="bam", with_xs=True)
        par_gtf = os.path.join(td, "par.gtf")
        with open(par_gtf, "w") as f:
            for s, e in genes["plus_a"]:
                f.write(f'chr1\tref\texon\t{s+1}\t{e}\t.\t+\t.\tgene_id "PAR_G"; transcript_id "PAR_T1"; gene_name "SHOX";\n')
            f.write('chrY\tref\texon\t101\t400\t.\t+\t.\tgene_id "PAR_G"; transcript_id "PAR_TY"; gene_name "SHOX";\n')
        abund = os.path.join(td, "abund.tsv")
        assemble_reference(bam, os.path.join(td, "par_out.gtf"), guide_gtf=par_gtf, estimate_only=True, out_gene_abund=abund, threads=2)
        rows = [l.split("\t") for l in open(abund).read().splitlines()[1:] if l.strip()]
        assert len(rows) == 2 and {r[2] for r in rows} == {"chr1", "chrY"}
