"""Regression tests curing every hostile red-team Wave-2 P0 & P1 CLI/IO/wheel finding."""
from __future__ import annotations

import gzip
import os
import subprocess
import sys
import tempfile

import numpy as np
import pysam
import pytest

import weft
from weft.cli import main as cli_main
import importlib.util
from pathlib import Path as _Path


def _load_pbx_helpers():
    spec = importlib.util.spec_from_file_location("_weft_test_pbx_ingest", _Path(__file__).with_name("test_pbx_ingest.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._sample_matrix, mod.write_synthetic_pbx


def _make_mini_genome_and_bam(td: str, chrom: str = "chr1", chrom_len: int = 8000):
    rng = np.random.default_rng(2026)
    seq = list("".join(rng.choice(["A", "C", "G", "T"], size=chrom_len)))
    exons = [(500, 750), (1400, 1650), (2300, 2600)]
    for (_, e1), (s2, _) in zip(exons, exons[1:]):
        seq[e1:e1 + 2] = list("GT")
        seq[s2 - 2:s2] = list("AG")
    seq_s = "".join(seq)
    fa = os.path.join(td, "ref.fa")
    with open(fa, "w") as f:
        f.write(f">{chrom}\n")
        for i in range(0, len(seq_s), 80):
            f.write(seq_s[i:i + 80] + "\n")
    pysam.faidx(fa)

    bam = os.path.join(td, "reads.bam")
    hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": chrom, "LN": chrom_len}]}
    with pysam.AlignmentFile(bam, "wb", header=hdr) as out:
        for i in range(50):
            off = i % 10
            ex = [(exons[0][0] + off, exons[0][1]), exons[1], (exons[2][0], exons[2][1] - off)]
            qseq = "".join(seq_s[s:e] for s, e in ex)
            cigar = [(0, ex[0][1] - ex[0][0]), (3, ex[1][0] - ex[0][1]), (0, ex[1][1] - ex[1][0]), (3, ex[2][0] - ex[1][1]), (0, ex[2][1] - ex[2][0])]
            a = pysam.AlignedSegment()
            a.query_name = f"r{i}"
            a.query_sequence = qseq
            a.query_qualities = pysam.qualitystring_to_array("I" * len(qseq))
            a.flag = 0
            a.reference_id = 0
            a.reference_start = ex[0][0]
            a.mapping_quality = 60
            a.cigar = cigar
            a.set_tag("XS", "+")
            a.set_tag("NM", 0)
            a.set_tag("CB", f"CELL{i % 3}")
            a.set_tag("UB", f"ACGTACGT{'ACGT'[i % 4]}{'TGCA'[(i // 4) % 4]}")
            out.write(a)
    return seq_s, exons, fa, bam


def test_p0_gz_outputs_are_genuine_gzip_across_ref_denovo_and_pbx():
    """All .gtf.gz, .fa.gz, --cell-matrix .tsv.gz, -A .tsv.gz, and pbx pseudobulk .tsv.gz emit genuine 1f 8b gzip."""
    with tempfile.TemporaryDirectory() as td:
        seq, _, fa, bam = _make_mini_genome_and_bam(td)
        gtf_gz = os.path.join(td, "out.gtf.gz")
        fa_gz = os.path.join(td, "out.fa.gz")
        ab_gz = os.path.join(td, "abund.tsv.gz")
        cm_gz = os.path.join(td, "cells.tsv.gz")

        rc = cli_main([
            "assemble", "--bam", bam, "--ref", fa, "--umi",
            "-o", gtf_gz, "--out-fasta", fa_gz, "-A", ab_gz, "--cell-matrix", cm_gz, "-t", "2",
        ])
        assert rc == 0
        for p in (gtf_gz, fa_gz, ab_gz, cm_gz):
            with open(p, "rb") as fh:
                assert fh.read(2) == b"\x1f\x8b", f"{p} is not genuine gzip!"
            txt = gzip.open(p, "rt", encoding="utf-8").read()
            assert len(txt) > 0, f"{p} decompressed empty!"
        assert "\ttranscript\t" in gzip.open(gtf_gz, "rt").read()
        assert gzip.open(fa_gz, "rt").read().startswith(">")
        assert gzip.open(ab_gz, "rt").read().startswith("Gene ID\t")
        assert gzip.open(cm_gz, "rt").read().startswith("cell_barcode\t")

        # De novo PE .fa.gz
        rng = np.random.default_rng(7)
        tx = "".join(rng.choice(["A", "C", "G", "T"], size=600))
        r1 = os.path.join(td, "R1.fq")
        r2 = os.path.join(td, "R2.fq")
        with open(r1, "w") as f1, open(r2, "w") as f2:
            for i in range(120):
                st = (i * 3) % (len(tx) - 180)
                frag = tx[st:st + 180]
                rc_frag = frag.translate(str.maketrans("ACGT", "TGCA"))[::-1]
                f1.write(f"@p{i}\n{frag[:100]}\n+\n{'I'*100}\n")
                f2.write(f"@p{i}\n{rc_frag[:100]}\n+\n{'I'*100}\n")
        dn_pe_gz = os.path.join(td, "dn_pe.fa.gz")
        assert cli_main(["assemble", "-1", r1, "-2", r2, "-o", dn_pe_gz, "-t", "2"]) == 0
        assert open(dn_pe_gz, "rb").read(2) == b"\x1f\x8b"
        assert ">" in gzip.open(dn_pe_gz, "rt").read()

        # De novo SE/LR .fa.gz
        lr_fq = os.path.join(td, "lr.fq")
        with open(lr_fq, "w") as f:
            for i in range(25):
                f.write(f"@lr{i}\n{tx}\n+\n{'I'*len(tx)}\n")
        dn_lr_gz = os.path.join(td, "dn_lr.fa.gz")
        assert cli_main(["assemble", "-1", lr_fq, "-o", dn_lr_gz, "-t", "2"]) == 0
        assert open(dn_lr_gz, "rb").read(2) == b"\x1f\x8b"
        assert ">" in gzip.open(dn_lr_gz, "rt").read()

        # pbx pseudobulk .tsv.gz (plus -o - stdout!)
        from pathlib import Path
        pbx_path = Path(td) / "mini.pbx"
        _sample_matrix, write_synthetic_pbx = _load_pbx_helpers()
        write_synthetic_pbx(str(pbx_path), *_sample_matrix())
        pb_gz = os.path.join(td, "pb.tsv.gz")
        assert cli_main(["pbx", "pseudobulk", str(pbx_path), "-o", pb_gz]) == 0
        assert open(pb_gz, "rb").read(2) == b"\x1f\x8b"
        assert gzip.open(pb_gz, "rt").read().startswith("group\tn_cells\t")


def test_p0_stdout_dash_never_creates_literal_dash_and_preflight_fails_fast():
    """`-o -` streams pure GTF/FASTA to stdout (logs to stderr, never creates `./-`), and missing output dirs fail fast."""
    with tempfile.TemporaryDirectory() as td:
        _, _, fa, bam = _make_mini_genome_and_bam(td)
        p = subprocess.run(
            [sys.executable, "-m", "weft.cli", "assemble", "--bam", bam, "--ref", fa, "-o", "-", "-t", "2"],
            cwd=td, capture_output=True, text=True,
        )
        assert p.returncode == 0, p.stderr
        assert not os.path.exists(os.path.join(td, "-")), "Literal ./- file was created!"
        assert "\ttranscript\t" in p.stdout
        assert "[WEFT]" not in p.stdout
        assert "[WEFT]" in p.stderr

        # Missing output directory fails fast with rc=2 (zero raw tracebacks)
        bad_out = os.path.join(td, "no_such_dir", "out.gtf")
        assert cli_main(["assemble", "--bam", bam, "--ref", fa, "-o", bad_out, "-t", "2"]) == 2
        assert cli_main(["assemble", "-1", fa, "-o", os.path.join(td, "no_such_dir", "out.fa"), "-t", "2"]) == 2

        # Conflicting CLI flags rejected cleanly with rc=2
        assert cli_main(["assemble", "--bam", bam, "-1", fa, "-o", os.path.join(td, "x.gtf")]) == 2
        assert cli_main(["assemble", "-1", fa, "-G", fa, "-o", os.path.join(td, "x.fa")]) == 2


def test_p0_streaming_seq_reader_rejects_corrupt_truncated_gz_and_garbage():
    """SE/LR de novo StreamingSeqReader catches truncated .fq.gz, mid-record truncated .fq, and garbage with non-zero rc=2."""
    with tempfile.TemporaryDirectory() as td:
        rng = np.random.default_rng(99)
        tx = "".join(rng.choice(["A", "C", "G", "T"], size=500))
        good_gz = os.path.join(td, "good.fq.gz")
        with gzip.open(good_gz, "wt") as f:
            for i in range(40):
                f.write(f"@r{i}\n{tx}\n+\n{'I'*len(tx)}\n")
        raw = open(good_gz, "rb").read()
        trunc_gz = os.path.join(td, "trunc.fq.gz")
        with open(trunc_gz, "wb") as f:
            f.write(raw[:len(raw) // 2])
        assert cli_main(["assemble", "-1", trunc_gz, "-o", os.path.join(td, "o1.fa"), "-t", "2"]) == 2

        trunc_plain = os.path.join(td, "trunc.fq")
        with open(trunc_plain, "w") as f:
            f.write(f"@r0\n{tx}\n+\n{'I'*len(tx)}\n@r1\n{tx}\n+\n")
        assert cli_main(["assemble", "-1", trunc_plain, "-o", os.path.join(td, "o2.fa"), "-t", "2"]) == 2

        garbage = os.path.join(td, "garbage.fq")
        with open(garbage, "w") as f:
            f.write("NOT A FASTQ\nHELLO WORLD\n")
        assert cli_main(["assemble", "-1", garbage, "-o", os.path.join(td, "o3.fa"), "-t", "2"]) == 2


def test_p0_cram_with_plain_gzipped_ref_fasta_and_clear_missing_ref_error():
    """CRAM + plain gzipped genome.fa.gz succeeds transparently, and CRAM without --ref raises a clear ValueError."""
    with tempfile.TemporaryDirectory() as td:
        seq, _, fa, bam = _make_mini_genome_and_bam(td)
        cram = os.path.join(td, "reads.cram")
        with pysam.AlignmentFile(bam, "rb") as src, pysam.AlignmentFile(cram, "wc", template=src, reference_filename=fa) as dst:
            for r in src:
                dst.write(r)
        fa_gz = os.path.join(td, "ref_only.fa.gz")
        with open(fa, "rb") as src, gzip.open(fa_gz, "wb") as dst:
            dst.write(src.read())
        os.remove(fa)
        if os.path.exists(fa + ".fai"):
            os.remove(fa + ".fai")

        out_gtf = os.path.join(td, "cram_gz.gtf")
        txs = weft.assemble_reference(cram, out_gtf, ref_fasta=fa_gz, threads=2)
        assert len(txs) == 1 and len(txs[0].exons) == 3

        old_rc = os.environ.get("REF_CACHE")
        old_rp = os.environ.get("REF_PATH")
        try:
            os.environ["REF_CACHE"] = os.path.join(td, "empty_cache")
            os.environ["REF_PATH"] = os.path.join(td, "empty_cache")
            with pytest.raises((ValueError, OSError)) as exc_info:
                weft.assemble_reference(cram, os.path.join(td, "noref.gtf"), ref_fasta=None, threads=2)
            assert "CRAM" in str(exc_info.value) or "reference" in str(exc_info.value).lower()
        finally:
            if old_rc is None: os.environ.pop("REF_CACHE", None)
            else: os.environ["REF_CACHE"] = old_rc
            if old_rp is None: os.environ.pop("REF_PATH", None)
            else: os.environ["REF_PATH"] = old_rp


def test_p1_sliced_prefix_fasta_and_unused_contig_sq_mismatch_succeed():
    """Sliced prefix FASTA (IsoQuant chr9.4M pattern) and unused-contig @SQ length mismatch across BAMs succeed cleanly."""
    with tempfile.TemporaryDirectory() as td:
        seq, _, _, bam1 = _make_mini_genome_and_bam(td, chrom="chr9", chrom_len=8000)
        prefix_fa = os.path.join(td, "chr9_prefix.fa")
        with open(prefix_fa, "w") as f:
            f.write(">chr9\n" + seq[:4000] + "\n")
        pysam.faidx(prefix_fa)
        bam_a = os.path.join(td, "a.bam")
        bam_b = os.path.join(td, "b.bam")
        hdr_a = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 1000}, {"SN": "chr9", "LN": 8000}]}
        hdr_b = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 2000}, {"SN": "chr9", "LN": 8000}]}
        with pysam.AlignmentFile(bam1, "rb") as src:
            recs = list(src)
        for p, hdr, sub in [(bam_a, hdr_a, recs[:25]), (bam_b, hdr_b, recs[25:])]:
            with pysam.AlignmentFile(p, "wb", header=hdr) as out:
                for r in sub:
                    nr = pysam.AlignedSegment(out.header)
                    nr.query_name = r.query_name
                    nr.query_sequence = r.query_sequence
                    nr.query_qualities = r.query_qualities
                    nr.flag = r.flag
                    nr.reference_id = 1
                    nr.reference_start = r.reference_start
                    nr.mapping_quality = r.mapping_quality
                    nr.cigar = r.cigar
                    nr.set_tag("XS", "+")
                    nr.set_tag("NM", 0)
                    out.write(nr)
        out_gtf = os.path.join(td, "sliced.gtf")
        txs = weft.assemble_reference([bam_a, bam_b], out_gtf, ref_fasta=prefix_fa, threads=2)
        assert len(txs) == 1 and len(txs[0].exons) == 3 and txs[0].chrom == "chr9"


def test_r2_short_fasta_never_silently_chops_terminal_exon():
    """A too-short --ref FASTA overlapping a 3-exon read must fail with a genome-length error, NEVER silently chop exon 3."""
    with tempfile.TemporaryDirectory() as td:
        seq, _, _, bam = _make_mini_genome_and_bam(td, chrom="chr1", chrom_len=8000)
        # Reads span 500..2600; provide a 2000 bp FASTA that truncates exon 3 (2300..2600)!
        short_fa = os.path.join(td, "short_2k.fa")
        with open(short_fa, "w") as f:
            f.write(">chr1\n" + seq[:2000] + "\n")
        pysam.faidx(short_fa)
        with pytest.raises(OSError) as excinfo:
            weft.assemble_reference(bam, os.path.join(td, "bad.gtf"), ref_fasta=short_fa, threads=2)
        msg = str(excinfo.value).lower()
        assert "chr1" in msg and "length" in msg, f"Expected genome-length error, got: {excinfo.value!r}"


def test_r2_pbx_to_tsv_stdout_dash_never_creates_literal_dash():
    """`weft pbx to-tsv sample.pbx -o -` streams TSV to stdout, logs to stderr, and never creates `./-`."""
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        pbx_path = Path(td) / "mini.pbx"
        _sample_matrix, write_synthetic_pbx = _load_pbx_helpers()
        write_synthetic_pbx(str(pbx_path), *_sample_matrix())
        p = subprocess.run(
            [sys.executable, "-m", "weft.cli", "pbx", "to-tsv", str(pbx_path), "-o", "-"],
            cwd=td, capture_output=True, text=True,
        )
        assert p.returncode == 0, p.stderr
        assert not os.path.exists(os.path.join(td, "-")), "Literal ./- file created!"
        assert p.stdout.startswith("cell_barcode\ttranscript_id\tgene_id\tcount\n")
        assert "[WEFT]" not in p.stdout
        assert "[WEFT]" in p.stderr
