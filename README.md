# WEFT

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/weft/blob/main/paper/WEFT.pdf)

WEFT (`weft-asm`) is a single transcriptome assembler that works without dataset-specific tuning across short reads, long reads, hybrid libraries, single-cell RNA-seq, multi-sample cohorts, and *de novo* assembly. One C++20/OpenMP engine handles reference-guided, annotation-guided (GTF or GFF3), reference-only quantification (`-e`), and reference-free assembly, streams BAM/CRAM/SAM directly with zero temporary BAM copies, and reads Panbiota `.pbx` single-cell files natively.

![WEFT benchmarks: reference-guided, annotation-guided, de novo, and speed/memory/DNA specificity](figures/weft_benchmarks.png)

_Benchmarks across 15 real human and mouse reference-guided and hybrid libraries (a), complete, thin, and sparse annotation guidance (b), *de novo* paired-end and long-read assembly (c), and runtime, memory, and specificity on human genomic DNA (d)._

## Highlights

- **Reference-guided and hybrid accuracy:** WEFT outperforms StringTie, Scallop2, and IsoQuant across all 15 human and mouse long-read, short-read, and hybrid datasets, reaching 18.15 exact intron-chain F1 on hybrid WTC11 paired-end plus PacBio reads.
- **Annotation-guided (`-G`) and cohort workflows (`merge`, `-e`, `-A`, `-B`):** WEFT reads both GTF and GFF3 annotations natively, merges per-sample assemblies into a non-redundant cohort transcriptome (`weft merge`), and quantifies reference transcripts (`-e`) with `FPKM`, `TPM`, `cov`, `est_counts`, gene abundance TSVs (`-A`), and Ballgown/`tximport` tables (`-B`).
- **Fast, low-memory *de novo* assembly:** Without a reference genome, WEFT beats rnaSPAdes and RNA-Bloom across real paired-end and long-read libraries, including 47.23 exact 1-to-1 F1 on *S. pombe* paired-end reads versus 37.07 for rnaSPAdes, while running about 3× to 4× faster in a fraction of the memory.
- **Zero false spliced transcripts on genomic DNA:** Across real human whole-genome short-read and long-read DNA controls, WEFT emits 0 false spliced transcripts with both true and decoy annotations, where StringTie emits up to 11,273.
- **Native CRAM/SAM streaming and single-cell `.pbx` support:** CRAM and SAM files stream directly through multi-threaded htslib with zero temporary `.bam` disk spill, UMI-tagged BAMs export sparse per-cell isoform matrices (`--umi --cell-matrix`), and local or remote `.pbx` files load with zero extra dependencies.

## Install

```bash
pip install weft-asm

# Optional protein annotation via PARALLAX
pip install "weft-asm[annotate]"
```

Building from source requires Python 3.10 or newer, a C++20 compiler, and `zlib` headers (`pip install .`).

## Quick start

```bash
# Reference-guided or hybrid assembly from BAM, CRAM, or SAM files (with optional GTF/GFF3 guide)
weft assemble --bam reads.cram --ref genome.fa -G annotation.gff3 -o transcripts.gtf
weft assemble --bam short_pe.bam long_ont.bam --ref genome.fa -o hybrid.gtf

# Multi-sample cohort merge and reference-only quantification (-e) for DESeq2 / edgeR / tximport
weft merge sample1.gtf sample2.gtf -G annotation.gtf -o merged.gtf
weft assemble --bam sample1.bam --ref genome.fa -e -G merged.gtf -A gene_abund.tsv -B ballgown/ -o sample1_quant.gtf

# Single-cell assembly with UMI deduplication and a per-cell isoform matrix
weft assemble --bam scrna.bam --ref genome.fa --umi --cell-matrix cells.tsv -o scrna.gtf

# De novo assembly from paired-end short reads or single-end long reads (PacBio/ONT)
weft assemble -1 R1.fq.gz -2 R2.fq.gz -o contigs.fa
weft assemble -1 reads.fq.gz -o contigs.fa

# Inspect, export, or summarize Panbiota .pbx single-cell files or URLs
weft pbx inspect sample.pbx
weft pbx to-tsv sample.pbx -o cells.tsv.gz
weft pbx pseudobulk sample.pbx --groupby cluster -o pseudobulk.tsv
```

```python
import weft

transcripts = weft.assemble_reference(
    ["short_pe.bam", "long_ont.bam"],
    "hybrid.gtf",
    ref_fasta="genome.fa",
    guide_gtf="annotation.gff3",
)
merged = weft.merge_transcripts(["s1.gtf", "s2.gtf"], "merged.gtf", guide_gtf="annotation.gtf")
result = weft.assemble_denovo("R1.fq.gz", "contigs.fa", r2_paths="R2.fq.gz")
dataset = weft.read_pbx("sample.pbx")
```

## Reproduce

Run `python3 benchmarks/reproduce.py --quick` for fast (< 60 s) self-contained workflow and 5-class negative-control verification, or `python3 benchmarks/reproduce.py --all --data-dir ./data` to download public open datasets and replicate the benchmark suite.

## How it works

WEFT measures sequencing errors, splice-site reliability, transcript ends, and unprocessed RNA supply directly from each library instead of asking you to pick coverage cutoffs or k-mer sizes. In reference-guided mode, it streams short, long, or hybrid BAM/CRAM/SAM alignments into bounded storage, infers splice-site strand from tags, canonical genome motifs, or annotations, separates real splice junctions from genomic deletions and alignment noise, scores each candidate isoform by split-sample replicability, and estimates isoform abundances jointly via accelerated EM. In *de novo* mode, paired-end short reads stream through a sharded k-mer graph that models intact fragments, while long reads route automatically to an open-syncmer layout and consensus engine.

## Limitations

- In *de novo* paired-end mode, WEFT emits more chimeric contigs than rnaSPAdes and RNA-Bloom on human libraries (panel c), deep libraries from compact genomes can emit extra contigs or suppress low-rate retained introns, and mate-bridged coverage gaps appear as explicit `N` runs.
- Reference-guided mode requires `--ref`, `-G`, `--stranded forward|reverse`, or alignment strand tags (`XS`/`ts`) on spliced alignments so spliced multi-exon transcripts always carry oriented `+`/`-` strands. With complete or over-annotated SIRV-Set 4 spike-in guides and coding-only PacBio guides, WEFT trails StringTie 3 or IsoQuant by about 1 point, and very sparse annotations on direct RNA reads can score slightly below unguided assembly.
- WEFT exposes no dataset-specific tuning flags, though fixed internal defaults remain in the code. For that reason, we describe WEFT as zero-tuning rather than strictly parameter-free.

## Citation and license

Full release notes, archived benchmark tables, and detailed limitations live in [CHANGELOG.md](CHANGELOG.md). An overview of the original design is available in [paper/WEFT.pdf](paper/WEFT.pdf).

```bibtex
@software{tarashansky2026weft,
  author = {Tarashansky, Alexander and {OpenEvidence}},
  title  = {WEFT: Unified Zero-Tuning De Novo and Reference-Guided Isoform Transcriptome Assembly},
  year   = {2026},
  url    = {https://github.com/openevidence/weft},
  note   = {Corresponding author: OpenEvidence}
}
```

See also [`CITATION.cff`](CITATION.cff). MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [`LICENSE`](LICENSE).
