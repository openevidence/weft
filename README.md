# WEFT

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

WEFT (`weft-asm`) is a single transcriptome assembler that works without dataset-specific tuning across short reads, long reads, hybrid libraries, single-cell RNA-seq, and *de novo* assembly. One C++20/OpenMP engine handles reference-guided, annotation-guided, and reference-free assembly, and it also reads Panbiota `.pbx` single-cell files natively.

![WEFT benchmarks: reference-guided, annotation-guided, de novo, and runtime/memory/DNA specificity](https://raw.githubusercontent.com/openevidence/weft/main/figures/weft_benchmarks.png)

_Benchmarks across 15 real human and mouse reference-guided and hybrid libraries (a), simulated and held-out annotation guidance (b), *de novo* paired-end and long-read assembly (c), and runtime, peak memory, and human genomic DNA specificity relative to rivals (d)._

## Highlights

- **Reference-guided and hybrid accuracy:** Across 15 real human and mouse long-read, short-read, and hybrid datasets scored against full GENCODE v46 / GRCm39 with no annotation guide, WEFT beats StringTie 3, Scallop2, and IsoQuant on all 15 libraries, reaching 18.15 exact intron-chain F1 on hybrid WTC11 paired-end plus PacBio reads.
- **Annotation-guided assembly (`-G`):** On simulated mouse long reads with 15% of isoforms held out, WEFT reaches up to 97.2% exact intron-chain F1 and maintains strong recall when guides are reduced to one isoform per gene or a single chromosome. Across six real human datasets with 30% of isoforms held out and scored on a strict multi-protocol truth set, WEFT averages 55.3% F1 versus 43.6% for StringTie 3 (see trade-offs below for full-GENCODE `-G`).
- **Fast, low-memory *de novo* assembly:** Without a reference genome, WEFT beats rnaSPAdes and RNA-Bloom on exact 1-to-1 isoform F1 across real paired-end and long-read libraries, including 46.60 F1 on *S. pombe* paired-end reads versus 37.07 for rnaSPAdes and 31.41 for RNA-Bloom, while running about 2.4× to 3.2× faster in 5× to 14× less memory.
- **Zero false spliced transcripts on genomic DNA:** Across splice-aligned real human whole-genome paired-end and Nanopore DNA controls, WEFT emits 0 false spliced transcripts with both true and decoy annotations, where StringTie 3 emits up to 11,273.
- **Single-cell matrices and Panbiota `.pbx` support:** WEFT writes per-cell isoform counts directly from UMI-tagged BAM files (`--umi --cell-matrix`), reads local or remote HTTP(S) `.pbx` files with no extra dependencies, and supports protein annotation through [PARALLAX](https://pypi.org/project/parallax-align/).

## Install

```bash
pip install weft-asm

# Optional protein annotation via PARALLAX
pip install "weft-asm[annotate]"
```

Building from source requires Python 3.10 or newer, a C++20 compiler, and `zlib` headers (`pip install .`).

## Quick start

```bash
# Reference-guided or hybrid assembly from one or more BAM/SAM/CRAM files
weft assemble --bam reads.bam --ref genome.fa -o transcripts.gtf
weft assemble --bam short_pe.bam long_ont.bam --ref genome.fa -o hybrid.gtf

# Reference-guided assembly with an optional GTF or GFF3 gene annotation (auto-gzips .gz outputs; -o - streams stdout)
weft assemble --bam reads.cram --ref genome.fa -G annotation.gff3 -o transcripts.gtf.gz

# Multi-sample cohort merge and reference-only quantification (-e) with gene abundance (-A) and Ballgown/tximport (-B)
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
    guide_gtf="annotation.gtf",
)
result = weft.assemble_denovo("R1.fq.gz", "contigs.fa", r2_paths="R2.fq.gz")
dataset = weft.read_pbx("sample.pbx")
```

To reproduce public validation benchmarks end to end on IsoQuant mouse chr9 and StringTie 3 human chr21 data, or run self-contained workflow and 5-class negative-control checks (< 60 s):

```bash
python3 benchmarks/reproduce_public.py
python3 benchmarks/reproduce.py --quick
```

## How it works

WEFT measures sequencing errors, splice-site reliability, transcript ends, and unprocessed RNA supply directly from each library instead of asking you to pick coverage cutoffs or k-mer sizes. In reference-guided mode, it reads short, long, or hybrid alignments into bounded temporary storage and separates real splice junctions from genomic deletions and alignment noise. It then scores each candidate isoform by how consistently it replicates across split samples, and estimates isoform abundances together. In *de novo* mode, paired-end short reads stream through a sharded k-mer graph that models intact fragments, while long reads route automatically to an open-syncmer layout and consensus engine. For UMI-tagged single-cell BAM files, WEFT removes sequencing errors within each cell, links distant splice choices across cells, and writes sparse per-cell isoform counts.

## Limitations and trade-offs

- **Full-GENCODE `-G` recall versus precision:** When run with a complete human GENCODE annotation and scored with standard `gffcompare -r gencode.gtf` on WTC11 (8 threads), WEFT `-G` trails StringTie 3 `-G` on recall, scoring 17.0–25.5 intron-chain F1 versus 18.8–36.1 (precision 86%–98% versus 75%–95% — higher on PE and PacBio, lower on ONT direct RNA; 1.01×–1.08× StringTie runtime and 0.66×–0.81× peak memory). Complete and over-annotated SIRV-Set 4 guides and coding-only PacBio guides also trail StringTie 3 or IsoQuant by about 1 point, and very sparse guides on direct RNA reads can score slightly below unguided assembly.
- **Unguided memory versus StringTie 3:** On WTC11 without an annotation guide (8 threads), WEFT uses 1.1×–4.4× more peak memory than StringTie 3 (249–429 MB versus 77–278 MB; geomean 2.2×) while running slightly faster (0.72×–1.01× runtime; 4.5× faster than IsoQuant at 0.66× memory on ONT direct RNA and 1.42× on PacBio). Across broader multi-species datasets, memory sits near parity with StringTie 3.
- ***De novo* chimeras, `N` gaps, and synthetic adapter repeats:** In *de novo* paired-end mode, WEFT emits more chimeric contigs than rnaSPAdes and RNA-Bloom on human libraries (panel c) and on some deep compact-genome libraries (such as *S. pombe* `SRR31637367`), mate-bridged coverage gaps appear as explicit `N` runs, and synthetic random inserts sharing identical 100-bp flanking adapters can emit false contigs (512 on our shared-adapter control).
- **Zero-tuning versus parameter-free:** Reference-guided mode works best with `--ref`. WEFT exposes no dataset-specific tuning flags, though fixed internal defaults remain in the code, so we describe it as zero-tuning rather than strictly parameter-free.

## Citation and license

Full release notes and archived benchmark tables live in [CHANGELOG.md](CHANGELOG.md).

```bibtex
@software{tarashansky2026weft,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {WEFT: Unified Zero-Tuning De Novo and Reference-Guided Isoform Transcriptome Assembly},
  year    = {2026},
  url     = {https://github.com/openevidence/weft},
  note    = {Corresponding author: OpenEvidence}
}
```

See also [`CITATION.cff`](CITATION.cff). MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [`LICENSE`](LICENSE).
