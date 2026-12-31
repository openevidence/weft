"""Multi-sample cohort transcriptome merger (`weft merge`, equivalent of `stringtie --merge`).

Zero-tuning, permutation-invariant consolidation of per-sample GTF/GFF3 assemblies (with optional
`-G` reference annotation) into a single non-redundant cohort GTF for unified `-e` re-quantification.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import gzip
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import unquote

from .ref_graph import AssembledTranscript

_GTF_ATTR_RE = re.compile(r'(\S+)\s+"([^"]*)"')


@dataclass
class _RawTranscript:
    chrom: str
    strand: str
    exons: Tuple[Tuple[int, int], ...]  # 1-based inclusive sorted non-overlapping
    from_guide: bool
    transcript_id: str = ""
    gene_id: str = ""
    gene_name: str = ""
    reference_id: str = ""
    ref_gene_id: str = ""

    @property
    def introns(self) -> Tuple[Tuple[int, int], ...]:
        return tuple((self.exons[i][1], self.exons[i + 1][0]) for i in range(len(self.exons) - 1))


def _open_text(path: str):
    with open(path, "rb") as probe:
        is_gz = probe.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if is_gz else open(path, "r", encoding="utf-8", errors="replace")


def _parse_gff3_attrs(col9: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for part in col9.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _merge_exons(exons: List[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    exons.sort()
    merged: List[Tuple[int, int]] = []
    for s, e in exons:
        if not merged or s > merged[-1][1] + 1:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
    return tuple(merged)


def _read_annotation(path: str, from_guide: bool) -> List[_RawTranscript]:
    """Read transcripts from a GTF or GFF3 file (plain or gzipped)."""
    gff_meta: Dict[str, Dict[str, str]] = {}
    gtf_tx_meta: Dict[str, Dict[str, str]] = {}
    gtf_gene_name: Dict[str, str] = {}
    tx_exons: Dict[Tuple[str, str, str], List[Tuple[int, int]]] = defaultdict(list)
    tx_info: Dict[Tuple[str, str, str], Dict[str, str]] = {}
    tx_is_gff3: Dict[Tuple[str, str, str], bool] = {}

    with _open_text(path) as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("#"):
                if line.startswith("##FASTA"):
                    break
                continue
            cols = line.split("\t")
            if len(cols) < 9:
                continue
            chrom, _, feat, s_str, e_str, _, strand, _, col9 = cols[:9]
            if strand not in ("+", "-"):
                continue

            if feat != "exon":
                gtf_attrs = dict(_GTF_ATTR_RE.findall(col9))
                if "transcript_id" in gtf_attrs:
                    if feat == "transcript":
                        gtf_tx_meta[gtf_attrs["transcript_id"]] = gtf_attrs
                elif feat == "gene" and "gene_id" in gtf_attrs:
                    gn = gtf_attrs.get("gene_name", "")
                    if gn:
                        gtf_gene_name.setdefault(gtf_attrs["gene_id"], gn)
                else:
                    ga = _parse_gff3_attrs(col9)
                    gid = unquote(ga.get("ID", ""))
                    if gid:
                        ga["_feat"] = feat
                        gff_meta[gid] = ga
                continue

            try:
                start = int(s_str)
                end = int(e_str)
            except ValueError:
                continue
            if start < 1 or end < start:
                continue

            gtf_attrs = dict(_GTF_ATTR_RE.findall(col9))
            tid = gtf_attrs.get("transcript_id", "")
            if tid:
                key = (chrom, strand, tid)
                tx_exons[key].append((start, end))
                if key not in tx_info:
                    tx_info[key] = gtf_attrs
                    tx_is_gff3[key] = False
                continue

            ga = _parse_gff3_attrs(col9)
            raw_parents = ga.get("Parent", "")
            parents = [unquote(p.strip()) for p in raw_parents.split(",") if p.strip()]
            if not parents and ga.get("transcript_id"):
                parents = [unquote(ga["transcript_id"])]
            for pid in parents:
                key = (chrom, strand, pid)
                tx_exons[key].append((start, end))
                if key not in tx_info:
                    tx_info[key] = ga
                    tx_is_gff3[key] = True

    out: List[_RawTranscript] = []
    for key, ex_list in tx_exons.items():
        chrom, strand, key_id = key
        exons = _merge_exons(ex_list)
        if not exons:
            continue
        info = tx_info[key]
        if not tx_is_gff3[key]:
            tm = gtf_tx_meta.get(key_id, {})
            tid = key_id
            gid = info.get("gene_id") or tm.get("gene_id", "")
            gname = (
                info.get("gene_name")
                or tm.get("gene_name")
                or info.get("ref_gene_name")
                or tm.get("ref_gene_name")
                or gtf_gene_name.get(gid, "")
            )
            ref_id = info.get("reference_id") or tm.get("reference_id", "")
            ref_gid = info.get("ref_gene_id") or tm.get("ref_gene_id", "")
        else:
            pm = gff_meta.get(key_id, {})
            raw_gp = pm.get("Parent", "")
            gp_id = unquote(raw_gp.split(",")[0].strip()) if raw_gp else ""
            gm = gff_meta.get(gp_id, {}) if gp_id else {}
            tid = unquote(info.get("transcript_id") or pm.get("transcript_id", "")) or key_id
            gid = (
                unquote(info.get("gene_id") or pm.get("gene_id") or gm.get("gene_id", ""))
                or gp_id
                or (key_id if pm.get("_feat") in ("gene", "pseudogene") else "")
                or tid
            )
            gname = unquote(
                info.get("gene_name")
                or info.get("gene")
                or pm.get("gene_name")
                or pm.get("gene")
                or gm.get("gene_name")
                or gm.get("gene")
                or gm.get("Name")
                or (pm.get("Name", "") if "gene" in pm.get("_feat", "") else "")
            )
            ref_id = unquote(info.get("reference_id") or pm.get("reference_id", ""))
            ref_gid = unquote(info.get("ref_gene_id") or pm.get("ref_gene_id", ""))

        if from_guide:
            ref_id = ref_id or tid
            ref_gid = ref_gid or gid
        out.append(
            _RawTranscript(
                chrom=chrom,
                strand=strand,
                exons=exons,
                from_guide=from_guide,
                transcript_id=tid,
                gene_id=gid,
                gene_name=gname,
                reference_id=ref_id,
                ref_gene_id=ref_gid,
            )
        )
    return out


def _expand_input_paths(inputs: Sequence[str]) -> List[str]:
    """Expand per-sample GTF/GFF3 paths, supporting StringTie-style mergelist text manifests."""
    expanded: List[str] = []
    for p in inputs:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Input GTF/GFF3 or manifest file not found: {p}")
        is_manifest = False
        first_nonempty = ""
        with open(p, "rb") as probe:
            is_gz = probe.read(2) == b"\x1f\x8b"
        if not is_gz:
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    s = raw.strip()
                    if s and not s.startswith("#"):
                        first_nonempty = s
                        break
            # Valid GTF/GFF3 records always have 9 tab-separated columns; a non-gzipped text file whose
            # first non-comment line contains no tab is a path manifest (fail loudly if any entry is missing!).
            if first_nonempty and "\t" not in first_nonempty:
                is_manifest = True
        if is_manifest:
            base_dir = os.path.dirname(os.path.abspath(p))
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    s = raw.strip()
                    if not s or s.startswith("#"):
                        continue
                    item = s if (os.path.isabs(s) or os.path.exists(s)) else os.path.join(base_dir, s)
                    if not os.path.exists(item):
                        raise FileNotFoundError(f"GTF/GFF3 listed in manifest {p} not found: {s}")
                    expanded.append(item)
        else:
            expanded.append(p)
    return expanded


def _is_strict_subchain_contained(sub: _RawTranscript, sup: _RawTranscript) -> bool:
    """True iff `sub`'s intron chain is a strict contiguous sub-chain of `sup` and its terminal exons lie within `sup`."""
    c_sub = sub.introns
    c_sup = sup.introns
    k = len(c_sub)
    m = len(c_sup)
    if k == 0 or k >= m:
        return False
    first_in = c_sub[0]
    for j in range(m - k + 1):
        if c_sup[j] == first_in and c_sup[j : j + k] == c_sub:
            if sub.exons[0][0] >= sup.exons[j][0] and sub.exons[-1][1] <= sup.exons[j + k][1]:
                return True
    return False


def merge_transcripts(
    gtf_paths: Union[str, Sequence[str]],
    out_gtf: str,
    guide_gtf: Optional[str] = None,
    label: str = "WEFT",
) -> List[AssembledTranscript]:
    """Merge per-sample GTF/GFF3 assemblies (and optional `-G` guide) into one non-redundant cohort GTF.

    Parameters
    ----------
    gtf_paths : str or sequence of str
        One or more per-sample GTF/GFF3 files (plain or `.gz`), or a text manifest listing one path per line.
    out_gtf : str
        Destination path for the merged cohort GTF (auto-gzipped if ending with `.gz`).
    guide_gtf : str, optional
        Optional reference annotation (GTF or GFF3, plain or `.gz`) whose isoforms are preserved and used to
        annotate merged transcripts (`reference_id`, `ref_gene_id`, `gene_name`).
    label : str
        Prefix for merged `gene_id` / `transcript_id` identifiers (default `"WEFT"`, e.g. `WEFT.1`, `WEFT.1.1`).
    """
    raw_inputs = [gtf_paths] if isinstance(gtf_paths, str) else list(gtf_paths)
    if not raw_inputs:
        raise ValueError("At least one input GTF/GFF3 file is required for `weft merge`.")
    inputs = _expand_input_paths(raw_inputs)
    if guide_gtf is not None and not os.path.exists(guide_gtf):
        raise FileNotFoundError(f"Guide annotation file not found: {guide_gtf}")
    if not label:
        label = "WEFT"

    by_cs: Dict[Tuple[str, str], List[_RawTranscript]] = defaultdict(list)
    if guide_gtf is not None:
        for tx in _read_annotation(guide_gtf, from_guide=True):
            by_cs[(tx.chrom, tx.strand)].append(tx)
    for p in inputs:
        for tx in _read_annotation(p, from_guide=False):
            by_cs[(tx.chrom, tx.strand)].append(tx)

    # Deduplicate and consolidate per (chrom, strand) in a strictly permutation-invariant manner
    kept_by_cs: Dict[Tuple[str, str], List[_RawTranscript]] = {}
    for cs, txs in by_cs.items():
        multi_by_chain: Dict[Tuple[Tuple[int, int], ...], List[_RawTranscript]] = defaultdict(list)
        single_guide: List[_RawTranscript] = []
        single_novel: List[_RawTranscript] = []
        for tx in txs:
            if len(tx.exons) > 1:
                multi_by_chain[tx.introns].append(tx)
            elif tx.from_guide:
                single_guide.append(tx)
            else:
                single_novel.append(tx)

        # 1. Consolidate identical intron chains (guide exact structure preserved; novel uses outer-span union)
        multi_reps: List[_RawTranscript] = []
        for chain, group in multi_by_chain.items():
            guides = [t for t in group if t.from_guide]
            if guides:
                # Preserve every distinct guide transcript deterministically (if multiple guides share introns, pick canonical)
                guides.sort(key=lambda t: (t.transcript_id, t.exons))
                # Keep the canonical representative guide transcript for this intron chain (1-to-1 non-redundant)
                g0 = guides[0]
                multi_reps.append(g0)
            else:
                first_start = min(t.exons[0][0] for t in group)
                last_end = max(t.exons[-1][1] for t in group)
                template = min(group, key=lambda t: t.exons)
                ex = list(template.exons)
                ex[0] = (first_start, ex[0][1])
                ex[-1] = (ex[-1][0], last_end)
                ref_ids = sorted({t.reference_id for t in group if t.reference_id})
                ref_gids = sorted({t.ref_gene_id for t in group if t.ref_gene_id})
                gnames = sorted({t.gene_name for t in group if t.gene_name})
                multi_reps.append(
                    _RawTranscript(
                        chrom=cs[0],
                        strand=cs[1],
                        exons=tuple(ex),
                        from_guide=False,
                        reference_id=ref_ids[0] if len(ref_ids) == 1 else "",
                        ref_gene_id=ref_gids[0] if len(ref_gids) == 1 else "",
                        gene_name=gnames[0] if len(gnames) == 1 else "",
                    )
                )

        # 2. Collapse redundant partial assembled sub-chain fragments completely contained in longer isoforms
        by_first_intron: Dict[Tuple[int, int], List[_RawTranscript]] = defaultdict(list)
        for rep in multi_reps:
            for intr in rep.introns:
                by_first_intron[intr].append(rep)

        kept_multi: List[_RawTranscript] = []
        for rep in multi_reps:
            if not rep.from_guide:
                cands = by_first_intron.get(rep.introns[0], ())
                if any(_is_strict_subchain_contained(rep, sup) for sup in cands):
                    continue
            kept_multi.append(rep)

        # 3. Single-exon transcripts: preserve guide single-exons, drop assembled fragments inside multi-exon exons,
        #    and merge overlapping standalone assembled single-exon calls
        single_guide_by_span: Dict[Tuple[int, int], _RawTranscript] = {}
        for t in sorted(single_guide, key=lambda x: (x.exons[0], x.transcript_id)):
            single_guide_by_span.setdefault(t.exons[0], t)
        kept_single: List[_RawTranscript] = list(single_guide_by_span.values())

        covering_exons: List[Tuple[int, int]] = []
        for t in kept_multi:
            covering_exons.extend(t.exons)
        for t in kept_single:
            covering_exons.extend(t.exons)
        covering_exons.sort()
        # Sweep-merge covering exons to check containment in O(log N)
        merged_cov: List[Tuple[int, int]] = []
        for s, e in covering_exons:
            if not merged_cov or s > merged_cov[-1][1]:
                merged_cov.append((s, e))
            else:
                merged_cov[-1] = (merged_cov[-1][0], max(merged_cov[-1][1], e))

        def _contained(span: Tuple[int, int]) -> bool:
            lo, hi = 0, len(merged_cov)
            while lo < hi:
                mid = (lo + hi) // 2
                if merged_cov[mid][1] < span[0]:
                    lo = mid + 1
                else:
                    hi = mid
            return lo < len(merged_cov) and merged_cov[lo][0] <= span[0] and span[1] <= merged_cov[lo][1]

        standalone_novel = sorted((t.exons[0] for t in single_novel if not _contained(t.exons[0])))
        for s, e in standalone_novel:
            if not kept_single or kept_single[-1].from_guide or s > kept_single[-1].exons[0][1]:
                kept_single.append(
                    _RawTranscript(chrom=cs[0], strand=cs[1], exons=((s, e),), from_guide=False)
                )
            else:
                prev = kept_single[-1].exons[0]
                kept_single[-1] = _RawTranscript(
                    chrom=cs[0], strand=cs[1], exons=((prev[0], max(prev[1], e)),), from_guide=False
                )

        kept_by_cs[cs] = kept_multi + kept_single

    # 4. Exon-overlap connected components -> canonical gene clusters sorted by (chrom, start, end, strand)
    clusters: List[Tuple[str, int, int, str, List[_RawTranscript]]] = []
    for (chrom, strand), txs in kept_by_cs.items():
        if not txs:
            continue
        parent = list(range(len(txs)))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ex_events: List[Tuple[int, int, int]] = []
        for idx, t in enumerate(txs):
            for s, e in t.exons:
                ex_events.append((s, e, idx))
        ex_events.sort()
        cur_end = -1
        cur_idx = -1
        for s, e, idx in ex_events:
            if cur_idx >= 0 and s <= cur_end:
                ra, rb = _find(idx), _find(cur_idx)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            if e > cur_end:
                cur_end = e
                cur_idx = idx

        groups: Dict[int, List[_RawTranscript]] = defaultdict(list)
        for idx, t in enumerate(txs):
            groups[_find(idx)].append(t)
        for grp in groups.values():
            grp.sort(key=lambda t: (t.exons[0][0], t.exons[-1][1], t.exons, t.reference_id))
            lo = min(t.exons[0][0] for t in grp)
            hi = max(t.exons[-1][1] for t in grp)
            clusters.append((chrom, lo, hi, strand, grp))

    clusters.sort(key=lambda c: (c[0], c[1], c[2], c[3]))

    # 5. Write merged GTF and return AssembledTranscript list
    import sys as _sys
    from contextlib import nullcontext
    if out_gtf != "-":
        if os.path.isdir(out_gtf):
            raise IsADirectoryError(f"Output GTF path is an existing directory: {out_gtf}")
        out_dir = os.path.dirname(os.path.abspath(out_gtf))
        if not os.path.exists(out_dir):
            raise FileNotFoundError(f"Output directory for merged GTF does not exist: {out_dir}")
        if not os.path.isdir(out_dir):
            raise NotADirectoryError(f"Output parent for merged GTF is not a directory: {out_dir}")
        if not os.access(out_dir, os.W_OK | os.X_OK):
            raise PermissionError(f"Output directory for merged GTF is not writable: {out_dir}")
    results: List[AssembledTranscript] = []
    from . import __version__
    cm = (
        nullcontext(_sys.stdout)
        if out_gtf == "-"
        else (
            gzip.open(out_gtf, "wt", encoding="utf-8")
            if out_gtf.endswith(".gz")
            else open(out_gtf, "w", encoding="utf-8")
        )
    )
    with cm as fh:
        fh.write(f"# WEFT v{__version__} merged cohort transcriptome\n")
        for g_idx, (chrom, _, _, strand, grp) in enumerate(clusters, 1):
            gid = f"{label}.{g_idx}"
            # If the locus has a unique reference gene_id / gene_name from -G, propagate to novel isoforms in the same locus
            locus_rgids = sorted({t.ref_gene_id for t in grp if t.ref_gene_id})
            locus_gnames = sorted({t.gene_name for t in grp if t.gene_name})
            shared_rgid = locus_rgids[0] if len(locus_rgids) == 1 else ""
            shared_gname = locus_gnames[0] if len(locus_gnames) == 1 else ""

            for t_idx, tx in enumerate(grp, 1):
                tid = f"{gid}.{t_idx}"
                ref_id = tx.reference_id
                ref_gid = tx.ref_gene_id or shared_rgid
                gname = tx.gene_name or shared_gname
                attrs = f'gene_id "{gid}"; transcript_id "{tid}";'
                if gname:
                    attrs += f' gene_name "{gname}"; ref_gene_name "{gname}";'
                if ref_id:
                    attrs += f' reference_id "{ref_id}";'
                if ref_gid:
                    attrs += f' ref_gene_id "{ref_gid}";'
                fh.write(
                    f"{chrom}\tweft\ttranscript\t{tx.exons[0][0]}\t{tx.exons[-1][1]}\t1000\t{strand}\t.\t{attrs}\n"
                )
                for ex_num, (es, ee) in enumerate(tx.exons, 1):
                    fh.write(
                        f'{chrom}\tweft\texon\t{es}\t{ee}\t1000\t{strand}\t.\tgene_id "{gid}"; transcript_id "{tid}"; exon_number "{ex_num}";\n'
                    )
                results.append(
                    AssembledTranscript(
                        transcript_id=tid,
                        gene_id=gid,
                        chrom=chrom,
                        strand=strand,
                        exons=list(tx.exons),
                        abundance=0.0,
                        tpm=0.0,
                        delta_mdl=0.0,
                        phasing_certified=True,
                        n_unphased_bridges=0,
                        reference_id=ref_id,
                        ref_gene_id=ref_gid,
                        gene_name=gname,
                    )
                )
    return results
