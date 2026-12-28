"""Native UMI Consensus-Union Lift & Adaptive PCR Jackpot Defense for WEFT."""
from __future__ import annotations
from bisect import bisect_left
from operator import lt
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import math
import numpy as np

from .core import MEU, local_channel_mdl_branch_test


def _hamming1_neighbors(umi: str) -> List[str]:
    out = []
    for i, ch in enumerate(umi):
        for b in "ACGT":
            if b != ch:
                out.append(umi[:i] + b + umi[i + 1:])
    return out


def _paths_compatible(p1: Tuple[int, ...], p2: Tuple[int, ...]) -> bool:
    """Two DAG subpaths are compatible iff on their overlapping node-index span [lo, hi],
    they visit the exact same ordered sequence of nodes (no mutually exclusive alternative exons)."""
    if not p1 or not p2:
        return True
    lo = max(p1[0], p2[0])
    hi = min(p1[-1], p2[-1])
    if lo > hi:
        # Disjoint spans along the same molecule (e.g. R1 and R2 fragments from one UMI): compatible!
        return True
    s1 = tuple(x for x in p1 if lo <= x <= hi)
    s2 = tuple(x for x in p2 if lo <= x <= hi)
    return s1 == s2


def umi_consensus_union(
    raw_reads: List[dict],
    umi_len: int = 8,
    eps_umi: float = 0.005,
    phi_disp: float = 0.05,
) -> Tuple[List[MEU], dict]:
    """Collapse UMI-tagged PCR copies into Molecule Evidence Units (MEUs).

    1. Group raw reads by `(cell_id, umi)`.
    2. Merge a Hamming-1 satellite UMI `u_s` into a higher-count parent UMI `u_p` iff:
       (a) `u_s` fails local channel-MDL against `u_p` (`eps_eff = eps_umi`), AND
       (b) the consensus path of `u_s` is DAG-compatible with `u_p` (prevents chimeric merging
           of mutually exclusive exons!).
    3. Within each surviving UMI cluster, select the highest-weight mutually compatible path
       union (stitching overlapping compatible PCR fragments without fabricating illegal edges).
    4. Apply exact birthday-collision multiplicity correction `w = -ln(1 - f) / f`.
    """
    by_cell: Dict[int, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in raw_reads:
        by_cell[int(r.get("cell_id", 0))][str(r["umi"]).upper()].append(r)

    umi_space = float(4 ** min(umi_len, 12))
    meus: List[MEU] = []
    n_raw_umis = 0
    n_merged = 0
    n_final_mols = 0

    def _path_rank_key(path: Tuple[int, ...], count: int) -> Tuple[int, int, Tuple[int, ...]]:
        return (-count, -len(path), path)

    def _cluster_dominant_path(reads: List[dict]) -> Tuple[int, ...]:
        counts: Dict[Tuple[int, ...], int] = defaultdict(int)
        for r in reads:
            p = tuple(int(node) for node in r["path"])
            if p:
                counts[p] += 1
        if not counts:
            return ()
        return min(counts.items(), key=lambda kv: _path_rank_key(kv[0], kv[1]))[0]

    for cid, umap in by_cell.items():
        n_raw_umis += len(umap)
        umi_counts = {u: len(rs) for u, rs in umap.items()}
        umi_dom_path = {u: _cluster_dominant_path(rs) for u, rs in umap.items()}
        sorted_umis = sorted(umi_counts.keys(), key=lambda u: (-umi_counts[u], u))

        parent_of: Dict[str, str] = {}
        active_parents: Dict[str, List[dict]] = {}
        for u in sorted_umis:
            cu = umi_counts[u]
            pu = umi_dom_path[u]
            best_p = None
            best_cp = 0
            for nb in _hamming1_neighbors(u):
                if nb in active_parents:
                    cp = umi_counts[nb]
                    if cp > cu and cp > best_cp and _paths_compatible(pu, umi_dom_path[nb]):
                        is_real, _ = local_channel_mdl_branch_test(
                            c_minor=float(cu),
                            c_parent=float(cp + cu),
                            eps_eff=max(eps_umi, 1e-4),
                            phi_disp=phi_disp,
                            n_branches=3 * umi_len,
                            n_tests=max(len(umap), 1),
                        )
                        if not is_real:
                            best_p = nb
                            best_cp = cp
            if best_p is not None:
                parent_of[u] = best_p
                active_parents[best_p].extend(umap[u])
                n_merged += 1
            else:
                active_parents[u] = list(umap[u])

        M_obs = len(active_parents)
        n_final_mols += M_obs
        f_occ = min(M_obs / max(umi_space, 1.0), 0.99)
        w_mult = (-math.log(1.0 - f_occ) / f_occ) if f_occ > 1e-6 else 1.0

        for u, reads in active_parents.items():
            # Build a pairwise mutually compatible union anchored at dom_p using sorted
            # disjoint spans [iv_starts[k], iv_ends[k]] plus a shared successor map `succ`
            # and accepted node set `out_nodes`. Compatibility check and `succ` update are
            # O(|p| + log K) with no tuple rebuilds or per-interval rescans (list slice
            # insert on iv_starts/iv_ends remains O(K) C memmove in the worst case).
            by_path: Dict[Tuple[int, ...], List[dict]] = {}
            empty_reads: List[dict] = []
            for r in reads:
                p = tuple(int(node) for node in r["path"])
                if not p:
                    empty_reads.append(r)
                    continue
                if len(p) > 1 and not all(map(lt, p, p[1:])):
                    p = tuple(sorted(set(p)))
                bucket = by_path.get(p)
                if bucket is None:
                    by_path[p] = [r]
                else:
                    bucket.append(r)
            if not by_path:
                continue
            ordered = sorted(by_path.keys(), key=lambda pk: _path_rank_key(pk, len(by_path[pk])))
            iv_starts: List[int] = []
            iv_ends: List[int] = []
            out_nodes: set[int] = set()
            succ: Dict[int, int] = {}
            compat_reads: List[dict] = list(empty_reads)
            for p in ordered:
                p_lo, p_hi = p[0], p[-1]
                n_p = len(p)
                idx = bisect_left(iv_ends, p_lo)
                end_idx = idx
                compatible = True
                j = 0
                n_iv = len(iv_starts)
                while end_idx < n_iv and iv_starts[end_idx] <= p_hi:
                    iv_lo = iv_starts[end_idx]
                    iv_hi = iv_ends[end_idx]
                    ov_lo = p_lo if p_lo >= iv_lo else iv_lo
                    ov_hi = p_hi if p_hi <= iv_hi else iv_hi
                    while j < n_p and p[j] < ov_lo:
                        j += 1
                    if j >= n_p:
                        compatible = False
                        break
                    cur = p[j]
                    if iv_lo < ov_lo:
                        if cur != ov_lo or cur not in out_nodes:
                            compatible = False
                            break
                    elif cur != iv_lo:
                        compatible = False
                        break
                    while cur < ov_hi:
                        nxt = succ.get(cur)
                        j += 1
                        if nxt is None or nxt > ov_hi or j >= n_p or p[j] != nxt:
                            compatible = False
                            break
                        cur = nxt
                    if not compatible:
                        break
                    end_idx += 1
                if not compatible:
                    continue
                compat_reads.extend(by_path[p])
                out_nodes.update(p)
                for i in range(n_p - 1):
                    succ[p[i]] = p[i + 1]
                if idx == end_idx:
                    iv_starts.insert(idx, p_lo)
                    iv_ends.insert(idx, p_hi)
                else:
                    merged_lo = p_lo if p_lo < iv_starts[idx] else iv_starts[idx]
                    merged_hi = p_hi if p_hi > iv_ends[end_idx - 1] else iv_ends[end_idx - 1]
                    iv_starts[idx:end_idx] = [merged_lo]
                    iv_ends[idx:end_idx] = [merged_hi]
            stitched = tuple(sorted(out_nodes))
            n_copies = len(compat_reads)
            base_err = float(np.median([r.get("err_rate", 0.005) for r in compat_reads]))
            eff_err = max(1e-6, base_err ** min(n_copies, 3))
            meus.append(MEU(path=stitched, weight=w_mult, cell_id=cid, err_rate=eff_err))

    stats = {
        "n_raw_reads": len(raw_reads),
        "n_raw_umis": n_raw_umis,
        "n_merged_satellites": n_merged,
        "n_final_molecules": n_final_mols,
    }
    return meus, stats


def deduplicate_bulk_jackpots(meus: List[MEU]) -> List[MEU]:
    """Smooth, strictly monotone concave shrinkage for single-coordinate PCR duplicate spikes.

    Partitions coordinate-tagged MEUs into full-span source-to-sink paths and internal
    coordinate fragments. Full-span full-length paths are preserved strictly unshrunk so
    biological full-length reads sharing locus endpoints (even alongside fragmented reads or
    1-bp TSS/TES wobble) are never mistaken for PCR jackpots. For internal fragments with
    per-coordinate count c, computes the internal median multiplicity m_med and applies the
    strictly monotone concave map:
        w_eff(c) = c                      if c <= tau
        w_eff(c) = tau + ln(1 + c - tau)  if c > tau,   where tau = max(5 * m_med, 10.0).

    Properties:
    - Strictly monotone increasing for all c > 0 (zero non-monotone cliffs).
    - Preserves full-span full-length isoforms verbatim unconditionally.
    - Smoothly attenuates extreme single-coordinate PCR jackpot clones on internal fragments.
    """
    if not meus:
        return []

    coord_meus: List[MEU] = []
    pass_through: List[MEU] = []
    for m in meus:
        if m.start_bp == 0 and m.end_bp == 0:
            pass_through.append(m)
        else:
            coord_meus.append(m)

    if not coord_meus:
        return list(pass_through)

    # Infer locus-level source/sink nodes from all observed paths so full-length
    # start-to-end paths are never pooled against internal staggered fragments.
    has_pred: set = set()
    has_succ: set = set()
    for m in meus:
        for p in (m.path, m.mate_path):
            if p and len(p) >= 2:
                for u, v in zip(p, p[1:]):
                    has_succ.add(u)
                    has_pred.add(v)

    def _is_full_span(m: MEU) -> bool:
        if not m.path:
            return False
        first_node = m.path[0]
        last_node = m.mate_path[-1] if m.mate_path else m.path[-1]
        return (first_node not in has_pred) and (last_node not in has_succ)

    coord_totals: Dict[Tuple[Tuple[int, ...], Optional[Tuple[int, ...]], int, int, int], float] = defaultdict(float)
    coord_rep: Dict[Tuple[Tuple[int, ...], Optional[Tuple[int, ...]], int, int, int], MEU] = {}
    for m in coord_meus:
        key = (m.path, m.mate_path, m.start_bp, m.end_bp, m.cell_id)
        coord_totals[key] += m.weight
        if key not in coord_rep:
            coord_rep[key] = m

    full_keys = [k for k, rep in coord_rep.items() if _is_full_span(rep)]
    frag_keys = [k for k, rep in coord_rep.items() if not _is_full_span(rep)]

    # Full-span source-to-sink paths represent complete full-length molecules whose
    # canonical TSS/TES coordinates legitimately recur with small 1-2 bp end jitter;
    # keep them strictly unshrunk while coordinate-shrinking internal fragments.

    def _shrink_pool(keys: List[Tuple[Tuple[int, ...], Optional[Tuple[int, ...]], int, int, int]], do_shrink: bool) -> List[MEU]:
        if not keys:
            return []
        if not do_shrink:
            res = []
            for key in keys:
                rep = coord_rep[key]
                res.append(MEU(
                    path=rep.path, mate_path=rep.mate_path, weight=float(coord_totals[key]),
                    cell_id=rep.cell_id, start_bp=rep.start_bp, end_bp=rep.end_bp, err_rate=rep.err_rate,
                ))
            return res
        depths = sorted(coord_totals[k] for k in keys)
        med_d = float(depths[len(depths) // 2])
        tau = max(5.0 * med_d, 10.0)
        res = []
        for key in keys:
            c = coord_totals[key]
            w_eff = c if c <= tau else (tau + math.log1p(c - tau))
            rep = coord_rep[key]
            res.append(MEU(
                path=rep.path, mate_path=rep.mate_path, weight=float(w_eff),
                cell_id=rep.cell_id, start_bp=rep.start_bp, end_bp=rep.end_bp, err_rate=rep.err_rate,
            ))
        return res

    out: List[MEU] = list(pass_through)
    out.extend(_shrink_pool(full_keys, False))
    out.extend(_shrink_pool(frag_keys, True))
    return out
