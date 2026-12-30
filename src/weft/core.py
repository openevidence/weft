"""WEFT Unified Mathematical Core (C++20/OpenMP native engine + exact Python reference)."""
from __future__ import annotations
from collections import defaultdict
import ctypes
from dataclasses import dataclass, field
import glob
import math
import os
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np


@dataclass
class MEU:
    """Molecule Evidence Unit: a deduplicated molecule's phased subpath on a locus DAG."""
    path: Tuple[int, ...]
    mate_path: Optional[Tuple[int, ...]] = None
    weight: float = 1.0
    cell_id: int = 0
    start_bp: int = 0
    end_bp: int = 0
    err_rate: float = 0.005


@dataclass
class SegmentDAG:
    """Unified oriented segment DAG produced by either reference-guided or de novo front-ends."""
    n_nodes: int
    lengths: np.ndarray
    edges: Dict[int, List[int]]
    in_edges: Dict[int, List[int]]
    start_nodes: Set[int]
    end_nodes: Set[int]
    node_counts: Optional[np.ndarray] = None
    locus_len_bp: float = 1000.0
    n_loci_genome: int = 1
    bg_density_per_bp: float = 0.0
    eps_hat: float = 0.005
    phi_disp: float = 0.05
    alpha_fwer: float = 0.01
    k_overlap: int = 0
    node_seqs: Optional[List[str]] = None

    def path_branch_bits(self, path: Tuple[int, ...]) -> float:
        if not path:
            return 0.0
        bits = math.log(max(len(self.start_nodes), 1))
        for i in range(len(path) - 1):
            u = path[i]
            deg = len(self.edges.get(u, [])) + (1 if u in self.end_nodes else 0)
            bits += math.log(max(deg, 1))
        last = path[-1]
        if last in self.end_nodes:
            deg = len(self.edges.get(last, [])) + 1
            bits += math.log(max(deg, 1))
        return bits

    def set_struct_bits(self, paths: List[Tuple[int, ...]]) -> float:
        if not paths:
            return 0.0
        lb = math.log(max(self.locus_len_bp, 100.0))
        uniq_br: Set[Tuple[int, int]] = set()
        bits = 0.0
        for p in paths:
            bits += self.path_branch_bits(p) + lb
            n_br = 0
            for i in range(len(p) - 1):
                u, v = p[i], p[i + 1]
                if len(self.edges.get(u, [])) > 1 or len(self.in_edges.get(v, [])) > 1:
                    uniq_br.add((u, v))
                    n_br += 1
            bits += 0.5 * n_br * lb
        return bits + len(uniq_br) * lb


@dataclass
class LocusSolution:
    paths: List[Tuple[int, ...]]
    abundances: List[float]
    unphased_bridges: List[int] = field(default_factory=list)
    phased_blocks: List[Tuple[int, ...]] = field(default_factory=list)
    delta_mdl: float = 0.0
    gamma_3p: float = 0.0
    theta0: float = 0.0
    cross_cell_phased: bool = False


# ---------------------------------------------------------------------------
# Input Validation & Canonical Topological Ordering
# ---------------------------------------------------------------------------
def _validate_and_toposort(
    dag: SegmentDAG,
    meus: Sequence[MEU],
) -> Tuple[SegmentDAG, List[MEU], List[int]]:
    """Validate all DAG/MEU indices and weights, verify acyclicity, and canonically
    topologically order nodes so u < v for every directed edge (u -> v).
    Returns (sorted_dag, remapped_meus, new_to_old_node_id)."""
    n = int(dag.n_nodes)
    if n <= 0:
        raise ValueError(f"SegmentDAG.n_nodes must be >= 1, got {n}")
    lengths = np.asarray(dag.lengths, dtype=np.float64)
    if lengths.ndim != 1 or len(lengths) != n:
        raise ValueError(f"SegmentDAG.lengths must have shape ({n},), got {lengths.shape}")
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("All SegmentDAG.lengths must be finite and strictly positive.")

    adj: Dict[int, List[int]] = {i: [] for i in range(n)}
    in_deg = [0] * n
    seen_e: Set[Tuple[int, int]] = set()
    for u, vs in dag.edges.items():
        if not (0 <= u < n):
            raise ValueError(f"Edge source node {u} out of bounds [0, {n})")
        for v in vs:
            if not (0 <= v < n):
                raise ValueError(f"Edge target node {v} out of bounds [0, {n})")
            if u == v:
                raise ValueError(f"Self-loop ({u} -> {v}) is not allowed in a DAG.")
            if (u, v) not in seen_e:
                seen_e.add((u, v))
                adj[u].append(v)
                in_deg[v] += 1
    for u in range(n):
        adj[u].sort()

    for s in dag.start_nodes:
        if not (0 <= s < n):
            raise ValueError(f"start_node {s} out of bounds [0, {n})")
    for e in dag.end_nodes:
        if not (0 <= e < n):
            raise ValueError(f"end_node {e} out of bounds [0, {n})")

    for idx, m in enumerate(meus):
        if not m.path:
            raise ValueError(f"MEU[{idx}] has empty path.")
        if not math.isfinite(m.weight) or m.weight < 0.0:
            raise ValueError(f"MEU[{idx}] has invalid weight {m.weight}.")
        for v in m.path:
            if not (0 <= v < n):
                raise ValueError(f"MEU[{idx}].path contains out-of-bounds node {v} (n_nodes={n})")
        if m.mate_path is not None:
            for v in m.mate_path:
                if not (0 <= v < n):
                    raise ValueError(f"MEU[{idx}].mate_path contains out-of-bounds node {v} (n_nodes={n})")

    # Check if already topologically ordered (fast path!)
    already_topo = all(u < v for u, v in seen_e)
    if already_topo:
        return dag, list(meus), list(range(n))

    # Deterministic Kahn topological sort (min-heap via sorted queue to preserve tie order)
    import heapq
    heap = [i for i in range(n) if in_deg[i] == 0]
    heapq.heapify(heap)
    order: List[int] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                heapq.heappush(heap, v)
    if len(order) != n:
        raise ValueError("SegmentDAG contains a directed cycle; expected a DAG.")

    old_to_new = {old: new for new, old in enumerate(order)}
    new_lengths = np.array([lengths[old] for old in order], dtype=np.float64)
    new_edges: Dict[int, List[int]] = {i: [] for i in range(n)}
    new_in: Dict[int, List[int]] = {i: [] for i in range(n)}
    for u, v in seen_e:
        nu, nv = old_to_new[u], old_to_new[v]
        new_edges[nu].append(nv)
        new_in[nv].append(nu)
    for i in range(n):
        new_edges[i].sort()
        new_in[i].sort()

    new_dag = SegmentDAG(
        n_nodes=n,
        lengths=new_lengths,
        edges=new_edges,
        in_edges=new_in,
        start_nodes={old_to_new[s] for s in dag.start_nodes},
        end_nodes={old_to_new[e] for e in dag.end_nodes},
        node_counts=(np.array([dag.node_counts[old] for old in order], dtype=np.float64)
                     if dag.node_counts is not None else None),
        locus_len_bp=dag.locus_len_bp,
        n_loci_genome=dag.n_loci_genome,
        bg_density_per_bp=dag.bg_density_per_bp,
        eps_hat=dag.eps_hat,
        phi_disp=dag.phi_disp,
        alpha_fwer=dag.alpha_fwer,
        k_overlap=dag.k_overlap,
        node_seqs=([dag.node_seqs[old] for old in order] if dag.node_seqs is not None else None),
    )
    new_meus = [
        MEU(
            path=tuple(old_to_new[x] for x in m.path),
            mate_path=(tuple(old_to_new[x] for x in m.mate_path) if m.mate_path else None),
            weight=m.weight,
            cell_id=m.cell_id,
            start_bp=m.start_bp,
            end_bp=m.end_bp,
            err_rate=m.err_rate,
        )
        for m in meus
    ]
    return new_dag, new_meus, order


# ---------------------------------------------------------------------------
# Native C++20/OpenMP Shared Library Loader (supports setuptools Extension & local .so)
# ---------------------------------------------------------------------------
_C_LIB = None
_C_LIB_TRIED = False


def _load_c_lib():
    global _C_LIB, _C_LIB_TRIED
    if _C_LIB_TRIED:
        return _C_LIB
    _C_LIB_TRIED = True
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = sorted(glob.glob(os.path.join(here, "_weft_core*.so"))) + [
        os.path.join(here, "_weft_core.dylib"),
        os.path.join(here, "_weft_core.pyd"),
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                lib = ctypes.CDLL(path)
                lib.weft_solve_locus_c.argtypes = [
                    ctypes.c_int, ctypes.POINTER(ctypes.c_double),
                    ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.c_double, ctypes.c_double,
                    ctypes.c_int, ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_int,
                ]
                lib.weft_solve_locus_c.restype = ctypes.c_int
                lib.weft_denovo_assemble_c.argtypes = [
                    ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
                    ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
                    ctypes.c_char_p,
                    ctypes.c_int, ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int),
                ]
                lib.weft_denovo_assemble_c.restype = ctypes.c_int
                lib.weft_ref_assemble_c.argtypes = [
                    ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
                    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_int),
                ]
                lib.weft_ref_assemble_c.restype = ctypes.c_int
                if hasattr(lib, "weft_ref_assemble_v2_c"):
                    lib.weft_ref_assemble_v2_c.argtypes = [
                        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
                        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                        ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                        ctypes.POINTER(ctypes.c_int),
                    ]
                    lib.weft_ref_assemble_v2_c.restype = ctypes.c_int
                if hasattr(lib, "weft_ref_last_error"):
                    lib.weft_ref_last_error.argtypes = []
                    lib.weft_ref_last_error.restype = ctypes.c_char_p
                if hasattr(lib, "weft_ref_last_warning"):
                    lib.weft_ref_last_warning.argtypes = []
                    lib.weft_ref_last_warning.restype = ctypes.c_char_p
                _C_LIB = lib
                break
            except OSError:
                continue
    return _C_LIB


def has_native_backend() -> bool:
    return _load_c_lib() is not None


# ---------------------------------------------------------------------------
# Shared Statistical Primitives (Python reference of weft_core.cpp)
# ---------------------------------------------------------------------------
def local_channel_mdl_branch_test(
    c_minor: float,
    c_parent: float,
    eps_eff: float,
    phi_disp: float = 0.05,
    n_branches: int = 3,
    n_tests: int = 1,
) -> Tuple[bool, float]:
    """Scale-invariant local error-channel MDL test."""
    if c_minor <= 0.0 or c_parent <= 0.0:
        return False, 0.0
    eps = max(float(eps_eff), 1e-6)
    mu0 = max(eps * c_parent, 1e-6)
    if c_minor <= mu0:
        return False, 0.0
    if phi_disp > 1e-6:
        r = 1.0 / phi_disp
        llr = c_minor * math.log(c_minor / mu0) - (c_minor + r) * math.log((c_minor + r) / (mu0 + r))
    else:
        llr = c_minor * math.log(c_minor / mu0) - (c_minor - mu0)
    n_eff = (c_parent / (1.0 + phi_disp * eps * c_parent)) if phi_disp > 1e-6 else c_parent
    penalty = 0.5 * math.log(n_eff + 1.0) + math.log(max(n_branches, 2)) + math.log(max(n_tests, 1))
    delta = -llr + penalty
    return (delta < 0.0), delta


def _meu_compatible(m: MEU, path: Tuple[int, ...]) -> bool:
    def _is_contig(sub: Tuple[int, ...]) -> int:
        L = len(sub)
        for i in range(len(path) - L + 1):
            if path[i:i + L] == sub:
                return i
        return -1
    i1 = _is_contig(m.path)
    if i1 < 0:
        return False
    if m.mate_path is None:
        return True
    i2 = _is_contig(m.mate_path)
    return i2 >= i1


def _solve_locus_cpp_validated(dag: SegmentDAG, meus: List[MEU]) -> LocusSolution:
    lib = _load_c_lib()
    if lib is None:
        raise RuntimeError("Native C++20 _weft_core backend not available")

    n = dag.n_nodes
    lengths = np.ascontiguousarray(dag.lengths, dtype=np.float64)
    eu_list, ev_list = [], []
    for u in range(n):
        for v in dag.edges.get(u, []):
            eu_list.append(u)
            ev_list.append(v)
    n_edges = len(eu_list)
    edge_u = np.ascontiguousarray(eu_list, dtype=np.int32)
    edge_v = np.ascontiguousarray(ev_list, dtype=np.int32)
    is_start = np.ascontiguousarray([1 if i in dag.start_nodes else 0 for i in range(n)], dtype=np.int32)
    is_end = np.ascontiguousarray([1 if i in dag.end_nodes else 0 for i in range(n)], dtype=np.int32)

    n_meus = len(meus)
    p_offs = [0]
    p_nodes = []
    m_offs = [0]
    m_nodes = []
    weights = np.empty(n_meus, dtype=np.float64)
    for i, m in enumerate(meus):
        p_nodes.extend(m.path)
        p_offs.append(len(p_nodes))
        if m.mate_path:
            m_nodes.extend(m.mate_path)
        m_offs.append(len(m_nodes))
        weights[i] = float(m.weight)

    arr_po = np.ascontiguousarray(p_offs, dtype=np.int32)
    arr_pn = np.ascontiguousarray(p_nodes if p_nodes else [0], dtype=np.int32)
    arr_mo = np.ascontiguousarray(m_offs, dtype=np.int32)
    arr_mn = np.ascontiguousarray(m_nodes if m_nodes else [0], dtype=np.int32)

    max_out_paths = max(512, n * 4)
    max_out_nodes = max(16384, n * max_out_paths)
    out_n_paths = ctypes.c_int(0)
    out_path_offs = np.zeros(max_out_paths + 1, dtype=np.int32)
    out_path_nodes = np.zeros(max_out_nodes, dtype=np.int32)
    out_abunds = np.zeros(max_out_paths, dtype=np.float64)
    out_n_unphased = ctypes.c_int(0)
    out_unphased = np.zeros(max(n, 1), dtype=np.int32)
    out_delta_mdl = ctypes.c_double(0.0)
    out_gamma_3p = ctypes.c_double(0.0)
    out_theta0 = ctypes.c_double(0.0)

    i_ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    d_ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    rc = lib.weft_solve_locus_c(
        int(n), d_ptr(lengths),
        int(n_edges), i_ptr(edge_u), i_ptr(edge_v),
        i_ptr(is_start), i_ptr(is_end),
        int(n_meus), i_ptr(arr_po), i_ptr(arr_pn),
        i_ptr(arr_mo), i_ptr(arr_mn), d_ptr(weights),
        int(dag.n_loci_genome), float(dag.locus_len_bp), float(dag.bg_density_per_bp),
        float(dag.eps_hat), float(dag.phi_disp), float(dag.alpha_fwer),
        int(max_out_paths), int(max_out_nodes),
        ctypes.byref(out_n_paths), i_ptr(out_path_offs), i_ptr(out_path_nodes),
        d_ptr(out_abunds), ctypes.byref(out_n_unphased), i_ptr(out_unphased),
        ctypes.byref(out_delta_mdl), ctypes.byref(out_gamma_3p), ctypes.byref(out_theta0),
        int(dag.k_overlap),
    )
    if rc != 0:
        raise ValueError(f"weft_solve_locus_c rejected invalid input (status {rc})")

    K = int(out_n_paths.value)
    paths = [tuple(int(x) for x in out_path_nodes[out_path_offs[j]:out_path_offs[j + 1]]) for j in range(K)]
    abunds = [float(out_abunds[j]) for j in range(K)]
    unphased = [int(out_unphased[j]) for j in range(int(out_n_unphased.value))]
    return LocusSolution(
        paths=paths,
        abundances=abunds,
        unphased_bridges=unphased,
        phased_blocks=list(paths) if not unphased else [],
        delta_mdl=float(out_delta_mdl.value),
        gamma_3p=float(out_gamma_3p.value),
        theta0=float(out_theta0.value),
    )


def _solve_locus_python_validated(dag_in: SegmentDAG, meus_in: List[MEU]) -> LocusSolution:
    """Exact pure-Python mirror of C++20 `solve_locus_internal` (numerically equivalent parity!)."""
    if not meus_in:
        return LocusSolution([], [])

    n = dag_in.n_nodes
    node_w = np.zeros(n, dtype=float)
    edge_w: Dict[Tuple[int, int], float] = defaultdict(float)
    for m in meus_in:
        for v in m.path:
            node_w[v] += m.weight
        for i in range(len(m.path) - 1):
            edge_w[(m.path[i], m.path[i + 1])] += m.weight
        if m.mate_path:
            for v in m.mate_path:
                node_w[v] += m.weight
            for i in range(len(m.mate_path) - 1):
                edge_w[(m.mate_path[i], m.mate_path[i + 1])] += m.weight

    # 1. Local Channel-MDL branch pruning (exact 1:1 mirror of C++ prune_dag_and_meus!)
    keep_edges: Set[Tuple[int, int]] = set()
    pruned_edges: Set[Tuple[int, int]] = set()
    n_tests = max(sum(max(0, len(dag_in.edges.get(u, [])) - 1) for u in range(n)), 1)
    for u in range(n):
        outs = dag_in.edges.get(u, [])
        if not outs:
            continue
        tot_u = sum(edge_w.get((u, v), 0.0) for v in outs)
        if tot_u <= 0.0:
            continue
        sorted_vs = sorted(outs, key=lambda v: (-edge_w.get((u, v), 0.0), v))
        top_w = edge_w.get((u, sorted_vs[0]), 0.0)
        if top_w > 0.0:
            keep_edges.add((u, sorted_vs[0]))
        for v in sorted_vs[1:]:
            ev = edge_w.get((u, v), 0.0)
            if ev <= 0.0:
                pruned_edges.add((u, v))
                continue
            ok, _ = local_channel_mdl_branch_test(ev, top_w + ev, max(dag_in.eps_hat, 1e-4), dag_in.phi_disp, max(len(outs), 2), n_tests)
            if ok:
                keep_edges.add((u, v))
            else:
                pruned_edges.add((u, v))

    new_adj = {u: sorted([v for v in dag_in.edges.get(u, []) if (u, v) in keep_edges]) for u in range(n)}
    new_in = {u: [] for u in range(n)}
    for u, vs in new_adj.items():
        for v in vs:
            new_in[v].append(u)
    for v in range(n):
        new_in[v].sort()

    meus = [
        m for m in meus_in
        if not any((m.path[i], m.path[i + 1]) in pruned_edges for i in range(len(m.path) - 1))
        and (m.mate_path is None or not any((m.mate_path[i], m.mate_path[i + 1]) in pruned_edges for i in range(len(m.mate_path) - 1)))
    ]
    pruned_nw = np.zeros(n, dtype=float)
    pruned_ew: Dict[Tuple[int, int], float] = defaultdict(float)
    for m in meus:
        for v in m.path:
            pruned_nw[v] += m.weight
        for i in range(len(m.path) - 1):
            pruned_ew[(m.path[i], m.path[i + 1])] += m.weight
        if m.mate_path:
            for v in m.mate_path:
                pruned_nw[v] += m.weight
            for i in range(len(m.mate_path) - 1):
                pruned_ew[(m.mate_path[i], m.mate_path[i + 1])] += m.weight

    dag = SegmentDAG(
        n_nodes=n, lengths=dag_in.lengths, edges=new_adj, in_edges=new_in,
        start_nodes={u for u in dag_in.start_nodes if pruned_nw[u] > 0.0},
        end_nodes={u for u in dag_in.end_nodes if pruned_nw[u] > 0.0},
        node_counts=pruned_nw, locus_len_bp=dag_in.locus_len_bp,
        n_loci_genome=dag_in.n_loci_genome, bg_density_per_bp=dag_in.bg_density_per_bp,
        eps_hat=dag_in.eps_hat, phi_disp=dag_in.phi_disp, alpha_fwer=dag_in.alpha_fwer,
        k_overlap=dag_in.k_overlap,
    )
    if not meus or not dag.start_nodes or not dag.end_nodes:
        return LocusSolution([], [])

    # Recompute node_w on pruned MEUs (Python reference matching C++ prune_dag_and_meus!)
    node_w = np.zeros(n, dtype=float)
    for m in meus:
        for v in m.path:
            node_w[v] += m.weight
        if m.mate_path:
            for v in m.mate_path:
                node_w[v] += m.weight
    dag.node_counts = node_w

    # 2. Estimate 3'-decay gamma (Python reference matching C++ estimate_3p_gamma!)
    d3_node = np.zeros(n, dtype=float)
    for u in range(n - 1, -1, -1):
        outs = dag.edges.get(u, [])
        if outs:
            d3_node[u] = max(float(d3_node[v] + dag.lengths[v]) for v in outs)
    pts = [(d3_node[u] + 0.5 * dag.lengths[u], math.log(max(node_w[u] / max(dag.lengths[u], 1.0), 1e-6)))
           for u in range(n) if len(dag.in_edges.get(u, [])) <= 1 and len(dag.edges.get(u, [])) <= 1 and node_w[u] >= 5.0 and dag.lengths[u] >= 30.0]
    gamma = 0.0
    if len(pts) >= 2:
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        vx = float(np.sum((xs - xs.mean()) ** 2))
        if vx >= 100.0 * len(pts):
            slope = float(np.sum((xs - xs.mean()) * (ys - ys.mean())) / vx)
            gamma = max(0.0, min(-slope, 0.005))

    if dag.phi_disp <= 0.0:
        bf = all(len(dag.in_edges.get(u, [])) <= 1 and len(dag.edges.get(u, [])) <= 1 for u in range(n))
        est = 0.05
        if bf:
            du = [node_w[u] / dag.lengths[u] for u in range(n) if node_w[u] >= 5.0 and dag.lengths[u] >= 40.0]
            if len(du) >= 4:
                mu_d, var_d = float(np.mean(du)), float(np.var(du))
                mc = float(np.mean([node_w[u] for u in range(n) if node_w[u] >= 5.0 and dag.lengths[u] >= 40.0]))
                est = max(0.02, min(0.15, max(0.0, (var_d / max(mu_d * mu_d, 1e-18)) - 1.0 / max(mc, 1.0))))
        dag.phi_disp = est

    # 3. Aggregate classes in deterministic sorted order (matching C++ std::map!)
    cls_map: Dict[Tuple[Tuple[int, ...], Optional[Tuple[int, ...]]], float] = defaultdict(float)
    for m in meus:
        cls_map[(m.path, m.mate_path)] += m.weight
    sorted_keys = sorted(cls_map.keys(), key=lambda kv: (kv[0], () if kv[1] is None else kv[1]))
    classes = [MEU(path=k[0], mate_path=k[1], weight=cls_map[k]) for k in sorted_keys]
    y = np.array([m.weight for m in classes], dtype=float)
    M = len(classes)
    W_total = float(y.sum())
    has_splice = any(len(m.path) > 1 or m.mate_path is not None for m in classes)

    if not has_splice and n == 1:
        mu_bg = 0.01 if dag.k_overlap > 0 else (
            max(dag.bg_density_per_bp * max(dag.locus_len_bp, 100.0), 0.5)
            if dag.bg_density_per_bp > 0 else max(0.005 * max(dag.locus_len_bp, 100.0), 1.0)
        )
        lg1 = math.log(max(dag.n_loci_genome, 1) / max(dag.alpha_fwer, 1e-12))
        if W_total <= mu_bg * 2.0 or W_total < 3.0:
            return LocusSolution([], [], gamma_3p=gamma)
        if dag.k_overlap > 0:
            llr = W_total * math.log(W_total / mu_bg) - (W_total - mu_bg)
        else:
            r_bg = 1.0 / max(dag.phi_disp, 0.10)
            llr = W_total * math.log(W_total / mu_bg) - (W_total + r_bg) * math.log((W_total + r_bg) / (mu_bg + r_bg))
        d_mdl = llr - (0.5 * math.log(W_total + 1.0) + math.log(max(dag.locus_len_bp, 100.0)))
        if d_mdl > lg1:
            return LocusSolution([(0,)], [W_total], phased_blocks=[(0,)], delta_mdl=d_mdl, gamma_3p=gamma)
        return LocusSolution([], [], delta_mdl=d_mdl, gamma_3p=gamma)
    if not has_splice and dag.bg_density_per_bp > 0 and (W_total / max(dag.locus_len_bp, 1.0)) <= dag.bg_density_per_bp * 2.0:
        return LocusSolution([], [], gamma_3p=gamma)

    # Normalized full-space lam0 (sum_i lam0[i] <= 1.0!)
    lam0 = np.zeros(M, dtype=float)
    L_loc = max(dag.locus_len_bp, 200.0)
    for i, m in enumerate(classes):
        base_p = min(0.95, max(float(dag.lengths[m.path[0]]) / L_loc, 1e-4))
        nj = max(0, len(m.path) - 1) + (1 if m.mate_path else 0)
        p_j = max(dag.eps_hat, 1e-3)
        lam0[i] = max(base_p * (p_j ** min(nj, 4)), 1e-15) if nj > 0 else base_p
    s_l0 = float(lam0.sum())
    if s_l0 > 1.0:
        lam0 /= s_l0

    def _ov_delta(lbp: float) -> float:
        return min(5.0, max(1.0, math.floor(lbp * 0.5)))

    def _exp_int(lo: float, hi: float, lrem: float) -> float:
        if hi <= lo:
            return 0.0
        if gamma <= 1e-9:
            return hi - lo
        wl = max(0.0, lrem - hi)
        wh = max(wl, lrem - lo)
        return (math.exp(-gamma * wl) - math.exp(-gamma * wh)) / gamma

    def _find_sub(sub: Tuple[int, ...], full: Tuple[int, ...]) -> int:
        ms, nf = len(sub), len(full)
        if ms == 0 or ms > nf:
            return -1
        for i in range(nf - ms + 1):
            if full[i:i + ms] == sub:
                return i
        return -1

    hist_f: Dict[int, float] = defaultdict(float)
    r_sum, r_w = 0.0, 0.0
    for m in classes:
        Ss = sum(float(dag.lengths[v]) for v in m.path)
        la, lb = float(dag.lengths[m.path[0]]), float(dag.lengths[m.path[-1]])
        fe = max(1.0, 0.5 * la) if len(m.path) == 1 else max(1.0, Ss - 0.5 * (la + lb))
        if m.mate_path:
            S2 = sum(float(dag.lengths[v]) for v in m.mate_path)
            r2 = max(1.0, 0.5 * float(dag.lengths[m.mate_path[0]])) if len(m.mate_path) == 1 else max(1.0, S2 - 0.5 * (float(dag.lengths[m.mate_path[0]]) + float(dag.lengths[m.mate_path[-1]])))
            re = max(1.0, 0.5 * (fe + r2))
            r_sum += re * m.weight; r_w += m.weight
            u_src, v_dst = m.path[-1], m.mate_path[0]
            gap_bp = 0.0
            if v_dst > u_src:
                dist = [1e18] * (v_dst - u_src + 1); dist[0] = 0.0
                for u in range(u_src, v_dst):
                    du = dist[u - u_src]
                    if du >= 1e17: continue
                    for nx in dag.edges.get(u, []):
                        if nx > v_dst: continue
                        nd = du + (0.0 if nx == v_dst else float(dag.lengths[nx]))
                        if nd < dist[nx - u_src]: dist[nx - u_src] = nd
                if dist[v_dst - u_src] < 1e17: gap_bp = dist[v_dst - u_src]
            fe = max(re + 20.0, 2.0 * re + gap_bp)
        else:
            r_sum += fe * m.weight; r_w += m.weight
        fb = max(1, int(math.floor(fe / 10.0 + 0.5)) * 10)
        hist_f[fb] += m.weight
    read_bp_inf = (r_sum / r_w) if r_w > 0.0 else 150.0
    if not hist_f:
        bins_inf = [(150.0, 1.0)]
    elif len(hist_f) <= 16:
        bins_inf = [(float(k), v / max(W_total, 1e-12)) for k, v in sorted(hist_f.items())]
    else:
        items_h = sorted(hist_f.items())
        qb: Dict[int, float] = defaultdict(float)
        cum, idx_h = 0.0, 0
        for b in range(16):
            target = ((b + 0.5) / 16.0) * W_total
            while idx_h + 1 < len(items_h) and cum + items_h[idx_h][1] < target:
                cum += items_h[idx_h][1]; idx_h += 1
            qb[items_h[idx_h][0]] += 1.0 / 16.0
        bins_inf = [(float(k), v) for k, v in sorted(qb.items())]
    ref_span_bp = read_bp_inf

    def _build_K(p: Tuple[int, ...]) -> np.ndarray:
        col = np.zeros(M, dtype=float)
        Kp = len(p)
        S = [0.0] * (Kp + 1)
        for j in range(Kp):
            S[j + 1] = S[j] + float(dag.lengths[p[j]])
        Lp = S[Kp]
        c_cut = [0.0] * (Kp + 1); d_cut = [0.0] * (Kp + 1)
        c_cut[Kp] = Lp; d_cut[Kp] = Lp
        for j in range(1, Kp):
            lp_j = float(dag.lengths[p[j - 1]]); lc_j = float(dag.lengths[p[j]])
            dp = 0.5 if dag.k_overlap > 0 else _ov_delta(lp_j)
            dc = 0.5 if dag.k_overlap > 0 else _ov_delta(lc_j)
            c_cut[j] = S[j] - min(dp, 0.5 * lp_j)
            d_cut[j] = S[j] + min(dc, 0.5 * lc_j)
        for i, m in enumerate(classes):
            a1 = _find_sub(m.path, p)
            if a1 < 0:
                continue
            b1 = a1 + len(m.path) - 1
            pr = 0.0
            if not m.mate_path:
                is_full = (a1 == 0 and b1 == Kp - 1)
                for f, pi in bins_inf:
                    if f >= Lp:
                        if is_full:
                            pr += pi
                        continue
                    lrem = Lp - f
                    xl = max(0.0, c_cut[a1], d_cut[b1] - f)
                    xh = min(lrem, c_cut[a1 + 1], d_cut[b1 + 1] - f)
                    if xh > xl:
                        z = (1.0 - math.exp(-gamma * lrem)) / gamma if gamma > 1e-9 else lrem
                        pr += pi * _exp_int(xl, xh, lrem) / max(z, 1e-12)
            else:
                a2 = _find_sub(m.mate_path, p)
                if a2 < 0 or a1 > a2:
                    continue
                b2 = a2 + len(m.mate_path) - 1
                rl = read_bp_inf
                x1l = max(c_cut[a1], d_cut[b1] - rl); x1h = min(c_cut[a1 + 1], d_cut[b1 + 1] - rl)
                x2l = max(c_cut[a2], d_cut[b2] - rl); x2h = min(c_cut[a2 + 1], d_cut[b2 + 1] - rl)
                if x1h <= x1l or x2h <= x2l:
                    continue
                for f, pi in bins_inf:
                    if f <= rl:
                        continue
                    if f >= Lp:
                        if a1 == 0 and b2 == Kp - 1 and d_cut[b1] < rl <= d_cut[b1 + 1] and c_cut[a2] <= Lp - rl < c_cut[a2 + 1]:
                            pr += pi
                        continue
                    lrem = Lp - f
                    sh = f - rl
                    xl = max(0.0, x1l, x2l - sh); xh = min(lrem, x1h, x2h - sh)
                    if xh > xl:
                        z = (1.0 - math.exp(-gamma * lrem)) / gamma if gamma > 1e-9 else lrem
                        pr += pi * _exp_int(xl, xh, lrem) / max(z, 1e-12)
            col[i] = pr
        norm = max(1.0, float(col.sum()))
        return col / norm

    def _fit_em(K_cols: List[np.ndarray]) -> Tuple[np.ndarray, float]:
        K = len(K_cols)
        use_nb = dag.phi_disp > 1e-6
        if K == 0 and not use_nb:
            return np.zeros(0), W_total
        K_mat = np.column_stack(K_cols) if K > 0 else np.zeros((M, 0), dtype=float)
        theta = np.full(K, W_total / float(K + 1), dtype=float)
        th0 = max(W_total, 1e-3) if K == 0 else max(W_total * 0.01, 1e-3)
        r_nb = (1.0 / dag.phi_disp) if use_nb else 0.0
        u_j = np.maximum(0.0, 1.0 - K_mat.sum(axis=0)) if (use_nb and K > 0) else np.zeros(K)
        u0 = max(0.0, 1.0 - min(1.0, float(lam0.sum()))) if use_nb else 0.0
        for _ in range(120):
            lam = np.maximum(th0 * lam0 + (K_mat @ theta if K > 0 else 0.0), 1e-15)
            ratio = y / lam
            if use_nb:
                dw = (y + r_nb) / (lam + r_nb)
                new_th = np.maximum(theta * ((K_mat.T @ ratio) / np.maximum(K_mat.T @ dw + u_j, 1e-15)), 0.0) if K > 0 else theta
                new_th0 = max(th0 * (float(lam0 @ ratio) / max(float(lam0 @ dw) + u0, 1e-15)), 0.0)
            else:
                new_th = np.maximum(theta * (K_mat.T @ ratio), 0.0)
                new_th0 = max(th0 * float(lam0 @ ratio), 0.0)
            diff = (float(np.max(np.abs(new_th - theta))) if K > 0 else 0.0) + abs(new_th0 - th0)
            theta, th0 = new_th, new_th0
            if diff < 1e-7 * max(1.0, W_total):
                break
        return theta, th0

    def _mdl(paths: List[Tuple[int, ...]], K_cols: List[np.ndarray], theta: np.ndarray, th0: float) -> float:
        lam = np.maximum(th0 * lam0 + (np.column_stack(K_cols) @ theta if K_cols else 0.0), 1e-15)
        if dag.phi_disp > 1e-6:
            r_nb = 1.0 / dag.phi_disp
            ll_obs = float(np.sum(y * np.log(lam / (lam + r_nb)) + r_nb * np.log(r_nb / (lam + r_nb))))
            unobs = sum(float(theta[j]) * max(0.0, 1.0 - float(K_cols[j].sum())) for j in range(len(K_cols)))
            unobs += th0 * max(0.0, 1.0 - min(1.0, float(lam0.sum())))
            nll = -(ll_obs - max(0.0, unobs))
        else:
            nll = -(float(np.sum(y * np.log(lam))) - (th0 + float(np.sum(theta))))
        if not paths:
            return nll
        sc = dag.set_struct_bits(paths)
        P_k = len(paths)
        ef_w = 1.0 / np.maximum(lam * (1.0 + dag.phi_disp * lam), 1e-12)
        Km = np.column_stack(K_cols)
        bic_fb = 0.5 * P_k * math.log(max(max(W_total, 2.0), math.e))
        if P_k <= 64:
            FIM_sc = ((Km.T * ef_w) @ Km) * np.outer(theta, theta) + np.eye(P_k)
            sign, ld = np.linalg.slogdet(FIM_sc)
            comp = 0.5 * float(ld) if (sign > 0 and ld >= 0.0) else bic_fb
        else:
            diag = np.sum((Km * Km) * ef_w[:, None], axis=0) * (theta * theta)
            comp = 0.5 * float(np.sum(np.log(1.0 + diag)))
        return nll + sc + comp

    # Build Python reference matching C++ SubpathAutomaton (cap = 12!)
    tuple_to_id: Dict[Tuple[int, ...], int] = {}
    id_to_tuple: List[Tuple[int, ...]] = []
    state_node: List[int] = []
    states_at_node: List[List[int]] = [[] for _ in range(n)]
    root_state = [0] * n

    def _get_or_add(tup: Tuple[int, ...]) -> int:
        sid = tuple_to_id.get(tup)
        if sid is not None:
            return sid
        sid = len(id_to_tuple)
        tuple_to_id[tup] = sid
        id_to_tuple.append(tup)
        u = tup[-1]
        state_node.append(u)
        states_at_node[u].append(sid)
        return sid

    for u in range(n):
        root_state[u] = _get_or_add((u,))

    paired_list = []
    direct_matches: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for idx_c, m in enumerate(classes):
        sl = float(dag.lengths[m.path[0]]) if len(m.path) == 1 else min(ref_span_bp, float(dag.lengths[m.path[0]]) + float(dag.lengths[m.path[-1]]))
        bw = m.weight * sl
        if m.mate_path:
            paired_list.append((m.path, m.mate_path, bw, idx_c))
        else:
            cap = min(len(m.path), 12)
            key = m.path[-cap:]
            for ln in range(1, cap + 1):
                _get_or_add(key[:ln])
            direct_matches[tuple_to_id[key]].append((idx_c, bw))

    S = len(id_to_tuple)
    match_classes: List[List[Tuple[int, float]]] = [[] for _ in range(S)]
    for s in range(S):
        tup = id_to_tuple[s]
        for st in range(len(tup)):
            sid_suf = tuple_to_id.get(tup[st:])
            if sid_suf is not None and sid_suf in direct_matches:
                match_classes[s].extend(direct_matches[sid_suf])

    transitions: List[List[Tuple[int, int]]] = [[] for _ in range(S)]
    for s in range(S):
        u = state_node[s]
        tup = id_to_tuple[s]
        for v in dag.edges.get(u, []):
            ext = tup + (v,)
            ns = root_state[v]
            st0 = max(0, len(ext) - 12)
            for st in range(st0, len(ext)):
                cand_id = tuple_to_id.get(ext[st:])
                if cand_id is not None:
                    ns = cand_id
                    break
            transitions[s].append((v, ns))

    node_z0 = [((1.0 - math.exp(-gamma * float(dag.lengths[u]))) / gamma if gamma > 1e-9 else float(dag.lengths[u])) for u in range(n)]
    node_dec = [(math.exp(-gamma * float(dag.lengths[u])) if gamma > 1e-9 else 1.0) for u in range(n)]

    def _price(ratios: np.ndarray, existing: Set[Tuple[int, ...]]) -> Tuple[Optional[Tuple[int, ...]], float]:
        state_gain = [sum(bw * float(ratios[ci]) for ci, bw in match_classes[s] if ratios[ci] > 0.0) for s in range(S)]
        tau = 0.0
        best_p, best_r = None, -1e18
        for _ in range(6):
            dp_sc = [-1e18] * S
            dp_n = [0.0] * S
            dp_z = [0.0] * S
            dp_prev = [-1] * S
            for u in range(n):
                if u in dag.start_nodes:
                    s0 = root_state[u]
                    nv, zv = state_gain[s0], node_z0[u]
                    dp_sc[s0] = nv - tau * zv
                    dp_n[s0] = nv
                    dp_z[s0] = zv
            for u in range(n):
                for s in states_at_node[u]:
                    if dp_sc[s] <= -1e17:
                        continue
                    nu, zu = dp_n[s], dp_z[s]
                    for v, ns in transitions[s]:
                        dec = node_dec[v]
                        nn = nu * dec + state_gain[ns]
                        nz = zu * dec + node_z0[v]
                        nsc = nn - tau * nz
                        if nsc > dp_sc[ns]:
                            dp_sc[ns] = nsc
                            dp_n[ns] = nn
                            dp_z[ns] = nz
                            dp_prev[ns] = s
            cand_p, cand_obj, cand_r = None, -1e18, -1e18
            for u in range(n):
                if u not in dag.end_nodes:
                    continue
                for s in states_at_node[u]:
                    if dp_sc[s] <= -1e17:
                        continue
                    pt_l = []
                    cur = s
                    guard = 0
                    while cur >= 0 and guard <= n + 2:
                        pt_l.append(state_node[cur])
                        cur = dp_prev[cur]
                        guard += 1
                    pt = tuple(reversed(pt_l))
                    if pt in existing:
                        continue
                    nv, zv = dp_n[s], dp_z[s]
                    for p1, p2, bw, ci in paired_list:
                        r_val = float(ratios[ci])
                        if r_val <= 0.0:
                            continue
                        if _meu_compatible(MEU(path=p1, mate_path=p2), pt):
                            idx_l = pt.index(p2[-1])
                            d3 = sum(float(dag.lengths[x]) for x in pt[idx_l + 1:])
                            nv += bw * r_val * (math.exp(-gamma * d3) if gamma > 1e-9 else 1.0)
                    sc = nv - tau * zv
                    if sc > cand_obj:
                        cand_obj, cand_p, cand_r = sc, pt, nv / max(zv, 1e-12)
            if cand_p is None:
                break
            if cand_r > best_r:
                best_r, best_p = cand_r, cand_p
            if abs(cand_r - tau) < 1e-6 or cand_obj <= 1e-7:
                break
            tau = cand_r
        return best_p, best_r - 1.0

    # Forward Column Generation (256 self-stopping steps + dual DP/full-length proposal, Python reference matching C++!)
    _, null_th0 = _fit_em([])
    null_mdl = _mdl([], [], np.zeros(0), null_th0)
    cur_mdl = null_mdl
    active_paths: List[Tuple[int, ...]] = []
    active_set: Set[Tuple[int, ...]] = set()
    K_cols: List[np.ndarray] = []
    theta = np.zeros(0)
    th0 = null_th0

    has_pe_locus = any(m.mate_path is not None and len(m.mate_path) > 0 for m in classes)
    max_ch_bin_bp = max((float(fl) for fl, w in bins_inf if w > 0.0), default=0.0)
    obs_full_me_paths = {m.path for m in classes if len(m.path) >= 2 and m.path[0] in dag.start_nodes and m.path[-1] in dag.end_nodes}
    def _lr_chain_supported(p: Tuple[int, ...]) -> bool:
        if dag.k_overlap > 0 or has_pe_locus or not obs_full_me_paths or len(p) < 2:
            return True
        if p in obs_full_me_paths:
            return True
        Lp = sum(float(dag.lengths[v]) for v in p)
        return (Lp > max_ch_bin_bp)

    for _ in range(256):
        lam = np.maximum(th0 * lam0 + (np.column_stack(K_cols) @ theta if K_cols else 0.0), 1e-15)
        if dag.phi_disp > 1e-6:
            r_nb = 1.0 / dag.phi_disp
            ratios = (r_nb * y + lam * lam) / (lam * (lam + r_nb))
        else:
            ratios = y / lam
        p_dp, mg = _price(ratios, active_set)
        proposals: List[Tuple[int, ...]] = []
        dp_blocked_span = (p_dp is not None and mg > -0.999 and not _lr_chain_supported(p_dp))
        if p_dp is not None and mg > -0.999 and not dp_blocked_span:
            proposals.append(p_dp)
        best_fl = None
        best_fl_g = 1e-6
        min_fl_nodes = 2 if dp_blocked_span else 4
        for m in classes:
            cp = m.path
            if len(cp) >= min_fl_nodes and cp[0] in dag.start_nodes and cp[-1] in dag.end_nodes and cp not in active_set:
                col_c = _build_K(cp)
                g_c = float(col_c @ ratios) - 1.0
                if g_c > best_fl_g:
                    best_fl_g = g_c
                    best_fl = cp
        if best_fl is not None and best_fl != p_dp:
            proposals.append(best_fl)

        # Residual-Flow Conservation Candidate (`p_flow`) — Python reference matching C++20!
        res_ew: Dict[Tuple[int, int], float] = defaultdict(float)
        for ci, m in enumerate(classes):
            resid = max(0.0, float(y[ci]) - float(lam[ci]))
            if resid <= 1e-6:
                continue
            for k in range(len(m.path) - 1):
                res_ew[(m.path[k], m.path[k + 1])] += resid
            if m.mate_path:
                for k in range(len(m.mate_path) - 1):
                    res_ew[(m.mate_path[k], m.mate_path[k + 1])] += resid
        seed_edges = [(rv, eu, ev) for (eu, ev), rv in res_ew.items() if rv >= 2.0]
        if seed_edges:
            seed_edges.sort(key=lambda t: (-t[0], t[1], t[2]))
            bdp = [-1e18] * n
            bprv = [-1] * n
            for s in range(n):
                if s in dag.start_nodes:
                    bdp[s] = math.log(float(dag.node_counts[s]) + 1.0)
            for u in range(n):
                if bdp[u] <= -1e17:
                    continue
                for v in dag.edges.get(u, []):
                    step = math.log(res_ew.get((u, v), 0.0) + 0.15 * pruned_ew.get((u, v), 0.0) + 1.0) - 0.5
                    if bdp[u] + step > bdp[v]:
                        bdp[v] = bdp[u] + step
                        bprv[v] = u
            fdp_rev = [-1e18] * n
            fnxt = [-1] * n
            for e in range(n - 1, -1, -1):
                if e in dag.end_nodes:
                    fdp_rev[e] = 0.0
                for v in dag.edges.get(e, []):
                    if fdp_rev[v] <= -1e17:
                        continue
                    step = math.log(res_ew.get((e, v), 0.0) + 0.15 * pruned_ew.get((e, v), 0.0) + 1.0) - 0.5
                    if step + fdp_rev[v] > fdp_rev[e]:
                        fdp_rev[e] = step + fdp_rev[v]
                        fnxt[e] = v
            for _rv, su, sv in seed_edges:
                if bdp[su] <= -1e17 or fdp_rev[sv] <= -1e17:
                    continue
                p_pre = []
                cur = su
                while cur != -1:
                    p_pre.append(cur); cur = bprv[cur]
                p_pre.reverse()
                if not p_pre or p_pre[0] not in dag.start_nodes:
                    continue
                p_suf = []
                cur = sv
                while cur != -1:
                    p_suf.append(cur); cur = fnxt[cur]
                if not p_suf or p_suf[-1] not in dag.end_nodes:
                    continue
                p_flow = tuple(p_pre + p_suf)
                if p_flow not in active_set and p_flow != p_dp and p_flow != best_fl and _lr_chain_supported(p_flow):
                    proposals.append(p_flow)
                    break
        if not proposals:
            break

        best_cand_mdl = cur_mdl
        chosen = None
        for prop in proposals:
            col = _build_K(prop)
            if float(col.sum()) <= 1e-12:
                continue
            ct, c0 = _fit_em(K_cols + [col])
            cm = _mdl(active_paths + [prop], K_cols + [col], ct, c0)
            if cm < best_cand_mdl - 1e-4:
                best_cand_mdl = cm
                chosen = (prop, col, ct, c0)
        if chosen is not None:
            prop, col, ct, c0 = chosen
            active_set.add(prop)
            active_paths.append(prop)
            K_cols.append(col)
            theta, th0, cur_mdl = ct, c0, best_cand_mdl
        else:
            break

    # Backward pruning (exact all-drop for K<=24; bottom-16 lowest-abundance for giant K>24)
    improved = True
    bw_iter = 0
    while improved and len(active_paths) > 1 and bw_iter < 64:
        bw_iter += 1
        improved = False
        cand_js = list(range(len(active_paths)))
        if len(cand_js) > 24:
            cand_js = sorted(cand_js, key=lambda idx: float(theta[idx]))[:16]
        for j in cand_js:
            sub_p = active_paths[:j] + active_paths[j + 1:]
            sub_K = K_cols[:j] + K_cols[j + 1:]
            st, s0 = _fit_em(sub_K)
            sm = _mdl(sub_p, sub_K, st, s0)
            if sm <= cur_mdl + 1e-4:
                active_set.discard(active_paths[j])
                active_paths = sub_p
                K_cols = sub_K
                theta, th0 = st, s0
                cur_mdl = sm
                improved = True
                break

    while len(active_paths) > 1:
        min_i = int(np.argmin(theta))
        if float(theta[min_i]) >= 2.0:
            break
        active_set.discard(active_paths[min_i])
        active_paths.pop(min_i)
        K_cols.pop(min_i)
        theta, th0 = _fit_em(K_cols)
        cur_mdl = _mdl(active_paths, K_cols, theta, th0)

    # 2-opt bridge swap polishing (locally bridged: pairing-distinguishing observed MEU OR PE-channel insert bound)
    if 2 <= len(active_paths) <= 32:
        has_pe_loc = any(m.mate_path is not None and len(m.mate_path) > 0 for m in classes)
        max_pe_ins_bp = max((float(fl) for fl, w in bins_inf if w > 0.0), default=0.0) if has_pe_loc else 0.0
        swapped = True
        sw_pass = 0
        while swapped and sw_pass < 32:
            sw_pass += 1
            swapped = False
            for i in range(len(active_paths)):
                for j in range(i + 1, len(active_paths)):
                    p1, p2 = active_paths[i], active_paths[j]
                    for i1 in range(1, len(p1) - 1):
                        b = p1[i1]
                        if b in p2[1:-1]:
                            i2 = p2.index(b)
                            q1, q2 = p1[:i1] + p2[i2:], p2[:i2] + p1[i1:]
                            if q1 in (p1, p2) or q1 in active_set or q2 in active_set:
                                continue
                            if not _lr_chain_supported(q1) or not _lr_chain_supported(q2):
                                continue
                            has_obs_bridge = False
                            lb1, lb2 = i1, i2
                            while lb1 > 0 and lb2 > 0 and p1[lb1 - 1] == p2[lb2 - 1]:
                                lb1 -= 1; lb2 -= 1
                            rb1, rb2 = i1, i2
                            while rb1 + 1 < len(p1) and rb2 + 1 < len(p2) and p1[rb1 + 1] == p2[rb2 + 1]:
                                rb1 += 1; rb2 += 1
                            bridge_bp = sum(float(dag.lengths[p1[bi]]) for bi in range(lb1, rb1 + 1))
                            if max_pe_ins_bp > 0.0 and bridge_bp <= max_pe_ins_bp:
                                has_obs_bridge = True
                            else:
                                s_pre1, s_pre2 = set(p1[:i1]), set(p2[:i2])
                                s_suf1, s_suf2 = set(p1[i1 + 1:]), set(p2[i2 + 1:])
                                exc_pre = s_pre1 ^ s_pre2
                                exc_suf = s_suf1 ^ s_suf2
                                if exc_pre and exc_suf:
                                    for m in classes:
                                        ns = set(m.path) | (set(m.mate_path) if m.mate_path else set())
                                        if not ((ns & exc_pre) and (ns & exc_suf)):
                                            continue
                                        ca = _meu_compatible(m, p1) or _meu_compatible(m, p2)
                                        cs = _meu_compatible(m, q1) or _meu_compatible(m, q2)
                                        if ca != cs:
                                            has_obs_bridge = True
                                            break
                            if not has_obs_bridge:
                                continue
                            c_p = list(active_paths); c_p[i], c_p[j] = q1, q2
                            c_K = list(K_cols); c_K[i], c_K[j] = _build_K(q1), _build_K(q2)
                            ct, c0 = _fit_em(c_K)
                            cm = _mdl(c_p, c_K, ct, c0)
                            if cm < cur_mdl - 1e-3:
                                active_set.discard(p1); active_set.discard(p2)
                                active_set.add(q1); active_set.add(q2)
                                active_paths, K_cols, theta, th0, cur_mdl = c_p, c_K, ct, c0, cm
                                swapped = True
                                break
                    if swapped:
                        break
                if swapped:
                    break

    while len(active_paths) > 1:
        min_i = int(np.argmin(theta))
        if float(theta[min_i]) >= 2.0:
            break
        active_set.discard(active_paths[min_i])
        active_paths.pop(min_i)
        K_cols.pop(min_i)
        theta, th0 = _fit_em(K_cols)
        cur_mdl = _mdl(active_paths, K_cols, theta, th0)

    delta_mdl = null_mdl - cur_mdl
    if active_paths and delta_mdl > 0.0 and dag.k_overlap == 0 and dag.bg_density_per_bp > 0.0:
        mu_bg_loc = max(dag.bg_density_per_bp * max(dag.locus_len_bp, 100.0), 0.5)
        if W_total > mu_bg_loc * 2.0:
            r_bg_loc = 1.0 / max(dag.phi_disp, 0.10)
            llr_bg_loc = W_total * math.log(W_total / mu_bg_loc) - (W_total + r_bg_loc) * math.log((W_total + r_bg_loc) / (mu_bg_loc + r_bg_loc))
            if llr_bg_loc > 0.0:
                delta_mdl += llr_bg_loc
    locus_gate = math.log(max(dag.n_loci_genome, 1) / max(dag.alpha_fwer, 1e-12))
    if not active_paths or delta_mdl <= locus_gate or (W_total / max(len(active_paths), 1) < 2.0):
        return LocusSolution([], [], delta_mdl=delta_mdl, gamma_3p=gamma, theta0=th0)

    # Exact discriminating-node bridge-swap Fisher audit (Python reference matching C++!)
    unphased: Set[int] = set()
    for i in range(len(active_paths)):
        for j in range(i + 1, len(active_paths)):
            p1, p2 = active_paths[i], active_paths[j]
            for i1 in range(1, len(p1) - 1):
                b = p1[i1]
                if b in p2[1:-1]:
                    i2 = p2.index(b)
                    pre1, pre2 = p1[:i1], p2[:i2]
                    suf1, suf2 = p1[i1 + 1:], p2[i2 + 1:]
                    if pre1 == pre2 or suf1 == suf2:
                        continue
                    q1, q2 = p1[:i1] + p2[i2:], p2[:i2] + p1[i1:]
                    if q1 in active_set and q2 in active_set:
                        continue
                    s_pre1, s_pre2 = set(pre1), set(pre2)
                    s_suf1, s_suf2 = set(suf1), set(suf2)
                    exc_pre = s_pre1 ^ s_pre2
                    exc_suf = s_suf1 ^ s_suf2
                    w_act = 0.0
                    w_swp = 0.0
                    for m in classes:
                        ms = set(m.path) | (set(m.mate_path) if m.mate_path else set())
                        if not ((ms & exc_pre) and (ms & exc_suf)):
                            continue
                        c_act = _meu_compatible(m, p1) or _meu_compatible(m, p2)
                        c_swp = _meu_compatible(m, q1) or _meu_compatible(m, q2)
                        if c_act and not c_swp:
                            w_act += m.weight
                        elif c_swp and not c_act:
                            if not any(k != i and k != j and _meu_compatible(m, active_paths[k]) for k in range(len(active_paths))):
                                w_swp += m.weight
                    w_tot = w_act + w_swp
                    z_sq = 0.0
                    if w_tot > 0.0 and w_act > w_swp:
                        ph = w_act / w_tot
                        if ph > 0.5:
                            z_sq = 2.0 * (w_act * math.log(2.0 * ph) + (w_swp * math.log(2.0 * (1.0 - ph)) if w_swp > 0.0 else 0.0))
                    if z_sq < 6.635:
                        unphased.add(b)

    return LocusSolution(
        paths=active_paths,
        abundances=[float(x) for x in theta],
        unphased_bridges=sorted(unphased),
        phased_blocks=list(active_paths) if not unphased else [],
        delta_mdl=delta_mdl,
        gamma_3p=gamma,
        theta0=th0,
    )


def _remap_solution(sol: LocusSolution, new_to_old: List[int]) -> LocusSolution:
    return LocusSolution(
        paths=[tuple(new_to_old[x] for x in p) for p in sol.paths],
        abundances=list(sol.abundances),
        unphased_bridges=[new_to_old[b] for b in sol.unphased_bridges],
        phased_blocks=[tuple(new_to_old[x] for x in p) for p in sol.phased_blocks],
        delta_mdl=sol.delta_mdl,
        gamma_3p=sol.gamma_3p,
        theta0=sol.theta0,
        cross_cell_phased=sol.cross_cell_phased,
    )


def solve_locus_cpp(dag: SegmentDAG, meus: List[MEU]) -> LocusSolution:
    """Validated C++20/OpenMP locus solver (with automatic topological remapping)."""
    s_dag, s_meus, new_to_old = _validate_and_toposort(dag, meus)
    if not s_meus:
        return LocusSolution([], [])
    sol = _solve_locus_cpp_validated(s_dag, s_meus)
    return _remap_solution(sol, new_to_old)


def solve_locus_python(dag: SegmentDAG, meus: List[MEU]) -> LocusSolution:
    """Validated pure-Python reference locus solver (numerically equivalent parity with C++20)."""
    s_dag, s_meus, new_to_old = _validate_and_toposort(dag, meus)
    if not s_meus:
        return LocusSolution([], [])
    sol = _solve_locus_python_validated(s_dag, s_meus)
    return _remap_solution(sol, new_to_old)


def solve_locus(
    dag: SegmentDAG,
    meus: List[MEU],
    backend: str = "auto",
    enable_cross_cell: bool = True,
) -> LocusSolution:
    """Unified WEFT locus solver: Full-Space MDL Column Generation + Optional Cross-Cell Bridge Phasing."""
    s_dag, s_meus, new_to_old = _validate_and_toposort(dag, meus)
    if not s_meus:
        return LocusSolution([], [])
    if backend == "cpp" or (backend == "auto" and has_native_backend()):
        sol = _solve_locus_cpp_validated(s_dag, s_meus)
    else:
        sol = _solve_locus_python_validated(s_dag, s_meus)
    if enable_cross_cell and sol.unphased_bridges:
        from .cross_cell import refine_unphased_bridges_cross_cell
        sol = refine_unphased_bridges_cross_cell(s_dag, s_meus, sol)
    return _remap_solution(sol, new_to_old)
