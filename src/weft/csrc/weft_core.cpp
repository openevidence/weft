// WEFT: Unified Zero-Tuning De Novo & Reference-Guided Isoform Transcriptome Assembler
// Copyright (c) 2026 Alexander Tarashansky, OpenEvidence (MIT License)
//
// Core Mathematical Engine:
//   1. Exact Full-Space Poisson/NB Point-Process Likelihood (explicit background null theta_0 * Lambda_{c,0})
//   2. Scale-Invariant Local Error-Channel MDL Branch Pruning
//   3. Exact Polynomial-Time Dinkelbach Fractional Pricing DP (5'->3' Prony-Discounted Subpath Automaton)
//   4. Two-Part Rissanen / Fisher-Laplace MDL + Backward Pruning + 2-Opt Bridge Polishing
//   5. Exact Barron-Rissanen / Kraft FWER Null Gate + Bridge-Swap Fisher Identifiability Audit (Z_phase^2)
//   6. Native C++20/OpenMP 2-Bit Packed Variable-Order De Novo Graph Constructor & Read Threader

#include <algorithm>
#include <numeric>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <zlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "weft_denovo_lr.hpp"

#include "weft_denovo_pe.hpp"

namespace weft {

struct FragLenBin {
    double len_bp = 150.0;
    double prob = 1.0;
};

struct ChannelModel {
    std::vector<FragLenBin> bins;
    double read_bp = 150.0;  // mate length for unmerged paired-end intersection
};

struct MEU {
    std::vector<int> path;
    std::vector<int> mate_path;  // empty if single-end / long read / merged PE
    double weight = 1.0;
    uint32_t cell_id = 0;
    uint8_t channel_id = 0;
};

struct SegmentDAG {
    int n_nodes = 0;
    std::vector<double> lengths;
    std::vector<std::vector<int>> edges;
    std::vector<std::vector<int>> in_edges;
    std::vector<int> is_start;
    std::vector<int> is_end;
    std::vector<double> node_counts;
    std::map<std::pair<int, int>, double> edge_counts;
    std::vector<std::string> node_seqs;

    int n_loci_genome = 100;
    double locus_len_bp = 1000.0;
    double bg_density_per_bp = 0.0;
    double gamma_3p = 0.0;
    double phi_disp = 0.05;
    double eps_hat = 0.005;
    double alpha_fwer = 0.01;
    int k_overlap = 0;  // k-mer overlap length for de novo sequence stitching (0 for ref-guided)
    double med_read_len_bp = 0.0;
    std::vector<ChannelModel> ch_models;  // optional empirical fragment-length distribution per channel
};

struct LocusSolution {
    std::vector<std::vector<int>> paths;
    std::vector<double> abundances;
    std::vector<int> unphased_bridges;
    std::vector<std::string> sequences;
    double delta_mdl = 0.0;
    double gamma_3p = 0.0;
    double theta0 = 0.0;
    bool cross_cell_phased = false;
    std::vector<std::unordered_map<uint32_t, double>> cell_abundances;
};

// ---------------------------------------------------------------------------
// 1. Scale-Invariant Local Error-Channel MDL Branch Test
// ---------------------------------------------------------------------------
static inline bool local_channel_mdl_branch_test(
    double c_minor,
    double c_parent,
    double eps_eff,
    double phi_disp,
    int n_branches,
    int n_tests
) {
    if (c_minor <= 0.0 || c_parent <= 0.0) return false;
    double mu0 = std::max(eps_eff * c_parent, 1e-6);
    if (c_minor <= mu0) return false;

    double llr = 0.0;
    if (phi_disp > 1e-6) {
        double r = 1.0 / phi_disp;
        double ll1 = c_minor * std::log(c_minor / (c_minor + r)) + r * std::log(r / (c_minor + r));
        double ll0 = c_minor * std::log(mu0 / (mu0 + r)) + r * std::log(r / (mu0 + r));
        llr = std::max(0.0, ll1 - ll0);
    } else {
        llr = c_minor * std::log(c_minor / mu0) - (c_minor - mu0);
    }
    double eps_c = std::max(eps_eff, 1e-6);
    double n_eff = (phi_disp > 1e-6) ? (c_parent / (1.0 + phi_disp * eps_c * c_parent)) : c_parent;
    double penalty = 0.5 * std::log(n_eff + 1.0)
                   + std::log(static_cast<double>(std::max(n_branches, 2)))
                   + std::log(static_cast<double>(std::max(n_tests, 1)));
    return (penalty - llr) < 0.0;
}

// ---------------------------------------------------------------------------
// 2. Helper functions: Path Inclusion, Effective Length, Sampling Kernel
// ---------------------------------------------------------------------------
static inline bool subpath_in_path(const std::vector<int>& sub, const std::vector<int>& full) {
    size_t m = sub.size(), n = full.size();
    if (m == 0 || m > n) return false;
    int first = sub[0];
    for (size_t i = 0; i + m <= n; ++i) {
        if (full[i] == first) {
            bool ok = true;
            for (size_t j = 1; j < m; ++j) {
                if (full[i + j] != sub[j]) { ok = false; break; }
            }
            if (ok) return true;
        }
    }
    return false;
}

static inline int find_node_idx(const std::vector<int>& full, int node) {
    for (size_t i = 0; i < full.size(); ++i) {
        if (full[i] == node) return static_cast<int>(i);
    }
    return -1;
}

static inline bool meu_compatible(const MEU& m, const std::vector<int>& full) {
    if (!subpath_in_path(m.path, full)) return false;
    if (!m.mate_path.empty()) {
        if (!subpath_in_path(m.mate_path, full)) return false;
        int i1 = find_node_idx(full, m.path[0]);
        int i2 = find_node_idx(full, m.mate_path[0]);
        if (i1 < 0 || i2 < 0 || i1 > i2) return false;
    }
    return true;
}


static inline double exp_interval_mass(double lo, double hi, double L_rem, double gamma) {
    if (hi <= lo) return 0.0;
    if (gamma <= 1e-9) return hi - lo;
    double w_lo = std::max(0.0, L_rem - hi);
    double w_hi = std::max(w_lo, L_rem - lo);
    return (std::exp(-gamma * w_lo) - std::exp(-gamma * w_hi)) / gamma;
}

static inline double overlap_delta(double len_bp) {
    return std::min(5.0, std::max(1.0, std::floor(len_bp * 0.5)));
}

static inline void build_path_cutpoints(
    const std::vector<int>& path,
    const std::vector<double>& lengths,
    std::vector<double>& S,
    std::vector<double>& c_cut,
    std::vector<double>& d_cut,
    int k_overlap = 0
) {
    size_t K = path.size();
    S.resize(K + 1);
    c_cut.resize(K + 1);
    d_cut.resize(K + 1);
    S[0] = 0.0;
    for (size_t j = 0; j < K; ++j) S[j + 1] = S[j] + lengths[path[j]];
    double Lp = S[K];
    c_cut[0] = 0.0; c_cut[K] = Lp;
    d_cut[0] = 0.0; d_cut[K] = Lp;
    for (size_t j = 1; j < K; ++j) {
        double lprev = S[j] - S[j - 1];
        double lcur = S[j + 1] - S[j];
        double dp = (k_overlap > 0) ? 0.5 : overlap_delta(lprev);
        double dc = (k_overlap > 0) ? 0.5 : overlap_delta(lcur);
        c_cut[j] = S[j] - std::min(dp, 0.5 * lprev);
        d_cut[j] = S[j] + std::min(dc, 0.5 * lcur);
    }
}

static inline int find_subpath_start(const std::vector<int>& sub, const std::vector<int>& full) {
    size_t m = sub.size(), n = full.size();
    if (m == 0 || m > n) return -1;
    int first = sub[0];
    for (size_t i = 0; i + m <= n; ++i) {
        if (full[i] == first) {
            bool ok = true;
            for (size_t j = 1; j < m; ++j) if (full[i + j] != sub[j]) { ok = false; break; }
            if (ok) return static_cast<int>(i);
        }
    }
    return -1;
}

// Exact partition-of-unity geometric compatibility probability P(MEU m | transcript p, channel F(f), gamma_3p)
static inline double geom_kernel_prob(
    const MEU& m,
    const std::vector<int>& path,
    const std::vector<double>& S,
    const std::vector<double>& c_cut,
    const std::vector<double>& d_cut,
    const ChannelModel& cm,
    double gamma
) {
    if (m.path.empty() || cm.bins.empty()) return 0.0;
    int a1 = find_subpath_start(m.path, path);
    if (a1 < 0) return 0.0;
    int K = static_cast<int>(path.size());
    int b1 = a1 + static_cast<int>(m.path.size()) - 1;
    double Lp = S[K];
    double prob = 0.0;
    if (m.mate_path.empty()) {
        bool is_full = (a1 == 0 && b1 == K - 1);
        for (const auto& bin : cm.bins) {
            double f = bin.len_bp;
            if (f >= Lp) {
                if (is_full) prob += bin.prob;
                continue;
            }
            double L_rem = Lp - f;
            double x_lo = std::max({0.0, c_cut[a1], d_cut[b1] - f});
            double x_hi = std::min({L_rem, c_cut[a1 + 1], d_cut[b1 + 1] - f});
            if (x_hi > x_lo) {
                double z = (gamma > 1e-9) ? (1.0 - std::exp(-gamma * L_rem)) / gamma : L_rem;
                prob += bin.prob * exp_interval_mass(x_lo, x_hi, L_rem, gamma) / std::max(z, 1e-12);
            }
        }
    } else {
        int a2 = find_subpath_start(m.mate_path, path);
        if (a2 < 0 || a1 > a2) return 0.0;
        int b2 = a2 + static_cast<int>(m.mate_path.size()) - 1;
        double r_len = cm.read_bp;
        double x1_lo_b = std::max(c_cut[a1], d_cut[b1] - r_len);
        double x1_hi_b = std::min(c_cut[a1 + 1], d_cut[b1 + 1] - r_len);
        double x2_lo_b = std::max(c_cut[a2], d_cut[b2] - r_len);
        double x2_hi_b = std::min(c_cut[a2 + 1], d_cut[b2 + 1] - r_len);
        if (x1_hi_b <= x1_lo_b || x2_hi_b <= x2_lo_b) return 0.0;
        for (const auto& bin : cm.bins) {
            double f = bin.len_bp;
            if (f <= r_len) continue;
            if (f >= Lp) {
                if (a1 == 0 && b2 == K - 1 && r_len > d_cut[b1] && r_len <= d_cut[b1 + 1] &&
                    (Lp - r_len) >= c_cut[a2] && (Lp - r_len) < c_cut[a2 + 1]) {
                    prob += bin.prob;
                }
                continue;
            }
            double L_rem = Lp - f;
            double shift = f - r_len;
            double x_lo = std::max({0.0, x1_lo_b, x2_lo_b - shift});
            double x_hi = std::min({L_rem, x1_hi_b, x2_hi_b - shift});
            if (x_hi > x_lo) {
                double z = (gamma > 1e-9) ? (1.0 - std::exp(-gamma * L_rem)) / gamma : L_rem;
                prob += bin.prob * exp_interval_mass(x_lo, x_hi, L_rem, gamma) / std::max(z, 1e-12);
            }
        }
    }
    return prob;
}

static inline double path_branch_bits(const SegmentDAG& dag, const std::vector<int>& path) {
    if (path.empty()) return 0.0;
    int n_starts = 0;
    for (int x : dag.is_start) n_starts += (x ? 1 : 0);
    double bits = std::log(static_cast<double>(std::max(n_starts, 1)));
    for (size_t i = 0; i + 1 < path.size(); ++i) {
        int u = path[i];
        int deg = static_cast<int>(dag.edges[u].size()) + (dag.is_end[u] ? 1 : 0);
        bits += std::log(static_cast<double>(std::max(deg, 1)));
    }
    int last = path.back();
    if (dag.is_end[last]) {
        int deg = static_cast<int>(dag.edges[last].size()) + 1;
        bits += std::log(static_cast<double>(std::max(deg, 1)));
    }
    return bits;
}

static inline double set_struct_bits(const SegmentDAG& dag, const std::vector<std::vector<int>>& paths) {
    if (paths.empty()) return 0.0;
    double loc_bits = std::log(std::max(dag.locus_len_bp, 100.0));
    std::set<std::pair<int, int>> uniq_br_edges;
    double bits = 0.0;
    for (const auto& p : paths) {
        bits += path_branch_bits(dag, p) + loc_bits;
        int n_br = 0;
        for (size_t i = 0; i + 1 < p.size(); ++i) {
            int u = p[i], v = p[i + 1];
            if (dag.edges[u].size() > 1 || dag.in_edges[v].size() > 1) {
                uniq_br_edges.insert({u, v});
                ++n_br;
            }
        }
        bits += static_cast<double>(n_br) * 0.5 * loc_bits;
    }
    bits += static_cast<double>(uniq_br_edges.size()) * loc_bits;
    return bits;
}

static inline double bg_null_prob(const SegmentDAG& dag, const MEU& m) {
    if (m.path.empty()) return 1e-6;
    double L_loc = std::max(dag.locus_len_bp, 200.0);
    double span_len = dag.lengths[m.path[0]];
    double base_p = std::min(0.95, std::max(span_len / L_loc, 1e-4));
    int n_jumps = std::max(0, static_cast<int>(m.path.size()) - 1) + (m.mate_path.empty() ? 0 : 1);
    if (n_jumps == 0) return base_p;
    double eps = std::max(dag.eps_hat, 1e-3);
    double p_jump = eps;
    double p = base_p;
    int cap = std::min(n_jumps, 4);
    for (int i = 0; i < cap; ++i) p *= p_jump;
    return std::max(p, 1e-15);
}

// ---------------------------------------------------------------------------
// 3. Local Channel-MDL Pruning + 3'-Decay Estimation
// ---------------------------------------------------------------------------
static void prune_dag_and_meus(
    const SegmentDAG& in_dag,
    const std::vector<MEU>& in_meus,
    SegmentDAG& out_dag,
    std::vector<MEU>& out_meus
) {
    int n = in_dag.n_nodes;
    std::vector<double> node_w(n, 0.0);
    std::map<std::pair<int, int>, double> edge_w;
    for (const auto& m : in_meus) {
        for (int v : m.path) node_w[v] += m.weight;
        for (size_t i = 0; i + 1 < m.path.size(); ++i) edge_w[{m.path[i], m.path[i + 1]}] += m.weight;
        for (int v : m.mate_path) node_w[v] += m.weight;
        for (size_t i = 0; i + 1 < m.mate_path.size(); ++i) edge_w[{m.mate_path[i], m.mate_path[i + 1]}] += m.weight;
    }

    int n_branch_edges = 0;
    for (int u = 0; u < n; ++u) {
        if (in_dag.edges[u].size() > 1) n_branch_edges += static_cast<int>(in_dag.edges[u].size()) - 1;
    }
    int n_tests = std::max(n_branch_edges, 1);

    out_dag = in_dag;
    out_dag.edges.assign(n, {});
    out_dag.in_edges.assign(n, {});
    std::set<std::pair<int, int>> pruned;

    for (int u = 0; u < n; ++u) {
        const auto& vs = in_dag.edges[u];
        if (vs.empty()) continue;
        double parent_w = 0.0;
        for (int v : vs) parent_w += edge_w[{u, v}];
        if (parent_w <= 0.0) continue;

        std::vector<int> sorted_vs = vs;
        std::sort(sorted_vs.begin(), sorted_vs.end(), [&](int a, int b) {
            double wa = edge_w[{u, a}], wb = edge_w[{u, b}];
            if (wa != wb) return wa > wb;
            return a < b;
        });
        int v_top = sorted_vs[0];
        double top_w = edge_w[{u, v_top}];
        if (top_w > 0.0) {
            out_dag.edges[u].push_back(v_top);
            out_dag.in_edges[v_top].push_back(u);
        }
        for (size_t k = 1; k < sorted_vs.size(); ++k) {
            int v = sorted_vs[k];
            double w_e = edge_w[{u, v}];
            if (w_e <= 0.0) {
                pruned.insert({u, v});
                continue;
            }
            if (local_channel_mdl_branch_test(
                    w_e, top_w + w_e, std::max(in_dag.eps_hat, 1e-4),
                    in_dag.phi_disp, std::max(static_cast<int>(vs.size()), 2), n_tests)) {
                out_dag.edges[u].push_back(v);
                out_dag.in_edges[v].push_back(u);
            } else {
                pruned.insert({u, v});
            }
        }
        std::sort(out_dag.edges[u].begin(), out_dag.edges[u].end());
    }
    for (int v = 0; v < n; ++v) std::sort(out_dag.in_edges[v].begin(), out_dag.in_edges[v].end());

    out_meus.clear();
    out_meus.reserve(in_meus.size());
    out_dag.node_counts.assign(n, 0.0);
    out_dag.edge_counts.clear();
    for (const auto& m : in_meus) {
        bool bad = false;
        for (size_t i = 0; i + 1 < m.path.size(); ++i) {
            if (pruned.count({m.path[i], m.path[i + 1]})) { bad = true; break; }
        }
        if (!bad) {
            for (size_t i = 0; i + 1 < m.mate_path.size(); ++i) {
                if (pruned.count({m.mate_path[i], m.mate_path[i + 1]})) { bad = true; break; }
            }
        }
        if (!bad) {
            out_meus.push_back(m);
            for (int v : m.path) out_dag.node_counts[v] += m.weight;
            for (size_t i = 0; i + 1 < m.path.size(); ++i) out_dag.edge_counts[{m.path[i], m.path[i + 1]}] += m.weight;
            for (int v : m.mate_path) out_dag.node_counts[v] += m.weight;
            for (size_t i = 0; i + 1 < m.mate_path.size(); ++i) out_dag.edge_counts[{m.mate_path[i], m.mate_path[i + 1]}] += m.weight;
        }
    }
    for (int u = 0; u < n; ++u) {
        if (out_dag.node_counts[u] <= 0.0) {
            out_dag.is_start[u] = 0;
            out_dag.is_end[u] = 0;
        }
    }
}

static double estimate_3p_gamma(const SegmentDAG& dag) {
    int n = dag.n_nodes;
    if (n < 2) return 0.0;
    std::vector<double> dist3(n, 0.0);
    for (int u = n - 1; u >= 0; --u) {
        double md = 0.0;
        for (int v : dag.edges[u]) {
            md = std::max(md, dist3[v] + dag.lengths[v]);
        }
        dist3[u] = md;
    }
    std::vector<double> xs, ys;
    for (int u = 0; u < n; ++u) {
        if (dag.in_edges[u].size() <= 1 && dag.edges[u].size() <= 1 &&
            dag.node_counts[u] >= 5.0 && dag.lengths[u] >= 30.0) {
            double dens = dag.node_counts[u] / std::max(dag.lengths[u], 1.0);
            xs.push_back(dist3[u] + 0.5 * dag.lengths[u]);
            ys.push_back(std::log(std::max(dens, 1e-6)));
        }
    }
    if (xs.size() < 2) return 0.0;
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < xs.size(); ++i) { mx += xs[i]; my += ys[i]; }
    mx /= xs.size(); my /= ys.size();
    double vxx = 0.0, vxy = 0.0;
    for (size_t i = 0; i < xs.size(); ++i) {
        double dx = xs[i] - mx;
        vxx += dx * dx;
        vxy += dx * (ys[i] - my);
    }
    if (vxx < 100.0 * xs.size()) return 0.0;
    double slope = vxy / vxx;
    return std::max(0.0, std::min(-slope, 0.005));
}

// ---------------------------------------------------------------------------
// 4. Symmetric Positive-Definite Log-Det via Cholesky (for exact Fisher-Laplace NML)
// ---------------------------------------------------------------------------
static double spd_logdet(const std::vector<double>& A, int k) {
    if (k <= 0) return 0.0;
    std::vector<double> L(k * k, 0.0);
    double ld = 0.0;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * k + j];
            for (int p = 0; p < j; ++p) sum -= L[i * k + p] * L[j * k + p];
            if (i == j) {
                if (sum <= 1e-12) return -1.0;
                double d = std::sqrt(sum);
                L[i * k + j] = d;
                ld += 2.0 * std::log(d);
            } else {
                L[i * k + j] = sum / L[j * k + j];
            }
        }
    }
    return ld;
}

// ---------------------------------------------------------------------------
// 5. Full-Space Poisson/NB EM + Fisher-Laplace MDL + Dinkelbach Pricing DP
// ---------------------------------------------------------------------------
static void fit_fullspace_em(
    const std::vector<std::vector<double>>& K_cols,
    const std::vector<double>& y,
    const std::vector<double>& lam0,
    std::vector<double>& theta,
    double& theta0,
    double phi_disp = 0.0
) {
    size_t M = y.size();
    size_t P = K_cols.size();
    double total_y = 0.0;
    for (double v : y) total_y += v;
    bool use_nb = (phi_disp > 1e-6);
    if (P == 0 && !use_nb) {
        theta.clear();
        theta0 = total_y;
        return;
    }
    theta.assign(P, total_y / static_cast<double>(P + 1));
    theta0 = (P == 0) ? std::max(total_y, 1e-3) : std::max(total_y * 0.01, 1e-3);

    double r = use_nb ? (1.0 / phi_disp) : 0.0;
    std::vector<double> u_j(P, 0.0);
    double u0 = 0.0;
    if (use_nb) {
        double sl0 = 0.0;
        for (size_t i = 0; i < M; ++i) sl0 += lam0[i];
        u0 = std::max(0.0, 1.0 - std::min(1.0, sl0));
        for (size_t j = 0; j < P; ++j) {
            double cs = 0.0;
            for (size_t i = 0; i < M; ++i) cs += K_cols[j][i];
            u_j[j] = std::max(0.0, 1.0 - cs);
        }
    }

    std::vector<double> ratio(M, 0.0), dw(M, 0.0);
    for (int it = 0; it < 120; ++it) {
        for (size_t i = 0; i < M; ++i) {
            double lam = theta0 * lam0[i];
            for (size_t j = 0; j < P; ++j) lam += K_cols[j][i] * theta[j];
            double ls = std::max(lam, 1e-15);
            ratio[i] = y[i] / ls;
            if (use_nb) dw[i] = (y[i] + r) / (ls + r);
        }
        double diff = 0.0;
        for (size_t j = 0; j < P; ++j) {
            double dot = 0.0, den = 1.0;
            const auto& col = K_cols[j];
            if (use_nb) {
                double dsum = 0.0;
                for (size_t i = 0; i < M; ++i) { dot += col[i] * ratio[i]; dsum += col[i] * dw[i]; }
                den = std::max(dsum + u_j[j], 1e-15);
            } else {
                for (size_t i = 0; i < M; ++i) dot += col[i] * ratio[i];
            }
            double nt = theta[j] * (dot / den);
            diff = std::max(diff, std::abs(nt - theta[j]));
            theta[j] = nt;
        }
        double dot0 = 0.0, den0 = 1.0;
        if (use_nb) {
            double dsum0 = 0.0;
            for (size_t i = 0; i < M; ++i) { dot0 += lam0[i] * ratio[i]; dsum0 += lam0[i] * dw[i]; }
            den0 = std::max(dsum0 + u0, 1e-15);
        } else {
            for (size_t i = 0; i < M; ++i) dot0 += lam0[i] * ratio[i];
        }
        double nt0 = theta0 * (dot0 / den0);
        diff += std::abs(nt0 - theta0);
        theta0 = nt0;
        if (diff < 1e-7 * std::max(1.0, total_y)) break;
    }
}

static double fullspace_mdl(
    const SegmentDAG& dag,
    const std::vector<std::vector<int>>& paths,
    const std::vector<std::vector<double>>& K_cols,
    const std::vector<double>& y,
    const std::vector<double>& lam0,
    const std::vector<double>& theta,
    double theta0
) {
    size_t M = y.size();
    size_t P = paths.size();
    double W_loc = 0.0;
    for (double v : y) W_loc += v;
    W_loc = std::max(W_loc, 2.0);

    std::vector<double> lam(M, 0.0);
    double sum_lam0 = 0.0;
    for (size_t i = 0; i < M; ++i) {
        double l = theta0 * lam0[i];
        sum_lam0 += lam0[i];
        for (size_t j = 0; j < P; ++j) l += K_cols[j][i] * theta[j];
        lam[i] = std::max(l, 1e-15);
    }

    double ll = 0.0;
    if (dag.phi_disp > 1e-6) {
        double r = 1.0 / dag.phi_disp;
        double ll_obs = 0.0;
        for (size_t i = 0; i < M; ++i) {
            ll_obs += y[i] * std::log(lam[i] / (lam[i] + r)) + r * std::log(r / (lam[i] + r));
        }
        double unobs_mass = theta0 * std::max(0.0, 1.0 - std::min(1.0, sum_lam0));
        for (size_t j = 0; j < P; ++j) {
            double cs = 0.0;
            for (size_t i = 0; i < M; ++i) cs += K_cols[j][i];
            unobs_mass += std::max(0.0, 1.0 - cs) * theta[j];
        }
        ll = ll_obs - std::max(0.0, unobs_mass);
    } else {
        double sum_th = 0.0;
        for (double t : theta) sum_th += t;
        for (size_t i = 0; i < M; ++i) ll += y[i] * std::log(lam[i]);
        ll -= (theta0 + sum_th);
    }

    double nll = -ll;
    if (P == 0) return nll;

    double struct_cost = set_struct_bits(dag, paths);

    // Exact Fisher-Laplace NML complexity: 0.5 * logdet(diag(theta) * FIM * diag(theta) + I)
    // (O(P*M) diagonal guard when P > 64 prevents O(P^3 + P^2*M) blowup on giant multi-isoform loci)
    std::vector<double> ef_w(M, 0.0);
    for (size_t i = 0; i < M; ++i) {
        ef_w[i] = 1.0 / std::max(lam[i] * (1.0 + dag.phi_disp * lam[i]), 1e-12);
    }
    int k = static_cast<int>(P);
    double ld = -1.0;
    if (k <= 64) {
        std::vector<double> FIM_sc(k * k, 0.0);
        for (int a = 0; a < k; ++a) {
            for (int b = a; b < k; ++b) {
                double s = 0.0;
                const auto& ca = K_cols[a];
                const auto& cb = K_cols[b];
                for (size_t i = 0; i < M; ++i) s += ef_w[i] * ca[i] * cb[i];
                double v = s * theta[a] * theta[b];
                FIM_sc[a * k + b] = v;
                FIM_sc[b * k + a] = v;
            }
            FIM_sc[a * k + a] += 1.0;
        }
        ld = spd_logdet(FIM_sc, k);
    } else {
        ld = 0.0;
        for (int a = 0; a < k; ++a) {
            double s = 0.0;
            const auto& ca = K_cols[a];
            for (size_t i = 0; i < M; ++i) s += ef_w[i] * ca[i] * ca[i];
            ld += std::log(1.0 + s * theta[a] * theta[a]);
        }
    }
    double bic_fallback = 0.5 * static_cast<double>(P) * std::log(std::max(W_loc, std::exp(1.0)));
    double nml_comp = (ld >= 0.0) ? (0.5 * ld) : bic_fallback;
    return nll + struct_cost + nml_comp;
}

struct VecHash {
    size_t operator()(const std::vector<int>& v) const noexcept {
        size_t h = 1469598103934665603ULL;
        for (int x : v) {
            h ^= static_cast<size_t>(x) + 0x9e3779b97f4a7c15ULL;
            h *= 1099511628211ULL;
        }
        return h;
    }
};


// Flat Integer-Array Prefix-Trie / Aho-Corasick Subpath Automaton (ZERO heap allocations in DP inner loop!)
struct SubpathAutomaton {
    int n_nodes = 0;
    int n_states = 0;
    std::vector<int> state_node;                      // DAG node u associated with automaton state s
    std::vector<int> root_state;                      // single-node state ID for each DAG node u
    std::vector<std::vector<int>> states_at_node;     // list of automaton states at DAG node u
    std::vector<std::vector<std::pair<int, int>>> transitions;  // state s -> [(v, next_state)]
    std::vector<std::vector<std::pair<int, double>>> match_classes; // state s -> [(class_idx, weight * span_len)]

    struct PairedInfo { std::vector<int> p1, p2; double base_w; int cls_idx; };
    std::vector<PairedInfo> paired_list;

    void build(
        const SegmentDAG& dag,
        const std::vector<MEU>& classes,
        const std::map<uint8_t, ChannelModel>& eff_ch_models
    ) {
        n_nodes = dag.n_nodes;
        root_state.assign(n_nodes, -1);
        states_at_node.assign(n_nodes, {});

        // Collect all unique observed subpath suffixes (capped at length 12 for bounded O(|E|) automaton size!)
        // Every state represents a tracked suffix tuple ending at DAG node u.
        std::unordered_map<std::vector<int>, int, VecHash> tuple_to_id;
        std::vector<std::vector<int>> id_to_tuple;

        auto get_or_add = [&](const std::vector<int>& tup) -> int {
            auto it = tuple_to_id.find(tup);
            if (it != tuple_to_id.end()) return it->second;
            int sid = static_cast<int>(id_to_tuple.size());
            tuple_to_id.emplace(tup, sid);
            id_to_tuple.push_back(tup);
            int u = tup.back();
            state_node.push_back(u);
            states_at_node[u].push_back(sid);
            return sid;
        };

        for (int u = 0; u < n_nodes; ++u) {
            root_state[u] = get_or_add({u});
        }

        // Insert prefixes of all single-path observed subpaths (tail up to length 6)
        std::vector<std::pair<std::vector<int>, std::pair<int, double>>> obs_subpaths;
        for (size_t idx = 0; idx < classes.size(); ++idx) {
            const auto& m = classes[idx];
            auto ch_it = eff_ch_models.find(m.channel_id);
            double ch_span_bp = (ch_it != eff_ch_models.end()) ? ch_it->second.read_bp : 150.0;
            double sl = (m.path.size() == 1)
                ? dag.lengths[m.path[0]]
                : std::min(ch_span_bp, dag.lengths[m.path.front()] + dag.lengths[m.path.back()]);
            double bw = m.weight * sl;
            if (!m.mate_path.empty()) {
                paired_list.push_back({m.path, m.mate_path, bw, static_cast<int>(idx)});
            } else {
                // Keep exact subpath up to length 6 (longer subpaths are tracked by their overlapping 6-node windows + exact match)
                size_t len = m.path.size();
                size_t cap = std::min<size_t>(len, 12);
                std::vector<int> key(m.path.end() - cap, m.path.end());
                std::vector<int> pref;
                pref.reserve(cap);
                for (int x : key) {
                    pref.push_back(x);
                    get_or_add(pref);
                }
                obs_subpaths.push_back({std::move(key), {static_cast<int>(idx), bw}});
            }
        }

        n_states = static_cast<int>(id_to_tuple.size());
        match_classes.assign(n_states, {});
        transitions.assign(n_states, {});

        // Map exact observed subpath keys to their terminal states, then propagate matches down suffix links!
        std::unordered_map<int, std::vector<std::pair<int, double>>> direct_matches;
        for (const auto& kv : obs_subpaths) {
            int sid = tuple_to_id[kv.first];
            direct_matches[sid].push_back(kv.second);
        }
        // For every state s with tuple T, collect all direct_matches of every suffix of T!
        for (int s = 0; s < n_states; ++s) {
            const auto& tup = id_to_tuple[s];
            for (size_t st = 0; st < tup.size(); ++st) {
                std::vector<int> suf(tup.begin() + st, tup.end());
                auto it = tuple_to_id.find(suf);
                if (it != tuple_to_id.end()) {
                    auto dm = direct_matches.find(it->second);
                    if (dm != direct_matches.end()) {
                        for (const auto& p : dm->second) match_classes[s].push_back(p);
                    }
                }
            }
        }

        // Precompute exact transitions (s -> (v, next_s)) ONCE!
        for (int s = 0; s < n_states; ++s) {
            int u = state_node[s];
            const auto& tup = id_to_tuple[s];
            for (int v : dag.edges[u]) {
                // Find longest suffix of (tup + v) present in tuple_to_id
                std::vector<int> ext;
                ext.reserve(tup.size() + 1);
                ext.insert(ext.end(), tup.begin(), tup.end());
                ext.push_back(v);
                int ns = root_state[v];
                size_t st0 = (ext.size() > 12) ? (ext.size() - 12) : 0;
                for (size_t st = st0; st < ext.size(); ++st) {
                    std::vector<int> cand(ext.begin() + st, ext.end());
                    auto it = tuple_to_id.find(cand);
                    if (it != tuple_to_id.end()) { ns = it->second; break; }
                }
                transitions[s].push_back({v, ns});
            }
        }
    }
};

static std::pair<std::vector<int>, double> dinkelbach_pricing_dp_fast(
    const SegmentDAG& dag,
    const SubpathAutomaton& aut,
    const std::vector<double>& ratios,
    const std::set<std::vector<int>>& existing
) {
    int n = dag.n_nodes;
    int S = aut.n_states;
    double gamma = dag.gamma_3p;

    std::vector<double> node_z0(n, 0.0), node_decay(n, 1.0);
    for (int u = 0; u < n; ++u) {
        double lv = dag.lengths[u];
        if (gamma > 1e-9) {
            node_z0[u] = (1.0 - std::exp(-gamma * lv)) / gamma;
            node_decay[u] = std::exp(-gamma * lv);
        } else {
            node_z0[u] = lv;
            node_decay[u] = 1.0;
        }
    }

    // Precompute scalar gain per automaton state ONCE per CG iteration! (O(sum |matches|))
    std::vector<double> state_gain(S, 0.0);
    for (int s = 0; s < S; ++s) {
        double g = 0.0;
        for (const auto& kv : aut.match_classes[s]) {
            double r = ratios[kv.first];
            if (r > 0.0) g += kv.second * r;
        }
        state_gain[s] = g;
    }

    std::vector<double> dp_sc(S), dp_n(S), dp_z(S);
    std::vector<int> dp_prev(S);

    auto reconstruct = [&](int end_s) -> std::vector<int> {
        std::vector<int> path;
        int cur = end_s;
        int guard = 0;
        while (cur >= 0 && guard++ <= n + 2) {
            path.push_back(aut.state_node[cur]);
            cur = dp_prev[cur];
        }
        std::reverse(path.begin(), path.end());
        return path;
    };

    double tau = 0.0;
    std::vector<int> best_path;
    double best_ratio = -1e18;

    for (int it = 0; it < 6; ++it) {
        std::fill(dp_sc.begin(), dp_sc.end(), -1e18);
        std::fill(dp_prev.begin(), dp_prev.end(), -1);

        for (int u = 0; u < n; ++u) {
            if (dag.is_start[u]) {
                int s0 = aut.root_state[u];
                double nv = state_gain[s0];
                double zv = node_z0[u];
                dp_sc[s0] = nv - tau * zv;
                dp_n[s0] = nv;
                dp_z[s0] = zv;
                dp_prev[s0] = -1;
            }
        }

        // Pure flat integer-array forward sweep in topological node order u = 0..n-1 (ZERO heap allocations!)
        for (int u = 0; u < n; ++u) {
            for (int s : aut.states_at_node[u]) {
                if (dp_sc[s] <= -1e17) continue;
                double nu = dp_n[s], zu = dp_z[s];
                for (const auto& tr : aut.transitions[s]) {
                    int v = tr.first;
                    int ns = tr.second;
                    double dec = node_decay[v];
                    double new_n = nu * dec + state_gain[ns];
                    double new_z = zu * dec + node_z0[v];
                    double new_sc = new_n - tau * new_z;
                    if (new_sc > dp_sc[ns]) {
                        dp_sc[ns] = new_sc;
                        dp_n[ns] = new_n;
                        dp_z[ns] = new_z;
                        dp_prev[ns] = s;
                    }
                }
            }
        }

        std::vector<int> cand_best;
        double cand_obj = -1e18;
        double cand_ratio = -1e18;
        for (int u = 0; u < n; ++u) {
            if (!dag.is_end[u]) continue;
            for (int s : aut.states_at_node[u]) {
                if (dp_sc[s] <= -1e17) continue;
                std::vector<int> pt = reconstruct(s);
                if (existing.count(pt)) continue;
                double nv = dp_n[s], zv = dp_z[s];
                if (!aut.paired_list.empty()) {
                    for (const auto& pb : aut.paired_list) {
                        double r = ratios[pb.cls_idx];
                        if (r <= 0.0) continue;
                        MEU tmp{pb.p1, pb.p2, 1.0};
                        if (meu_compatible(tmp, pt)) {
                            int idx_l = find_node_idx(pt, pb.p2.back());
                            double d3 = 0.0;
                            for (size_t j = static_cast<size_t>(idx_l + 1); j < pt.size(); ++j) d3 += dag.lengths[pt[j]];
                            nv += (pb.base_w * r) * (gamma > 1e-9 ? std::exp(-gamma * d3) : 1.0);
                        }
                    }
                }
                double sc = nv - tau * zv;
                if (sc > cand_obj) {
                    cand_obj = sc;
                    cand_best = std::move(pt);
                    cand_ratio = nv / std::max(zv, 1e-12);
                }
            }
        }
        if (cand_best.empty()) break;
        if (cand_ratio > best_ratio) {
            best_ratio = cand_ratio;
            best_path = cand_best;
        }
        if (std::abs(cand_ratio - tau) < 1e-6 || cand_obj <= 1e-7) break;
        tau = cand_ratio;
    }

    return {best_path, best_ratio - 1.0};
}

// ---------------------------------------------------------------------------
// 6. Bridge-Swap Fisher Identifiability Audit (Z_phase^2 == 0 check)
// ---------------------------------------------------------------------------
static std::vector<int> detect_unphased_bridges(
    const std::vector<std::vector<int>>& paths,
    const std::vector<MEU>& classes
) {
    if (paths.size() < 2) return {};
    std::set<int> unphased;
    for (size_t i = 0; i < paths.size(); ++i) {
        for (size_t j = i + 1; j < paths.size(); ++j) {
            const auto& p1 = paths[i];
            const auto& p2 = paths[j];
            for (size_t i1 = 1; i1 + 1 < p1.size(); ++i1) {
                int b = p1[i1];
                int i2 = find_node_idx(p2, b);
                if (i2 <= 0 || i2 + 1 >= static_cast<int>(p2.size())) continue;
                std::vector<int> pre1(p1.begin(), p1.begin() + i1);
                std::vector<int> pre2(p2.begin(), p2.begin() + i2);
                std::vector<int> suf1(p1.begin() + i1 + 1, p1.end());
                std::vector<int> suf2(p2.begin() + i2 + 1, p2.end());
                if (pre1 == pre2 || suf1 == suf2) continue;
                // If BOTH swapped paths q1=(pre1+b+suf2) and q2=(pre2+b+suf1) are already in `paths`,
                // all 4 combinations are present -> zero pairing ambiguity!
                std::vector<int> q1(p1.begin(), p1.begin() + i1);
                q1.insert(q1.end(), p2.begin() + i2, p2.end());
                std::vector<int> q2(p2.begin(), p2.begin() + i2);
                q2.insert(q2.end(), p1.begin() + i1, p1.end());
                bool has_q1 = false, has_q2 = false;
                for (const auto& pp : paths) {
                    if (pp == q1) has_q1 = true;
                    if (pp == q2) has_q2 = true;
                }
                if (has_q1 && has_q2) continue;

                std::set<int> s_pre1(pre1.begin(), pre1.end()), s_pre2(pre2.begin(), pre2.end());
                std::set<int> s_suf1(suf1.begin(), suf1.end()), s_suf2(suf2.begin(), suf2.end());
                std::set<int> exc_pre, exc_suf;
                for (int x : s_pre1) if (!s_pre2.count(x)) exc_pre.insert(x);
                for (int x : s_pre2) if (!s_pre1.count(x)) exc_pre.insert(x);
                for (int x : s_suf1) if (!s_suf2.count(x)) exc_suf.insert(x);
                for (int x : s_suf2) if (!s_suf1.count(x)) exc_suf.insert(x);

                double w_active = 0.0, w_swapped = 0.0;
                for (const auto& m : classes) {
                    bool hit_ep = false, hit_es = false;
                    auto scan = [&](const std::vector<int>& v) {
                        for (int x : v) {
                            if (exc_pre.count(x)) hit_ep = true;
                            if (exc_suf.count(x)) hit_es = true;
                        }
                    };
                    scan(m.path);
                    scan(m.mate_path);
                    if (!(hit_ep && hit_es)) continue;
                    bool c_act = meu_compatible(m, p1) || meu_compatible(m, p2);
                    bool c_swp = meu_compatible(m, q1) || meu_compatible(m, q2);
                    if (c_act && !c_swp) {
                        w_active += m.weight;
                    } else if (c_swp && !c_act) {
                        // Only counts against (p1, p2) if NOT already explained by another active isoform!
                        bool other_act = false;
                        for (size_t k = 0; k < paths.size(); ++k) {
                            if (k != i && k != j && meu_compatible(m, paths[k])) { other_act = true; break; }
                        }
                        if (!other_act) w_swapped += m.weight;
                    }
                }
                double w_tot = w_active + w_swapped;
                double z_phase_sq = 0.0;
                if (w_tot > 0.0 && w_active > w_swapped) {
                    double p_hat = w_active / w_tot;
                    if (p_hat > 0.5) {
                        z_phase_sq = 2.0 * (
                            w_active * std::log(2.0 * p_hat) +
                            (w_swapped > 0.0 ? w_swapped * std::log(2.0 * (1.0 - p_hat)) : 0.0)
                        );
                    }
                }
                if (z_phase_sq < 6.635) {
                    unphased.insert(b);
                }
            }
        }
    }
    return std::vector<int>(unphased.begin(), unphased.end());
}

// ---------------------------------------------------------------------------
// 7. Unified Core Locus Solver (ONE mathematical core for Ref-Guided & De Novo!)
// ---------------------------------------------------------------------------

static bool phase_bridge_cross_cell_matrix(
    const std::vector<std::vector<double>>& X,
    const std::vector<std::vector<double>>& Y,
    const std::vector<uint32_t>& cell_ids,
    double alpha_bonf,
    std::vector<std::vector<double>>& M_best
) {
    (void)cell_ids;
    const int nv = static_cast<int>(X.size());
    if (nv < 5) return false;
    const int Dp = static_cast<int>(X[0].size());
    const int Ds = static_cast<int>(Y[0].size());
    if (Dp < 2 || Ds < 2) return false;
    std::vector<double> np_c(nv, 0.0), ns_c(nv, 0.0);
    std::vector<double> p_bar(Dp, 0.0), q_bar(Ds, 0.0);
    double tot_p = 0.0, tot_q = 0.0;
    for (int i = 0; i < nv; ++i) {
        for (int j = 0; j < Dp; ++j) { np_c[i] += X[i][j]; p_bar[j] += X[i][j]; }
        for (int k = 0; k < Ds; ++k) { ns_c[i] += Y[i][k]; q_bar[k] += Y[i][k]; }
        tot_p += np_c[i]; tot_q += ns_c[i];
    }
    for (int j = 0; j < Dp; ++j) p_bar[j] /= std::max(tot_p, 1.0);
    for (int k = 0; k < Ds; ++k) q_bar[k] /= std::max(tot_q, 1.0);
    int nz_p = 0, nz_q = 0;
    for (int j = 0; j < Dp; ++j) if (p_bar[j] > 1e-4) ++nz_p;
    for (int k = 0; k < Ds; ++k) if (q_bar[k] > 1e-4) ++nz_q;
    if (nz_p < 2 || nz_q < 2) return false;
    M_best.clear();
                // Depth-stratified exchangeable permutation on centered cell proportions (immune to heavy-tailed depth heterogeneity!)
                std::vector<std::vector<double>> Xc(nv, std::vector<double>(Dp, 0.0));
                std::vector<std::vector<double>> Yc(nv, std::vector<double>(Ds, 0.0));
                std::vector<double> p_mean_c(Dp, 0.0), q_mean_c(Ds, 0.0);
                for (int i = 0; i < nv; ++i) {
                    for (int j = 0; j < Dp; ++j) p_mean_c[j] += X[i][j] / np_c[i];
                    for (int k = 0; k < Ds; ++k) q_mean_c[k] += Y[i][k] / ns_c[i];
                }
                for (int j = 0; j < Dp; ++j) p_mean_c[j] /= nv;
                for (int k = 0; k < Ds; ++k) q_mean_c[k] /= nv;
                for (int i = 0; i < nv; ++i) {
                    for (int j = 0; j < Dp; ++j) Xc[i][j] = (X[i][j] / np_c[i]) - p_mean_c[j];
                    for (int k = 0; k < Ds; ++k) Yc[i][k] = (Y[i][k] / ns_c[i]) - q_mean_c[k];
                }
                // Exact zero-RNG, order-invariant, heteroscedasticity-robust cross-cell independence test:
                // Because within-cell proportions Xc, Yc are globally mean-zero regardless of cell depth under H0,
                // we never subtract narrow depth-stratum means (which destroys power under differential expression).
                // (1) For nv <= 8 (nv! <= 40,320): exact complete global permutation enumeration (0 RNG).
                // (2) For nv > 8: conservative max of (a) global Kazi-Aoual (1995) 4th-moment Beta permutation tail
                //     (exact for finite-sample kurtosis & single-cell outliers) and (b) MacKinnon-White HC3
                //     heteroscedasticity-consistent multivariate Wald F-test on V = U B + E (exact under arbitrary
                //     Pareto/LogNormal depth heteroscedasticity & cell-level overdispersion, full power under DE).
                auto betainc_reg = [](double a, double b, double x) -> double {
                    if (x <= 0.0) return 0.0;
                    if (x >= 1.0) return 1.0;
                    auto betacf = [](double aa, double bb, double xx) -> double {
                        constexpr int MAXIT = 200;
                        constexpr double EPS = 3e-14, FPMIN = 1e-30;
                        double qab = aa + bb, qap = aa + 1.0, qam = aa - 1.0;
                        double c = 1.0, d = 1.0 - qab * xx / qap;
                        if (std::fabs(d) < FPMIN) d = FPMIN;
                        d = 1.0 / d;
                        double h = d;
                        for (int m = 1; m <= MAXIT; ++m) {
                            int m2 = 2 * m;
                            double dm = static_cast<double>(m);
                            double num1 = dm * (bb - dm) * xx / ((qam + m2) * (aa + m2));
                            d = 1.0 + num1 * d; if (std::fabs(d) < FPMIN) d = FPMIN;
                            c = 1.0 + num1 / c; if (std::fabs(c) < FPMIN) c = FPMIN;
                            d = 1.0 / d; h *= d * c;
                            double num2 = -(aa + dm) * (qab + dm) * xx / ((aa + m2) * (qap + m2));
                            d = 1.0 + num2 * d; if (std::fabs(d) < FPMIN) d = FPMIN;
                            c = 1.0 + num2 / c; if (std::fabs(c) < FPMIN) c = FPMIN;
                            d = 1.0 / d;
                            double del = d * c; h *= del;
                            if (std::fabs(del - 1.0) < EPS) break;
                        }
                        return h;
                    };
                    double bt = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log(1.0 - x));
                    if (x < (a + 1.0) / (a + b + 2.0)) return std::max(0.0, std::min(1.0, bt * betacf(a, b, x) / a));
                    return std::max(0.0, std::min(1.0, 1.0 - bt * betacf(b, a, 1.0 - x) / b));
                };

                // Cyclic Jacobi symmetric eigensolver (exact active-subspace mirror of np.linalg.eigh)
                auto sym_eigh = [](int dim, const std::vector<double>& A, std::vector<double>& evals, std::vector<double>& Q) {
                    std::vector<double> M(dim * dim, 0.0);
                    Q.assign(dim * dim, 0.0);
                    for (int i = 0; i < dim; ++i) {
                        Q[i * dim + i] = 1.0;
                        for (int j = 0; j < dim; ++j)
                            M[i * dim + j] = 0.5 * (A[i * dim + j] + A[j * dim + i]);
                    }
                    double scale = 0.0;
                    for (int i = 0; i < dim; ++i) scale += std::fabs(M[i * dim + i]);
                    if (scale > 0.0) {
                        const double eps_off = 1e-14 * scale;
                        for (int sweep = 0; sweep < 100; ++sweep) {
                            double max_off = 0.0;
                            for (int p = 0; p < dim; ++p) {
                                for (int q = p + 1; q < dim; ++q) {
                                    double apq = M[p * dim + q];
                                    double aabs = std::fabs(apq);
                                    if (aabs > max_off) max_off = aabs;
                                    if (aabs <= eps_off) continue;
                                    double app = M[p * dim + p], aqq = M[q * dim + q];
                                    double tau = (aqq - app) / (2.0 * apq);
                                    double t = (tau >= 0.0)
                                        ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                                    double c = 1.0 / std::sqrt(1.0 + t * t);
                                    double s = t * c;
                                    M[p * dim + p] = app - t * apq;
                                    M[q * dim + q] = aqq + t * apq;
                                    M[p * dim + q] = M[q * dim + p] = 0.0;
                                    for (int k = 0; k < dim; ++k) {
                                        if (k == p || k == q) continue;
                                        double mkp = M[k * dim + p], mkq = M[k * dim + q];
                                        M[k * dim + p] = M[p * dim + k] = c * mkp - s * mkq;
                                        M[k * dim + q] = M[q * dim + k] = s * mkp + c * mkq;
                                    }
                                    for (int k = 0; k < dim; ++k) {
                                        double qkp = Q[k * dim + p], qkq = Q[k * dim + q];
                                        Q[k * dim + p] = c * qkp - s * qkq;
                                        Q[k * dim + q] = s * qkp + c * qkq;
                                    }
                                }
                            }
                            if (max_off <= eps_off) break;
                        }
                    }
                    evals.resize(dim);
                    for (int i = 0; i < dim; ++i) evals[i] = M[i * dim + i];
                };

                double p_val = 1.0;
                if (nv <= 8) {
                    auto eval_stat = [&](const std::vector<int>& perm_v) -> double {
                        double s2 = 0.0;
                        for (int j = 0; j < Dp; ++j) {
                            for (int k = 0; k < Ds; ++k) {
                                double c = 0.0;
                                for (int i = 0; i < nv; ++i) c += Xc[i][j] * Yc[perm_v[i]][k];
                                s2 += c * c;
                            }
                        }
                        return s2;
                    };
                    std::vector<int> perm_v(nv);
                    std::iota(perm_v.begin(), perm_v.end(), 0);
                    double obs_s = eval_stat(perm_v);
                    if (obs_s > 1e-18) {
                        uint64_t exceed = 0, total_c = 0;
                        do {
                            ++total_c;
                            if (eval_stat(perm_v) >= obs_s - 1e-12) ++exceed;
                        } while (std::next_permutation(perm_v.begin(), perm_v.end()));
                        p_val = (total_c > 0) ? (static_cast<double>(exceed) / static_cast<double>(total_c)) : 1.0;
                    }
                } else {
                    // (a) Global unstratified Kazi-Aoual (1995) 4th-moment Beta permutation tail
                    double p_perm = 1.0;
                    std::vector<double> A_g(Dp * Dp, 0.0), B_g(Ds * Ds, 0.0), C_obs(Dp * Ds, 0.0);
                    double dX = 0.0, dY = 0.0;
                    for (int i = 0; i < nv; ++i) {
                        double rx2 = 0.0, ry2 = 0.0;
                        for (int j = 0; j < Dp; ++j) {
                            double xij = Xc[i][j];
                            rx2 += xij * xij;
                            for (int j2 = 0; j2 < Dp; ++j2) A_g[j * Dp + j2] += xij * Xc[i][j2];
                            for (int k = 0; k < Ds; ++k) C_obs[j * Ds + k] += xij * Yc[i][k];
                        }
                        for (int k = 0; k < Ds; ++k) {
                            double yik = Yc[i][k];
                            ry2 += yik * yik;
                            for (int k2 = 0; k2 < Ds; ++k2) B_g[k * Ds + k2] += yik * Yc[i][k2];
                        }
                        dX += rx2 * rx2;
                        dY += ry2 * ry2;
                    }
                    double obs_stat = 0.0;
                    for (double v : C_obs) obs_stat += v * v;
                    double A1 = 0.0, B1 = 0.0, A2 = 0.0, B2 = 0.0;
                    for (int j = 0; j < Dp; ++j) A1 += A_g[j * Dp + j];
                    for (int k = 0; k < Ds; ++k) B1 += B_g[k * Ds + k];
                    for (double v : A_g) A2 += v * v;
                    for (double v : B_g) B2 += v * v;
                    double M_T = std::sqrt(A2) * std::sqrt(B2);
                    if (M_T > 1e-24 && obs_stat > 0.0) {
                        double m1 = static_cast<double>(nv), df1 = m1 - 1.0;
                        double mu_T = (A1 * B1) / df1;
                        double t1 = 2.0 * (df1 * A2 - A1 * A1) * (df1 * B2 - B1 * B1) / (df1 * df1 * (m1 + 1.0) * (m1 - 2.0));
                        double t2 = (m1 * (m1 + 1.0) * dX - df1 * (A1 * A1 + 2.0 * A2)) *
                                    (m1 * (m1 + 1.0) * dY - df1 * (B1 * B1 + 2.0 * B2)) /
                                    (m1 * df1 * (m1 + 1.0) * (m1 - 2.0) * (m1 - 3.0));
                        double var_T = std::max(0.0, t1 + t2);
                        double R2 = std::max(0.0, std::min(1.0, obs_stat / M_T));
                        double mu_R = mu_T / M_T, var_R = var_T / (M_T * M_T);
                        if (mu_R <= 1e-12 || mu_R >= 1.0 - 1e-12 || var_R <= 1e-18) {
                            p_perm = (R2 > mu_R + 1e-9) ? 0.0 : 1.0;
                        } else {
                            var_R = std::min(var_R, 0.99 * mu_R * (1.0 - mu_R));
                            double ab = (mu_R * (1.0 - mu_R) / var_R) - 1.0;
                            double a_b = std::max(1e-3, mu_R * ab);
                            double b_b = std::max(1e-3, (1.0 - mu_R) * ab);
                            p_perm = betainc_reg(b_b, a_b, std::max(0.0, 1.0 - R2));
                        }
                    }

                    // (b) MacKinnon-White HC3 heteroscedasticity-consistent multivariate Wald F-test
                    // evaluated via active-subspace symmetric eigendecomposition on G = U^T U and Sig
                    // (handles collinear/rank-deficient multi-branch prefix/suffix subspaces smoothly).
                    double p_hc3 = 1.0;
                    int p_dim = Dp - 1, q_dim = Ds - 1;
                    if (p_dim >= 1 && q_dim >= 1 && nv > 3) {
                        std::vector<double> G(p_dim * p_dim, 0.0), ev_g, Q_g;
                        for (int i = 0; i < nv; ++i)
                            for (int a = 0; a < p_dim; ++a)
                                for (int c = 0; c < p_dim; ++c)
                                    G[a * p_dim + c] += Xc[i][a] * Xc[i][c];
                        sym_eigh(p_dim, G, ev_g, Q_g);
                        double max_eg = 0.0;
                        for (double v : ev_g) if (v > max_eg) max_eg = v;
                        std::vector<int> act_g;
                        if (max_eg > 1e-24) {
                            const double tol_g = 1e-10 * max_eg;
                            for (int r = 0; r < p_dim; ++r)
                                if (ev_g[r] > tol_g) act_g.push_back(r);
                        }
                        const int r_p = static_cast<int>(act_g.size());
                        if (r_p >= 1 && nv <= r_p + 2) {
                            p_hc3 = p_perm;
                        } else if (r_p >= 1) {
                            const int d_act = r_p * q_dim;
                            std::vector<double> U_act(nv * r_p, 0.0), B_act(d_act, 0.0);
                            for (int i = 0; i < nv; ++i)
                                for (int r = 0; r < r_p; ++r) {
                                    int col = act_g[r];
                                    double s = 0.0;
                                    for (int a = 0; a < p_dim; ++a) s += Xc[i][a] * Q_g[a * p_dim + col];
                                    U_act[i * r_p + r] = s;
                                }
                            for (int r = 0; r < r_p; ++r) {
                                double inv_ev = 1.0 / ev_g[act_g[r]];
                                for (int b = 0; b < q_dim; ++b) {
                                    double s = 0.0;
                                    for (int i = 0; i < nv; ++i) s += U_act[i * r_p + r] * Yc[i][b];
                                    B_act[r * q_dim + b] = inv_ev * s;
                                }
                            }
                            double b_norm2 = 0.0;
                            for (double v : B_act) b_norm2 += v * v;
                            if (b_norm2 <= 1e-18) {
                                p_hc3 = 1.0;
                            } else {
                                std::vector<double> Sig(d_act * d_act, 0.0), Zi(r_p), Ei(q_dim), Wi(d_act);
                                for (int i = 0; i < nv; ++i) {
                                    double h_ii = 1.0 / static_cast<double>(nv);
                                    for (int r = 0; r < r_p; ++r) {
                                        double u = U_act[i * r_p + r];
                                        double z = u / ev_g[act_g[r]];
                                        Zi[r] = z;
                                        h_ii += u * z;
                                    }
                                    double denom = std::max(1.0 - h_ii, 1e-3);
                                    for (int b = 0; b < q_dim; ++b) {
                                        double pred = 0.0;
                                        for (int r = 0; r < r_p; ++r) pred += U_act[i * r_p + r] * B_act[r * q_dim + b];
                                        Ei[b] = (Yc[i][b] - pred) / denom;
                                    }
                                    for (int r = 0; r < r_p; ++r)
                                        for (int b = 0; b < q_dim; ++b)
                                            Wi[r * q_dim + b] = Zi[r] * Ei[b];
                                    for (int r = 0; r < d_act; ++r)
                                        for (int c = 0; c < d_act; ++c)
                                            Sig[r * d_act + c] += Wi[r] * Wi[c];
                                }
                                std::vector<double> ev_s, Q_s;
                                sym_eigh(d_act, Sig, ev_s, Q_s);
                                double max_es = 0.0;
                                for (double v : ev_s) if (v > max_es) max_es = v;
                                if (max_es <= 1e-24) {
                                    p_hc3 = 0.0;  // noiseless exact bijection
                                } else {
                                    const double tol_s = 1e-10 * max_es;
                                    double null_norm2 = 0.0, W = 0.0;
                                    int r_hc = 0;
                                    for (int r = 0; r < d_act; ++r) {
                                        double proj = 0.0;
                                        for (int k = 0; k < d_act; ++k) proj += Q_s[k * d_act + r] * B_act[k];
                                        if (ev_s[r] > tol_s) {
                                            W += (proj * proj) / ev_s[r];
                                            ++r_hc;
                                        } else {
                                            null_norm2 += proj * proj;
                                        }
                                    }
                                    if (null_norm2 > 1e-12 * b_norm2) {
                                        p_hc3 = 0.0;  // deterministic zero-variance sub-channel
                                    } else if (r_hc >= 1 && W > 0.0) {
                                        double df2 = static_cast<double>(std::max(1, nv - r_p - 1));
                                        p_hc3 = betainc_reg(0.5 * df2, 0.5 * static_cast<double>(r_hc), df2 / (df2 + W));
                                    }
                                }
                            }
                        }
                    } else {
                        p_hc3 = p_perm;
                    }
                    p_val = std::max(p_perm, p_hc3);
                }
                if (p_val > alpha_bonf) { return false; }

                // Joint Poisson-Multinomial EM fitting row-stochastic M (multi-start: identity, shifted, uniform)
                auto run_pm_em = [&](const std::vector<std::vector<double>>& M_init, std::vector<std::vector<double>>& M_out) -> double {
                    M_out = M_init;
                    std::vector<std::vector<double>> P_c(nv, std::vector<double>(Dp, 0.0));
                    for (int i = 0; i < nv; ++i) {
                        for (int j = 0; j < Dp; ++j) P_c[i][j] = (X[i][j] + 0.01) / (np_c[i] + 0.01 * Dp);
                    }
                    std::vector<double> q_hat(Ds, 0.0);
                    double ll = -1e18;
                    for (int it = 0; it < 30; ++it) {
                        std::vector<std::vector<double>> M_num(Dp, std::vector<double>(Ds, 1e-4));
                        double new_ll = 0.0;
                        for (int i = 0; i < nv; ++i) {
                            for (int k = 0; k < Ds; ++k) {
                                double s_qk = 1e-12;
                                for (int j = 0; j < Dp; ++j) s_qk += P_c[i][j] * M_out[j][k];
                                q_hat[k] = s_qk;
                                if (Y[i][k] > 0.0) new_ll += Y[i][k] * std::log(s_qk);
                            }
                            for (int j = 0; j < Dp; ++j) {
                                if (X[i][j] > 0.0) new_ll += X[i][j] * std::log(std::max(P_c[i][j], 1e-12));
                            }
                            double denom_p = np_c[i] + ns_c[i] + 1e-4 * Dp;
                            for (int j = 0; j < Dp; ++j) {
                                double add_y = 0.0;
                                for (int k = 0; k < Ds; ++k) {
                                    if (Y[i][k] <= 0.0) continue;
                                    double r_cjk = (P_c[i][j] * M_out[j][k]) / q_hat[k];
                                    double y_r = Y[i][k] * r_cjk;
                                    add_y += y_r;
                                    M_num[j][k] += y_r;
                                }
                                P_c[i][j] = (X[i][j] + add_y + 1e-4) / denom_p;
                            }
                        }
                        for (int j = 0; j < Dp; ++j) {
                            double rs = 0.0;
                            for (int k = 0; k < Ds; ++k) rs += M_num[j][k];
                            for (int k = 0; k < Ds; ++k) M_out[j][k] = M_num[j][k] / std::max(rs, 1e-12);
                        }
                        if (it > 3 && std::abs(new_ll - ll) < 1e-5) { ll = new_ll; break; }
                        ll = new_ll;
                    }
                    return ll;
                };

                // Strictly nested conditional multinomial LLR on Y given fixed Jeffreys-smoothed p_hat(X)
                // (never refits per-cell P_c on Y, eliminating incidental-parameter inflation on nulls)
                std::vector<std::vector<double>> P_fix(nv, std::vector<double>(Dp, 0.0));
                for (int i = 0; i < nv; ++i) {
                    for (int j = 0; j < Dp; ++j) P_fix[i][j] = (X[i][j] + 0.5) / (np_c[i] + 0.5 * Dp);
                }
                double ll_y_null = 0.0;
                for (int i = 0; i < nv; ++i)
                    for (int k = 0; k < Ds; ++k)
                        if (Y[i][k] > 0.0) ll_y_null += Y[i][k] * std::log(std::max(q_bar[k], 1e-12));
                std::vector<std::vector<double>> M_nest(Dp, std::vector<double>(Ds, 0.0));
                for (int j = 0; j < Dp; ++j) for (int k = 0; k < Ds; ++k) M_nest[j][k] = q_bar[k];
                double ll_y_alt = ll_y_null;
                for (int it = 0; it < 25; ++it) {
                    std::vector<std::vector<double>> Mn(Dp, std::vector<double>(Ds, 1e-4));
                    for (int i = 0; i < nv; ++i) {
                        for (int k = 0; k < Ds; ++k) {
                            if (Y[i][k] <= 0.0) continue;
                            double qk = 1e-12;
                            for (int j = 0; j < Dp; ++j) qk += P_fix[i][j] * M_nest[j][k];
                            for (int j = 0; j < Dp; ++j) Mn[j][k] += Y[i][k] * (P_fix[i][j] * M_nest[j][k]) / qk;
                        }
                    }
                    for (int j = 0; j < Dp; ++j) {
                        double rs = 0.0; for (int k = 0; k < Ds; ++k) rs += Mn[j][k];
                        for (int k = 0; k < Ds; ++k) M_nest[j][k] = Mn[j][k] / std::max(rs, 1e-12);
                    }
                    double nll_y = 0.0;
                    for (int i = 0; i < nv; ++i)
                        for (int k = 0; k < Ds; ++k)
                            if (Y[i][k] > 0.0) {
                                double qk = 1e-12;
                                for (int j = 0; j < Dp; ++j) qk += P_fix[i][j] * M_nest[j][k];
                                nll_y += Y[i][k] * std::log(qk);
                            }
                    if (it > 2 && std::abs(nll_y - ll_y_alt) < 1e-5) { ll_y_alt = nll_y; break; }
                    ll_y_alt = nll_y;
                }
                double bic_pen = 0.5 * static_cast<double>((Dp - 1) * (Ds - 1)) * std::log(std::max(tot_q, 2.0));
                if (ll_y_alt - ll_y_null <= bic_pen) { return false; }

                M_best.clear();
                double ll_best = -1e18;
                int n_starts = std::min(std::max(Dp, Ds) + 1, 5);
                for (int st = 0; st < n_starts; ++st) {
                    std::vector<std::vector<double>> Mi(Dp, std::vector<double>(Ds, 0.1 / Ds));
                    for (int j = 0; j < Dp; ++j) {
                        if (st < std::max(Dp, Ds)) {
                            Mi[j][(j + st) % Ds] += 0.9;
                        } else {
                            for (int k = 0; k < Ds; ++k) Mi[j][k] = q_bar[k];
                        }
                        double rs = 0.0;
                        for (int k = 0; k < Ds; ++k) rs += Mi[j][k];
                        for (int k = 0; k < Ds; ++k) Mi[j][k] /= rs;
                    }
                    std::vector<std::vector<double>> Mo;
                    double l = run_pm_em(Mi, Mo);
                    if (l > ll_best) { ll_best = l; M_best = std::move(Mo); }
                }

                (void)ll_best;

    return !M_best.empty();
}

static LocusSolution solve_locus_internal(const SegmentDAG& dag_raw, const std::vector<MEU>& meus_raw) {
    LocusSolution sol;
    if (dag_raw.n_nodes <= 0 || meus_raw.empty()) return sol;

    SegmentDAG dag;
    std::vector<MEU> meus;
    prune_dag_and_meus(dag_raw, meus_raw, dag, meus);

    bool any_start = false, any_end = false;
    for (int x : dag.is_start) if (x) any_start = true;
    for (int x : dag.is_end) if (x) any_end = true;
    if (meus.empty() || !any_start || !any_end) return sol;

    dag.gamma_3p = estimate_3p_gamma(dag);
    sol.gamma_3p = dag.gamma_3p;

    // Technical dispersion phi_disp must ONLY be estimated on strictly branch-free loci (else biological isoform
    // expression differences across shared vs unique exons confound technical dispersion!).
    if (dag.phi_disp <= 0.0) {
        bool is_branch_free = true;
        for (int u = 0; u < dag.n_nodes; ++u) {
            if (dag.in_edges[u].size() > 1 || dag.edges[u].size() > 1) { is_branch_free = false; break; }
        }
        double est = 0.05;
        if (is_branch_free) {
            std::vector<double> dens;
            double mean_cnt = 0.0;
            for (int u = 0; u < dag.n_nodes; ++u) {
                if (dag.node_counts[u] >= 5.0 && dag.lengths[u] >= 40.0) {
                    dens.push_back(dag.node_counts[u] / dag.lengths[u]);
                    mean_cnt += dag.node_counts[u];
                }
            }
            if (dens.size() >= 4) {
                double mu = 0.0;
                for (double d : dens) mu += d;
                mu /= dens.size();
                double var = 0.0;
                for (double d : dens) var += (d - mu) * (d - mu);
                var /= dens.size();
                mean_cnt /= dens.size();
                double emp_phi = std::max(0.0, (mu > 1e-9 ? var / (mu * mu) : 0.0) - (1.0 / std::max(mean_cnt, 1.0)));
                est = std::max(0.02, std::min(0.15, emp_phi));
            }
        }
        dag.phi_disp = est;
    }

    // Aggregate identical (path, mate_path, channel_id) MEU equivalence classes
    std::map<std::tuple<std::vector<int>, std::vector<int>, uint8_t>, double> cls_map;
    for (const auto& m : meus) {
        cls_map[{m.path, m.mate_path, m.channel_id}] += m.weight;
    }
    std::vector<MEU> classes;
    std::vector<double> y;
    classes.reserve(cls_map.size());
    y.reserve(cls_map.size());
    double W_total = 0.0;
    bool has_splice = false;
    std::map<uint8_t, double> ch_W;
    for (const auto& kv : cls_map) {
        uint8_t ch = std::get<2>(kv.first);
        MEU m{std::get<0>(kv.first), std::get<1>(kv.first), kv.second, 0u, ch};
        if (m.path.size() > 1 || !m.mate_path.empty()) has_splice = true;
        ch_W[ch] += kv.second;
        W_total += kv.second;
        classes.push_back(std::move(m));
        y.push_back(kv.second);
    }

    // Exact single-exon (unspliced) genome-background Poisson MDL test:
    // Compares observed molecules W_total against expected genomic background mu_bg = max(bg_density * L, 0.5).
    // On pure intronic background (W <= mu_bg), delta_mdl <= 0 => calibrated against uniform genomic background!
    // On genuine single-exon genes (W >> mu_bg), recovers transcripts cleanly without base_p=0.95 dilution!
    if (!has_splice && dag.n_nodes == 1) {
        double mu_bg = (dag.k_overlap > 0)
            ? 0.01
            : ((dag.bg_density_per_bp > 0.0)
                ? std::max(dag.bg_density_per_bp * std::max(dag.locus_len_bp, 100.0), 0.5)
                : std::max(0.005 * std::max(dag.locus_len_bp, 100.0), 1.0));
        double locus_gate_1 = std::log(static_cast<double>(std::max(dag.n_loci_genome, 1)) / std::max(dag.alpha_fwer, 1e-12));
        if (W_total <= mu_bg * 2.0 || W_total < 3.0) return sol;
        double llr = 0.0;
        if (dag.k_overlap > 0) {
            llr = W_total * std::log(W_total / mu_bg) - (W_total - mu_bg);
        } else {
            double phi_bg = std::max(dag.phi_disp, 0.10);
            double r_bg = 1.0 / phi_bg;
            llr = W_total * std::log(W_total / mu_bg) - (W_total + r_bg) * std::log((W_total + r_bg) / (mu_bg + r_bg));
        }
        double pen = 0.5 * std::log(W_total + 1.0) + std::log(std::max(dag.locus_len_bp, 100.0));
        double d_mdl = llr - pen;
        sol.delta_mdl = d_mdl;
        if (d_mdl > locus_gate_1) {
            sol.paths.push_back({0});
            sol.abundances.push_back(W_total);
            if (!dag.node_seqs.empty()) sol.sequences.push_back(dag.node_seqs[0]);
        }
        return sol;
    }
    if (!has_splice && dag.bg_density_per_bp > 0.0 &&
        (W_total / std::max(dag.locus_len_bp, 1.0)) <= dag.bg_density_per_bp * 2.0) {
        return sol;
    }

    size_t M = classes.size();
    // Build per-channel fragment-length models (from Pass-1 calibration when available, else inferred from observed MEU spans)
    std::map<uint8_t, ChannelModel> eff_ch_models;
    for (const auto& ckv : ch_W) {
        uint8_t ch = ckv.first;
        if (ch < dag.ch_models.size() && !dag.ch_models[ch].bins.empty()) {
            eff_ch_models[ch] = dag.ch_models[ch];
        } else {
            // Infer empirical fragment-length distribution directly from observed MEUs in this channel
            std::map<int, double> hist;
            double tot = 0.0;
            double r_sum = 0.0, r_w = 0.0;
            for (size_t i = 0; i < M; ++i) {
                if (classes[i].channel_id != ch) continue;
                const auto& m = classes[i];
                double Ss = 0.0;
                for (int v : m.path) Ss += dag.lengths[v];
                double la = dag.lengths[m.path.front()], lb = dag.lengths[m.path.back()];
                double f_est = (m.path.size() == 1) ? std::max(1.0, 0.5 * la) : std::max(1.0, Ss - 0.5 * (la + lb));
                if (!m.mate_path.empty()) {
                    double S2 = 0.0;
                    for (int v : m.mate_path) S2 += dag.lengths[v];
                    double r2 = (m.mate_path.size() == 1) ? std::max(1.0, 0.5 * dag.lengths[m.mate_path[0]])
                        : std::max(1.0, S2 - 0.5 * (dag.lengths[m.mate_path.front()] + dag.lengths[m.mate_path.back()]));
                    double eff_med = (dag.k_overlap > 0 && dag.med_read_len_bp > dag.k_overlap + 1) ? (dag.med_read_len_bp - dag.k_overlap + 1.0) : dag.med_read_len_bp;
                    double r_est = (eff_med > 10.0) ? eff_med : std::max(1.0, 0.5 * (f_est + r2));
                    r_sum += r_est * m.weight; r_w += m.weight;
                    // Shortest DAG-path bp strictly between m.path.back() and m.mate_path.front()
                    int u_src = m.path.back(), v_dst = m.mate_path.front();
                    double gap_bp = 0.0;
                    if (v_dst > u_src) {
                        std::vector<double> dist(v_dst - u_src + 1, 1e18);
                        dist[0] = 0.0;
                        for (int u = u_src; u < v_dst; ++u) {
                            double du = dist[u - u_src];
                            if (du >= 1e17) continue;
                            for (int nx : dag.edges[u]) {
                                if (nx > v_dst) continue;
                                double nd = du + ((nx == v_dst) ? 0.0 : dag.lengths[nx]);
                                if (nd < dist[nx - u_src]) dist[nx - u_src] = nd;
                            }
                        }
                        if (dist[v_dst - u_src] < 1e17) gap_bp = dist[v_dst - u_src];
                    }
                    f_est = std::max(r_est + 20.0, 2.0 * r_est + gap_bp);
                } else {
                    if (ch == 1 && dag.med_read_len_bp > 10.0) {
                        r_sum += dag.med_read_len_bp * m.weight; r_w += m.weight;
                        f_est = std::max(f_est, 1.5 * dag.med_read_len_bp);
                    } else {
                        r_sum += f_est * m.weight; r_w += m.weight;
                    }
                }
                int fb = std::max(1, static_cast<int>(std::round(f_est / 10.0)) * 10);
                hist[fb] += m.weight;
                tot += m.weight;
            }
            ChannelModel cm;
            cm.read_bp = (r_w > 0.0) ? (r_sum / r_w) : 150.0;
            if (tot > 0.0) {
                if (hist.size() <= 16) {
                    for (const auto& hk : hist) cm.bins.push_back({static_cast<double>(hk.first), hk.second / tot});
                } else {
                    constexpr int B = 16;
                    std::map<int, double> qb;
                    double cum = 0.0;
                    auto it = hist.begin();
                    for (int b = 0; b < B; ++b) {
                        double target = ((b + 0.5) / B) * tot;
                        while (std::next(it) != hist.end() && cum + it->second < target) { cum += it->second; ++it; }
                        qb[it->first] += 1.0 / B;
                    }
                    for (const auto& qk : qb) cm.bins.push_back({static_cast<double>(qk.first), qk.second});
                }
            } else {
                cm.bins.push_back({150.0, 1.0});
            }
            eff_ch_models[ch] = std::move(cm);
        }
    }

    std::vector<double> lam0(M, 0.0);
    std::map<uint8_t, double> ch_lam0_sum;
    for (size_t i = 0; i < M; ++i) {
        lam0[i] = bg_null_prob(dag, classes[i]);
        ch_lam0_sum[classes[i].channel_id] += lam0[i];
    }
    for (size_t i = 0; i < M; ++i) {
        uint8_t ch = classes[i].channel_id;
        double sl = ch_lam0_sum[ch];
        if (sl > 1.0) lam0[i] /= sl;
        lam0[i] *= (ch_W[ch] / std::max(W_total, 1e-12));
    }

    std::vector<double> empty_th;
    double null_theta0 = W_total;
    fit_fullspace_em({}, y, lam0, empty_th, null_theta0, dag.phi_disp);
    double null_mdl = fullspace_mdl(dag, {}, {}, y, lam0, empty_th, null_theta0);
    double locus_gate = std::log(static_cast<double>(std::max(dag.n_loci_genome, 1)) / std::max(dag.alpha_fwer, 1e-12));

    auto build_K_col = [&](const std::vector<int>& p) -> std::vector<double> {
        std::vector<double> col(M, 0.0);
        if (p.empty()) return col;
        std::vector<double> S, c_cut, d_cut;
        build_path_cutpoints(p, dag.lengths, S, c_cut, d_cut, dag.k_overlap);
        std::map<uint8_t, double> ch_col_sum;
        for (size_t i = 0; i < M; ++i) {
            uint8_t ch = classes[i].channel_id;
            double gp = geom_kernel_prob(classes[i], p, S, c_cut, d_cut, eff_ch_models.at(ch), dag.gamma_3p);
            if (gp > 0.0) {
                col[i] = gp;
                ch_col_sum[ch] += gp;
            }
        }
        // Conservation-of-measure normalization (exact for SE/long and unmerged PE; clamps merged node-sharing PE overlap to <= 1.0)
        for (size_t i = 0; i < M; ++i) {
            if (col[i] > 0.0) {
                uint8_t ch = classes[i].channel_id;
                double alpha_ch = ch_W[ch] / std::max(W_total, 1e-12);
                double norm = std::max(1.0, ch_col_sum[ch]);
                col[i] = alpha_ch * (col[i] / norm);
            }
        }
        return col;
    };

    std::vector<std::vector<int>> active_paths;
    std::vector<std::vector<double>> K_cols;
    std::set<std::vector<int>> active_set;
    std::vector<double> theta;
    double theta0 = null_theta0;
    double cur_mdl = null_mdl;

    // Build flat integer-array Subpath Automaton ONCE for this locus (zero heap allocations during CG!)
    SubpathAutomaton aut;
    aut.build(dag, classes, eff_ch_models);

    // Calibrated read-span phasing for non-PE reference loci:
    // Reuses the library's calibrated 96.9th-percentile single-molecule span (max_ch_bin_bp) as an upper
    // length ceiling; inactive on de novo graphs (k_overlap > 0) and on loci containing paired-end reads.
    bool has_pe_locus = false;
    double max_ch_bin_bp = 0.0;
    for (const auto& cm : classes) {
        if ((cm.channel_id % 2) == 1 || !cm.mate_path.empty()) has_pe_locus = true;
    }
    for (const auto& kv : eff_ch_models) {
        for (const auto& bw : kv.second.bins) {
            if (bw.prob > 0.0 && bw.len_bp > max_ch_bin_bp) max_ch_bin_bp = bw.len_bp;
        }
    }
    std::set<std::vector<int>> obs_full_me_paths;
    for (size_t ci = 0; ci < M; ++ci) {
        const auto& cp = classes[ci].path;
        if (cp.size() >= 2 && dag.is_start[cp.front()] && dag.is_end[cp.back()]) {
            obs_full_me_paths.insert(cp);
        }
    }
    auto lr_chain_supported = [&](const std::vector<int>& p) -> bool {
        if (dag.k_overlap > 0 || has_pe_locus || obs_full_me_paths.empty() || p.size() < 2) return true;
        if (obs_full_me_paths.count(p) > 0) return true;
        double Lp = 0.0;
        for (int v : p) Lp += dag.lengths[v];
        return (Lp > max_ch_bin_bp);
    };

    // Forward Dinkelbach Column Generation (self-stopping when no candidate improves MDL)
    int max_cg_steps = (dag.k_overlap > 0) ? 256 : std::max(256, 4 * dag.n_nodes);
    for (int step = 0; step < max_cg_steps; ++step) {
        std::vector<double> ratios(M, 0.0), lam_vec(M, 0.0);
        for (size_t i = 0; i < M; ++i) {
            double lv = theta0 * lam0[i];
            for (size_t j = 0; j < K_cols.size(); ++j) lv += K_cols[j][i] * theta[j];
            lam_vec[i] = lv;
            double ls = std::max(lv, 1e-15);
            if (dag.phi_disp > 1e-6) {
                double r_nb = 1.0 / dag.phi_disp;
                ratios[i] = (r_nb * y[i] + ls * ls) / (ls * (ls + r_nb));
            } else {
                ratios[i] = y[i] / ls;
            }
        }
        auto [p_dp, max_g] = dinkelbach_pricing_dp_fast(dag, aut, ratios, active_set);

        // Candidate proposals: (1) Exact Dinkelbach Automaton DP winner, AND
        // (2) Best observed full-length multi-junction (len >= 4) s->t MEU (zero suffix-truncation on 10-30 exon long reads!)
        // Evaluate exact MDL on BOTH candidates and accept whichever yields the strictly best MDL decrease!
        std::vector<std::vector<int>> proposals;
        bool dp_blocked_span = (!p_dp.empty() && max_g > -0.999 && !lr_chain_supported(p_dp));
        if (!p_dp.empty() && max_g > -0.999 && !dp_blocked_span) proposals.push_back(p_dp);

        std::vector<int> best_fl;
        double best_fl_g = 1e-6;
        size_t min_fl_nodes = dp_blocked_span ? 2u : 4u;
        for (size_t ci = 0; ci < M; ++ci) {
            const auto& cp = classes[ci].path;
            if (cp.size() >= min_fl_nodes && dag.is_start[cp.front()] && dag.is_end[cp.back()] && !active_set.count(cp)) {
                auto col_c = build_K_col(cp);
                double dot_c = 0.0;
                for (size_t i = 0; i < M; ++i) dot_c += col_c[i] * ratios[i];
                double g_c = dot_c - 1.0;
                if (g_c > best_fl_g) { best_fl_g = g_c; best_fl = cp; }
            }
        }
        if (!best_fl.empty() && best_fl != p_dp) proposals.push_back(best_fl);

        // Residual-Flow Conservation Candidate (`p_flow`): O(V+E) precomputed bdp/fdp_rev, uncapped resid-desc scan
        std::map<std::pair<int, int>, double> res_ew;
        for (size_t ci = 0; ci < M; ++ci) {
            double resid = std::max(0.0, y[ci] - lam_vec[ci]);
            if (resid <= 1e-6) continue;
            const auto& m = classes[ci];
            for (size_t k = 0; k + 1 < m.path.size(); ++k) res_ew[{m.path[k], m.path[k + 1]}] += resid;
            for (size_t k = 0; k + 1 < m.mate_path.size(); ++k) res_ew[{m.mate_path[k], m.mate_path[k + 1]}] += resid;
        }
        std::vector<std::tuple<double, int, int>> seed_edges;
        for (const auto& kv : res_ew) {
            if (kv.second >= 2.0) seed_edges.push_back({kv.second, kv.first.first, kv.first.second});
        }
        if (!seed_edges.empty()) {
            // Deterministic total order: resid desc, u asc, v asc (matches Python sorted!)
            std::sort(seed_edges.begin(), seed_edges.end(), [](const auto& a, const auto& b) {
                if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) > std::get<0>(b);
                if (std::get<1>(a) != std::get<1>(b)) return std::get<1>(a) < std::get<1>(b);
                return std::get<2>(a) < std::get<2>(b);
            });
            auto edge_step = [&](int u, int v) -> double {
                auto ri = res_ew.find({u, v});
                auto oi = dag.edge_counts.find({u, v});
                return std::log((ri != res_ew.end() ? ri->second : 0.0) +
                                0.15 * (oi != dag.edge_counts.end() ? oi->second : 0.0) + 1.0) - 0.5;
            };
            // Precompute bdp (start -> u) and fdp_rev (v -> end) ONCE in O(V+E), unreachable initialized to -1e18!
            int n_v = dag.n_nodes;
            std::vector<double> bdp(n_v, -1e18), fdp_rev(n_v, -1e18);
            std::vector<int> bprv(n_v, -1), fnxt(n_v, -1);
            for (int s = 0; s < n_v; ++s) {
                if (dag.is_start[s]) bdp[s] = std::log(dag.node_counts[s] + 1.0);
            }
            for (int u = 0; u < n_v; ++u) {
                if (bdp[u] <= -1e17) continue;
                for (int v : dag.edges[u]) {
                    double cand = bdp[u] + edge_step(u, v);
                    if (cand > bdp[v]) { bdp[v] = cand; bprv[v] = u; }
                }
            }
            for (int e = n_v - 1; e >= 0; --e) {
                if (dag.is_end[e]) fdp_rev[e] = 0.0;
                for (int v : dag.edges[e]) {
                    if (fdp_rev[v] <= -1e17) continue;
                    double cand = edge_step(e, v) + fdp_rev[v];
                    if (cand > fdp_rev[e]) { fdp_rev[e] = cand; fnxt[e] = v; }
                }
            }
            for (const auto& se : seed_edges) {
                int su = std::get<1>(se), sv = std::get<2>(se);
                if (su < 0 || sv < 0 || su >= n_v || sv >= n_v) continue;
                if (bdp[su] <= -1e17 || fdp_rev[sv] <= -1e17) continue;
                std::vector<int> p_pre, p_suf;
                for (int cur = su; cur != -1; cur = bprv[cur]) p_pre.push_back(cur);
                std::reverse(p_pre.begin(), p_pre.end());
                if (p_pre.empty() || !dag.is_start[p_pre.front()]) continue;
                for (int cur = sv; cur != -1; cur = fnxt[cur]) p_suf.push_back(cur);
                if (p_suf.empty() || !dag.is_end[p_suf.back()]) continue;
                std::vector<int> p_flow = p_pre;
                p_flow.insert(p_flow.end(), p_suf.begin(), p_suf.end());
                if (!active_set.count(p_flow) && p_flow != p_dp && p_flow != best_fl && lr_chain_supported(p_flow)) {
                    proposals.push_back(std::move(p_flow));
                    break;
                }
            }
        }
        if (proposals.empty()) break;

        double best_cand_mdl = cur_mdl;
        std::vector<int> chosen_p;
        std::vector<double> chosen_col, chosen_th;
        double chosen_th0 = theta0;

        for (const auto& prop : proposals) {
            auto col_star = build_K_col(prop);
            double cs = 0.0;
            for (double v : col_star) cs += v;
            if (cs <= 1e-12) continue;
            auto cand_paths = active_paths;
            cand_paths.push_back(prop);
            auto cand_K = K_cols;
            cand_K.push_back(col_star);
            std::vector<double> cand_theta;
            double cand_theta0 = 0.0;
            fit_fullspace_em(cand_K, y, lam0, cand_theta, cand_theta0, dag.phi_disp);
            double cand_mdl = fullspace_mdl(dag, cand_paths, cand_K, y, lam0, cand_theta, cand_theta0);
            if (cand_mdl < best_cand_mdl - 1e-4) {
                best_cand_mdl = cand_mdl;
                chosen_p = prop;
                chosen_col = std::move(col_star);
                chosen_th = std::move(cand_theta);
                chosen_th0 = cand_theta0;
            }
        }

        if (!chosen_p.empty()) {
            active_set.insert(chosen_p);
            active_paths.push_back(std::move(chosen_p));
            K_cols.push_back(std::move(chosen_col));
            theta = std::move(chosen_th);
            theta0 = chosen_th0;
            cur_mdl = best_cand_mdl;
        } else {
            break;
        }
    }

    // Backward Fisher-Laplace NML pruning (exact all-drop for K<=24; bottom-16 lowest-abundance for giant K>24)
    bool improved = true;
    for (int bw_iter = 0; improved && active_paths.size() > 1 && bw_iter < 64; ++bw_iter) {
        improved = false;
        std::vector<size_t> cand_drops(active_paths.size());
        std::iota(cand_drops.begin(), cand_drops.end(), 0);
        if (cand_drops.size() > 24) {
            std::partial_sort(cand_drops.begin(), cand_drops.begin() + 16, cand_drops.end(),
                              [&](size_t a, size_t b) { return theta[a] < theta[b]; });
            cand_drops.resize(16);
        }
        for (size_t drop : cand_drops) {
            std::vector<std::vector<int>> sub_p;
            std::vector<std::vector<double>> sub_K;
            for (size_t j = 0; j < active_paths.size(); ++j) {
                if (j != drop) {
                    sub_p.push_back(active_paths[j]);
                    sub_K.push_back(K_cols[j]);
                }
            }
            std::vector<double> sub_th;
            double sub_th0 = 0.0;
            fit_fullspace_em(sub_K, y, lam0, sub_th, sub_th0, dag.phi_disp);
            double sub_mdl = fullspace_mdl(dag, sub_p, sub_K, y, lam0, sub_th, sub_th0);
            if (sub_mdl <= cur_mdl + 1e-4) {
                active_set.erase(active_paths[drop]);
                active_paths = std::move(sub_p);
                K_cols = std::move(sub_K);
                theta = std::move(sub_th);
                theta0 = sub_th0;
                cur_mdl = sub_mdl;
                improved = true;
                break;
            }
        }
    }

    // Remove any < 2-molecule dust path left by numerical EM convergence
    while (active_paths.size() > 1) {
        size_t min_i = 0;
        for (size_t j = 1; j < active_paths.size(); ++j) {
            if (theta[j] < theta[min_i]) min_i = j;
        }
        if (theta[min_i] >= 2.0) break;
        active_set.erase(active_paths[min_i]);
        active_paths.erase(active_paths.begin() + min_i);
        K_cols.erase(K_cols.begin() + min_i);
        fit_fullspace_em(K_cols, y, lam0, theta, theta0, dag.phi_disp);
        cur_mdl = fullspace_mdl(dag, active_paths, K_cols, y, lam0, theta, theta0);
    }

    // 2-Opt Bridge Swap Polishing (locally bridged: pairing-distinguishing observed MEU OR PE-channel insert bound)
    if (active_paths.size() >= 2 && active_paths.size() <= 32) {
        // Compute max_pe_ins_bp strictly over paired-end channels present at this locus (ONT never inflates PE loci!)
        std::set<int> pe_chs_present;
        for (const auto& cm : classes) {
            if ((cm.channel_id % 2) == 1 || !cm.mate_path.empty()) pe_chs_present.insert(cm.channel_id);
        }
        double max_pe_ins_bp = 0.0;
        for (int ch : pe_chs_present) {
            auto it = eff_ch_models.find(ch);
            if (it != eff_ch_models.end()) {
                for (const auto& bw : it->second.bins) {
                    if (bw.prob > 0.0 && bw.len_bp > max_pe_ins_bp) max_pe_ins_bp = bw.len_bp;
                }
            }
        }
        bool swapped = true;
        int swap_guard = 0;
        while (swapped && swap_guard++ < 32) {
            swapped = false;
            for (size_t i = 0; i < active_paths.size() && !swapped; ++i) {
                for (size_t j = i + 1; j < active_paths.size() && !swapped; ++j) {
                    const auto& p1 = active_paths[i];
                    const auto& p2 = active_paths[j];
                    std::unordered_set<int> s2(p2.begin(), p2.end());
                    for (int c : p1) {
                        if (!s2.count(c)) continue;
                        int i1 = find_node_idx(p1, c), i2 = find_node_idx(p2, c);
                        if (i1 <= 0 || i2 <= 0 ||
                            i1 >= static_cast<int>(p1.size()) - 1 || i2 >= static_cast<int>(p2.size()) - 1) {
                            continue;
                        }
                        std::vector<int> q1(p1.begin(), p1.begin() + i1);
                        q1.insert(q1.end(), p2.begin() + i2, p2.end());
                        std::vector<int> q2(p2.begin(), p2.begin() + i2);
                        q2.insert(q2.end(), p1.begin() + i1, p1.end());
                        if (q1 == p1 || q1 == p2 || active_set.count(q1) || active_set.count(q2)) continue;
                        if (!lr_chain_supported(q1) || !lr_chain_supported(q2)) continue;

                        bool has_obs_bridge = false;
                        int lb1 = i1, lb2 = i2;
                        while (lb1 > 0 && lb2 > 0 && p1[lb1 - 1] == p2[lb2 - 1]) { --lb1; --lb2; }
                        int rb1 = i1, rb2 = i2;
                        while (rb1 + 1 < static_cast<int>(p1.size()) && rb2 + 1 < static_cast<int>(p2.size()) && p1[rb1 + 1] == p2[rb2 + 1]) { ++rb1; ++rb2; }
                        double bridge_bp = 0.0;
                        for (int bi = lb1; bi <= rb1; ++bi) bridge_bp += dag.lengths[p1[bi]];
                        if (max_pe_ins_bp > 0.0 && bridge_bp <= max_pe_ins_bp) {
                            has_obs_bridge = true;
                        } else {
                            std::set<int> s_pre1(p1.begin(), p1.begin() + i1), s_pre2(p2.begin(), p2.begin() + i2);
                            std::set<int> s_suf1(p1.begin() + i1 + 1, p1.end()), s_suf2(p2.begin() + i2 + 1, p2.end());
                            std::set<int> exc_pre, exc_suf;
                            for (int x : s_pre1) if (!s_pre2.count(x)) exc_pre.insert(x);
                            for (int x : s_pre2) if (!s_pre1.count(x)) exc_pre.insert(x);
                            for (int x : s_suf1) if (!s_suf2.count(x)) exc_suf.insert(x);
                            for (int x : s_suf2) if (!s_suf1.count(x)) exc_suf.insert(x);
                            if (!exc_pre.empty() && !exc_suf.empty()) {
                                for (const auto& m : classes) {
                                    bool hp = false, hs = false;
                                    for (int x : m.path) { if (exc_pre.count(x)) hp = true; if (exc_suf.count(x)) hs = true; }
                                    for (int x : m.mate_path) { if (exc_pre.count(x)) hp = true; if (exc_suf.count(x)) hs = true; }
                                    if (!(hp && hs)) continue;
                                    bool ca = meu_compatible(m, p1) || meu_compatible(m, p2);
                                    bool cs = meu_compatible(m, q1) || meu_compatible(m, q2);
                                    if (ca != cs) { has_obs_bridge = true; break; }
                                }
                            }
                        }
                        if (!has_obs_bridge) continue;

                        auto cand_p = active_paths;
                        cand_p[i] = q1; cand_p[j] = q2;
                        auto cand_K = K_cols;
                        cand_K[i] = build_K_col(q1);
                        cand_K[j] = build_K_col(q2);
                        std::vector<double> cand_th;
                        double cand_th0 = 0.0;
                        fit_fullspace_em(cand_K, y, lam0, cand_th, cand_th0, dag.phi_disp);
                        double cand_mdl = fullspace_mdl(dag, cand_p, cand_K, y, lam0, cand_th, cand_th0);
                        if (cand_mdl < cur_mdl - 1e-3) {
                            active_set.erase(p1); active_set.erase(p2);
                            active_set.insert(q1); active_set.insert(q2);
                            active_paths = std::move(cand_p);
                            K_cols = std::move(cand_K);
                            theta = std::move(cand_th);
                            theta0 = cand_th0;
                            cur_mdl = cand_mdl;
                            swapped = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    // Re-prune any < 2-molecule dust path left after 2-Opt bridge swap polishing (reference-guided and de novo modes)
    while (active_paths.size() > 1) {
        size_t min_i = 0;
        for (size_t j = 1; j < active_paths.size(); ++j) {
            if (theta[j] < theta[min_i]) min_i = j;
        }
        if (theta[min_i] >= 2.0) break;
        active_set.erase(active_paths[min_i]);
        active_paths.erase(active_paths.begin() + min_i);
        K_cols.erase(K_cols.begin() + min_i);
        fit_fullspace_em(K_cols, y, lam0, theta, theta0, dag.phi_disp);
        cur_mdl = fullspace_mdl(dag, active_paths, K_cols, y, lam0, theta, theta0);
    }

    double delta_mdl = null_mdl - cur_mdl;
    // Exact chain-rule locus likelihood: P(y) = P(W_total | mu_bg) * P(y | W_total).
    // Adds NB exonic enrichment over local flanking background (exact same law as unspliced loci; 0 on uniform carpets).
    if (!active_paths.empty() && delta_mdl > 0.0 && dag.k_overlap == 0 && dag.bg_density_per_bp > 0.0) {
        double mu_bg = std::max(dag.bg_density_per_bp * std::max(dag.locus_len_bp, 100.0), 0.5);
        if (W_total > mu_bg * 2.0) {
            double phi_bg = std::max(dag.phi_disp, 0.10);
            double r_bg = 1.0 / phi_bg;
            double llr_bg = W_total * std::log(W_total / mu_bg)
                          - (W_total + r_bg) * std::log((W_total + r_bg) / (mu_bg + r_bg));
            if (llr_bg > 0.0) delta_mdl += llr_bg;
        }
    }
    sol.delta_mdl = delta_mdl;
    sol.theta0 = theta0;

    // Exact Barron-Rissanen / Kraft FWER Null Gate
    if (active_paths.empty() || delta_mdl <= locus_gate ||
        (W_total / static_cast<double>(active_paths.size())) < 2.0) {
        return sol;
    }

    sol.paths = std::move(active_paths);
    sol.abundances = std::move(theta);
    sol.unphased_bridges = detect_unphased_bridges(sol.paths, classes);

    // Native C++20 Joint Poisson-Multinomial EM + count-space permutation bridge phasing (zero R^2 attenuation!)
    if (!sol.unphased_bridges.empty() && sol.paths.size() >= 2) {
        std::map<uint32_t, int> cell_to_idx;
        for (const auto& m : meus) {
            if (m.cell_id != 0) cell_to_idx[m.cell_id] = 0;
        }
        std::vector<uint32_t> idx_to_cid;
        idx_to_cid.reserve(cell_to_idx.size());
        int n_cells = 0;
        for (auto& kv : cell_to_idx) {
            kv.second = n_cells++;
            idx_to_cid.push_back(kv.first);
        }
        if (n_cells >= 5) {
            int n_br = static_cast<int>(sol.unphased_bridges.size());
            double alpha_bonf = dag.alpha_fwer / std::max(n_br, 1);
            std::vector<int> still_unphased;
            std::vector<std::vector<int>> cur_paths = sol.paths;
            std::vector<double> cur_abund = sol.abundances;
            bool any_phased = false;

            for (int b : sol.unphased_bridges) {
                std::map<std::vector<int>, int> pre_map, suf_map;
                std::vector<std::vector<int>> pres, sufs;
                for (const auto& p : cur_paths) {
                    int idx = find_node_idx(p, b);
                    if (idx > 0 && idx + 1 < static_cast<int>(p.size())) {
                        std::vector<int> pre(p.begin(), p.begin() + idx);
                        std::vector<int> suf(p.begin() + idx + 1, p.end());
                        if (!pre_map.count(pre)) { pre_map[pre] = static_cast<int>(pres.size()); pres.push_back(pre); }
                        if (!suf_map.count(suf)) { suf_map[suf] = static_cast<int>(sufs.size()); sufs.push_back(suf); }
                    }
                }
                int Dp = static_cast<int>(pres.size()), Ds = static_cast<int>(sufs.size());
                if (Dp < 2 || Ds < 2) { still_unphased.push_back(b); continue; }

                std::vector<std::vector<double>> pre_c(n_cells, std::vector<double>(Dp, 0.0));
                std::vector<std::vector<double>> suf_c(n_cells, std::vector<double>(Ds, 0.0));
                // SegmentDAG node IDs are topologically ordered 5' -> 3', so any MEU spanning
                // nodes both upstream (< b) and downstream (> b) without b skips bridge node b.
                auto skips_bridge = [&](const std::vector<int>& v) -> bool {
                    bool has_lt = false, has_gt = false, has_b = false;
                    for (int x : v) {
                        if (x < b) has_lt = true;
                        else if (x > b) has_gt = true;
                        else has_b = true;
                    }
                    return has_lt && has_gt && !has_b;
                };
                for (const auto& m : meus) {
                    auto cit = cell_to_idx.find(m.cell_id);
                    if (cit == cell_to_idx.end()) continue;
                    if (skips_bridge(m.path) || skips_bridge(m.mate_path)) continue;
                    int ci = cit->second;
                    auto scan_side = [&](bool is_pre) {
                        int D = is_pre ? Dp : Ds;
                        const auto& segs = is_pre ? pres : sufs;
                        int hit = -1, cnt = 0;
                        for (int j = 0; j < D; ++j) {
                            bool ok = true, any_x = false;
                            auto chk = [&](const std::vector<int>& v) {
                                for (int x : v) {
                                    if (is_pre ? (x < b) : (x > b)) {
                                        any_x = true;
                                        if (find_node_idx(segs[j], x) < 0) { ok = false; return; }
                                    }
                                }
                            };
                            chk(m.path);
                            if (ok) chk(m.mate_path);
                            if (ok && any_x) { hit = j; ++cnt; }
                        }
                        if (cnt == 1) {
                            if (is_pre) pre_c[ci][hit] += m.weight;
                            else suf_c[ci][hit] += m.weight;
                        }
                    };
                    scan_side(true);
                    scan_side(false);
                }

                // Include ALL cells with >= 1 UMI on each side (no U >= 2 drop!)
                std::vector<int> vcells;
                for (int ci = 0; ci < n_cells; ++ci) {
                    double sp = 0.0, ss = 0.0;
                    for (double v : pre_c[ci]) sp += v;
                    for (double v : suf_c[ci]) ss += v;
                    if (sp >= 1.0 && ss >= 1.0) vcells.push_back(ci);
                }
                int nv = static_cast<int>(vcells.size());
                if (nv < 5) { still_unphased.push_back(b); continue; }

                std::vector<std::vector<double>> X(nv, std::vector<double>(Dp, 0.0));
                std::vector<std::vector<double>> Y(nv, std::vector<double>(Ds, 0.0));
                std::vector<uint32_t> vcell_ids(nv);
                for (int i = 0; i < nv; ++i) {
                    int ci = vcells[i];
                    vcell_ids[i] = idx_to_cid[ci];
                    for (int j = 0; j < Dp; ++j) X[i][j] = pre_c[ci][j];
                    for (int k = 0; k < Ds; ++k) Y[i][k] = suf_c[ci][k];
                }
                std::vector<std::vector<double>> M_best;
                if (!phase_bridge_cross_cell_matrix(X, Y, vcell_ids, alpha_bonf, M_best)) {
                    still_unphased.push_back(b);
                    continue;
                }

                double bridge_abund = 0.0;
                std::vector<std::vector<int>> next_paths;
                std::vector<double> next_abund;
                for (size_t i = 0; i < cur_paths.size(); ++i) {
                    int bidx = find_node_idx(cur_paths[i], b);
                    if (bidx > 0 && bidx + 1 < static_cast<int>(cur_paths[i].size())) {
                        bridge_abund += cur_abund[i];
                    } else {
                        next_paths.push_back(cur_paths[i]);
                        next_abund.push_back(cur_abund[i]);
                    }
                }
                std::vector<double> tot_pre(Dp, 0.0);
                for (int i = 0; i < nv; ++i) for (int j = 0; j < Dp; ++j) tot_pre[j] += X[i][j];
                std::vector<std::vector<int>> matched_paths;
                std::vector<double> raw_weights;
                double raw_sum = 0.0;
                for (int i = 0; i < Dp; ++i) {
                    std::vector<int> active_js;
                    for (int j = 0; j < Ds; ++j) if (M_best[i][j] >= 0.10) active_js.push_back(j);
                    if (active_js.empty()) {
                        int best_j = static_cast<int>(std::max_element(M_best[i].begin(), M_best[i].end()) - M_best[i].begin());
                        active_js.push_back(best_j);
                    }
                    double sub_s = 0.0;
                    for (int j : active_js) sub_s += M_best[i][j];
                    for (int j : active_js) {
                        std::vector<int> comb = pres[i];
                        comb.push_back(b);
                        comb.insert(comb.end(), sufs[j].begin(), sufs[j].end());
                        double w_ij = tot_pre[i] * (M_best[i][j] / std::max(sub_s, 1e-12));
                        matched_paths.push_back(std::move(comb));
                        raw_weights.push_back(w_ij);
                        raw_sum += w_ij;
                    }
                }
                if (!matched_paths.empty() && bridge_abund > 0.0 && raw_sum > 0.0) {
                    for (size_t k = 0; k < matched_paths.size(); ++k) {
                        next_paths.push_back(std::move(matched_paths[k]));
                        next_abund.push_back(bridge_abund * (raw_weights[k] / raw_sum));
                    }
                    cur_paths = std::move(next_paths);
                    cur_abund = std::move(next_abund);
                    any_phased = true;
                } else {
                    still_unphased.push_back(b);
                }
            }
            if (any_phased) {
                sol.paths = std::move(cur_paths);
                sol.abundances = std::move(cur_abund);
                sol.unphased_bridges = std::move(still_unphased);
                sol.cross_cell_phased = true;
            }
        }
    }

    // Empirical-Bayes per-cell MAP-EM for --cell-matrix (uses exact geometric K_ij and Gamma prior centered on bulk pi_bar)
    if (!sol.paths.empty()) {
        bool has_cells = false;
        for (const auto& m : meus) if (m.cell_id != 0) { has_cells = true; break; }
        if (has_cells) {
            size_t P = sol.paths.size();
            sol.cell_abundances.resize(P);
            double sum_ab = 0.0;
            for (double a : sol.abundances) sum_ab += std::max(0.0, a);
            std::vector<double> pi_bar(P, 1.0 / static_cast<double>(P));
            if (sum_ab > 1e-12) for (size_t j = 0; j < P; ++j) pi_bar[j] = std::max(0.0, sol.abundances[j]) / sum_ab;

            std::map<std::tuple<std::vector<int>, std::vector<int>, uint8_t>, size_t> cls_idx;
            for (size_t i = 0; i < M; ++i) cls_idx[{classes[i].path, classes[i].mate_path, classes[i].channel_id}] = i;

            std::vector<std::vector<double>> final_K(P);
            for (size_t j = 0; j < P; ++j) final_K[j] = build_K_col(sol.paths[j]);

            std::unordered_map<uint32_t, std::vector<std::pair<size_t, double>>> cell_obs;
            std::unordered_map<uint32_t, double> cell_N;
            for (const auto& m : meus) {
                if (m.cell_id == 0) continue;
                auto it = cls_idx.find({m.path, m.mate_path, m.channel_id});
                if (it != cls_idx.end()) {
                    cell_obs[m.cell_id].push_back({it->second, m.weight});
                    cell_N[m.cell_id] += m.weight;
                }
            }
            constexpr double kappa = 2.0;  // weakly informative Gamma empirical-Bayes concentration (mode N_c * pi_bar)
            std::vector<double> th_c(P), acc(P);
            for (const auto& [cid, obs] : cell_obs) {
                double Nc = std::max(cell_N[cid], 1e-6);
                for (size_t j = 0; j < P; ++j) th_c[j] = Nc * pi_bar[j];
                double denom_scale = (kappa / Nc) + 1.0;
                for (int it = 0; it < 15; ++it) {
                    std::fill(acc.begin(), acc.end(), 0.0);
                    for (const auto& [ci, w] : obs) {
                        double lam_c = 1e-15;
                        for (size_t j = 0; j < P; ++j) lam_c += final_K[j][ci] * th_c[j];
                        double r = w / lam_c;
                        for (size_t j = 0; j < P; ++j) if (final_K[j][ci] > 0.0) acc[j] += final_K[j][ci] * r;
                    }
                    double max_d = 0.0;
                    for (size_t j = 0; j < P; ++j) {
                        double nt = (kappa * pi_bar[j] + th_c[j] * acc[j]) / denom_scale;
                        max_d = std::max(max_d, std::abs(nt - th_c[j]));
                        th_c[j] = nt;
                    }
                    if (max_d < 1e-5 * Nc) break;
                }
                for (size_t j = 0; j < P; ++j) if (th_c[j] > 1e-6) sol.cell_abundances[j][cid] = th_c[j];
            }
        }
    }


    // Stitch sequences if de novo node sequences exist
    if (!dag.node_seqs.empty()) {
        sol.sequences.reserve(sol.paths.size());
        for (const auto& p : sol.paths) {
            std::string seq = dag.node_seqs[p[0]];
            for (size_t i = 1; i < p.size(); ++i) {
                const std::string& ns = dag.node_seqs[p[i]];
                size_t ov = 0;
                if (dag.k_overlap > 0 && seq.size() >= static_cast<size_t>(dag.k_overlap) &&
                    ns.size() >= static_cast<size_t>(dag.k_overlap) &&
                    seq.compare(seq.size() - dag.k_overlap, dag.k_overlap, ns, 0, dag.k_overlap) == 0) {
                    ov = static_cast<size_t>(dag.k_overlap);
                } else {
                    size_t max_ov = std::min({static_cast<size_t>(31), seq.size(), ns.size()});
                    for (size_t L = max_ov; L > 0; --L) {
                        if (seq.compare(seq.size() - L, L, ns, 0, L) == 0) { ov = L; break; }
                    }
                }
                seq.append(ns, ov, std::string::npos);
            }
            sol.sequences.push_back(std::move(seq));
        }
    }
    return sol;
}

// ---------------------------------------------------------------------------
// 8. Native C++20/OpenMP 2-Bit Packed De Novo Assembler (FASTQ/FASTA -> FASTA)
// ---------------------------------------------------------------------------
static inline int base_to_2bit(char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': case 'U': case 'u': return 3;
        default: return -1;
    }
}


static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}


static inline void revcomp_into(const std::string& s, std::string& out) {
    out.resize(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[s.size() - 1 - i];
        switch (c) {
            case 'A': case 'a': out[i] = 'T'; break;
            case 'C': case 'c': out[i] = 'G'; break;
            case 'G': case 'g': out[i] = 'C'; break;
            case 'T': case 't': case 'U': case 'u': out[i] = 'A'; break;
            default: out[i] = 'N'; break;
        }
    }
}

static inline std::string revcomp_str(const std::string& s) {
    std::string out;
    revcomp_into(s, out);
    return out;
}

// Fast FASTQ / FASTQ.gz / FASTA reader using zlib
static inline uint64_t revcomp_kmer(uint64_t km, int k) {
    uint64_t rc = 0;
    for (int i = 0; i < k; ++i) {
        rc = (rc << 2) | (3ULL - (km & 3ULL));
        km >>= 2;
    }
    return rc;
}

static inline uint64_t canonical_kmer(uint64_t km, int k) {
    uint64_t rc = revcomp_kmer(km, k);
    return (km < rc) ? km : rc;
}

class GzTextWriter {
    FILE* fp = nullptr;
    gzFile gz = nullptr;
    bool is_stdout = false;
    bool bad = false;
public:
    bool open(const std::string& path) {
        close();
        bad = false;
        is_stdout = (path == "-");
        const bool is_gz = !is_stdout && path.size() >= 3 && path.compare(path.size() - 3, 3, ".gz") == 0;
        if (is_stdout) { fp = stdout; return true; }
        if (is_gz) {
            gz = gzopen(path.c_str(), "wb");
            if (!gz) { bad = true; return false; }
            gzbuffer(gz, 1 << 18);
            return true;
        }
        fp = std::fopen(path.c_str(), "w");
        if (!fp) { bad = true; return false; }
        return true;
    }
    bool write_str(const std::string& s) {
        if (bad) return false;
        if (s.empty()) return true;
        if (gz) {
            const char* p = s.data();
            size_t left = s.size();
            while (left > 0) {
                unsigned n = static_cast<unsigned>(std::min<size_t>(left, 1u << 28));
                if (gzwrite(gz, p, n) != static_cast<int>(n)) { bad = true; return false; }
                p += n; left -= n;
            }
            return true;
        }
        if (std::fwrite(s.data(), 1, s.size(), fp) != s.size()) { bad = true; return false; }
        return true;
    }
    bool close() {
        bool ok = !bad;
        if (gz) {
            gzFile g = gz; gz = nullptr;
            if (gzclose(g) != Z_OK) ok = false;
        } else if (fp) {
            FILE* h = fp; fp = nullptr;
            if (is_stdout) {
                if (std::fflush(h) != 0 || std::ferror(h) != 0) ok = false;
            } else {
                if (std::ferror(h) != 0) ok = false;
                if (std::fclose(h) != 0) ok = false;
            }
        }
        is_stdout = false;
        bad = !ok;
        return ok;
    }
    ~GzTextWriter() { close(); }
};

class StreamingSeqReader {
public:
    gzFile fp = nullptr;
    std::vector<char> buf;
    bool is_fastq = false;
    bool is_fasta = false;
    std::string pending_hdr;
    bool eof_flag = false;
    bool io_error = false;
    bool saw_gz_magic = false;

    bool open(const std::string& path) {
        close();
        is_fastq = is_fasta = eof_flag = io_error = saw_gz_magic = false;
        pending_hdr.clear();
        {
            FILE* probe = std::fopen(path.c_str(), "rb");
            if (!probe) return false;
            unsigned char mg[2] = {0, 0};
            if (std::fread(mg, 1, 2, probe) == 2 && mg[0] == 0x1f && mg[1] == 0x8b) saw_gz_magic = true;
            std::fclose(probe);
        }
        fp = gzopen(path.c_str(), "rb");
        if (!fp) return false;
        gzbuffer(fp, 1 << 20);
        buf.resize(1 << 20);
        std::string first;
        while (readline(first)) {
            if (!first.empty()) break;
        }
        if (io_error) { eof_flag = true; return true; }
        if (first.empty()) {
            int zerr = Z_OK;
            (void)gzerror(fp, &zerr);
            if (zerr != Z_OK && zerr != Z_STREAM_END) io_error = true;
            if (saw_gz_magic && !gzeof(fp)) io_error = true;
            eof_flag = true;
            return true;
        }
        if (first[0] == '@') { is_fastq = true; pending_hdr = std::move(first); }
        else if (first[0] == '>') { is_fasta = true; pending_hdr = std::move(first); }
        else { io_error = true; eof_flag = true; }
        return true;
    }
    bool close() {
        bool ok = !io_error;
        if (fp) {
            int zerr = Z_OK;
            (void)gzerror(fp, &zerr);
            if (zerr != Z_OK && zerr != Z_STREAM_END) ok = false;
            int zrc = gzclose(fp);
            fp = nullptr;
            if (zrc != Z_OK) ok = false;
        }
        if (!ok) io_error = true;
        return ok;
    }
    ~StreamingSeqReader() { close(); }

    bool readline(std::string& line) {
        line.clear();
        while (true) {
            char* res = gzgets(fp, buf.data(), static_cast<int>(buf.size()));
            if (!res) {
                int zerr = Z_OK;
                (void)gzerror(fp, &zerr);
                if (zerr != Z_OK && zerr != Z_STREAM_END) io_error = true;
                return !line.empty();
            }
            size_t len = std::strlen(res);
            bool eol = (len > 0 && res[len - 1] == '\n');
            while (len > 0 && (res[len - 1] == '\n' || res[len - 1] == '\r')) --len;
            line.append(res, len);
            if (eol) return true;
        }
    }

    size_t read_chunk(std::vector<std::string>& out, size_t max_n, std::vector<std::string>* out_qual = nullptr) {
        if (out_qual) out_qual->clear();
        out.clear();
        if (eof_flag || io_error || !fp) return 0;
        std::string line, seq, plus, qual;
        if (is_fastq) {
            while (out.size() < max_n) {
                if (pending_hdr.empty()) {
                    while (readline(pending_hdr)) {
                        if (!pending_hdr.empty()) break;
                    }
                    if (pending_hdr.empty()) { eof_flag = true; break; }
                }
                if (pending_hdr[0] != '@') { io_error = true; eof_flag = true; break; }
                pending_hdr.clear();
                if (!readline(seq)) { io_error = true; eof_flag = true; break; }
                if (!readline(plus) || plus.empty() || plus[0] != '+') { io_error = true; eof_flag = true; break; }
                if (!readline(qual) || qual.size() != seq.size()) { io_error = true; eof_flag = true; break; }
                if (qual.size() == seq.size()) {
                    size_t end_q = seq.size();
                    while (end_q > 0 && static_cast<unsigned char>(qual[end_q - 1]) <= static_cast<unsigned char>('#')) --end_q;
                    size_t beg_q = 0;
                    while (beg_q < end_q && static_cast<unsigned char>(qual[beg_q]) <= static_cast<unsigned char>('#')) ++beg_q;
                    if ((seq.size() - end_q >= 20 || beg_q >= 20) && (end_q - beg_q) >= 20) {
                        bool has_hiq = false;
                        for (size_t qi = beg_q; qi < end_q; ++qi) {
                            if (static_cast<unsigned char>(qual[qi]) >= static_cast<unsigned char>('+')) { has_hiq = true; break; }
                        }
                        if (has_hiq) {
                            if (seq.size() - end_q >= 20) std::fill(seq.begin() + end_q, seq.end(), 'N');
                            if (beg_q >= 20) std::fill(seq.begin(), seq.begin() + beg_q, 'N');
                        }
                    }
                }
                if (!seq.empty()) {
                    if (out_qual) {
                        if (qual.size() == seq.size()) out_qual->push_back(std::move(qual));
                        else out_qual->emplace_back();
                    }
                    out.push_back(std::move(seq));
                }
            }
        } else if (is_fasta) {
            while (out.size() < max_n) {
                if (pending_hdr.empty()) { eof_flag = true; break; }
                seq.clear();
                bool got_next = false;
                while (readline(line)) {
                    if (!line.empty() && line[0] == '>') { pending_hdr = std::move(line); got_next = true; break; }
                    seq.append(line);
                }
                if (!got_next) { pending_hdr.clear(); eof_flag = true; }
                if (!seq.empty()) {
                    if (out_qual) out_qual->emplace_back();
                    out.push_back(std::move(seq));
                }
            }
        }
        return out.size();
    }
};

struct HyperLogLog14 {
    static constexpr int P = 14;
    static constexpr size_t M = 1ULL << P;
    std::array<uint8_t, M> regs{};

    inline void add_hash(uint64_t h) {
        size_t idx = h >> (64 - P);
        uint64_t w = (h << P) | (1ULL << (P - 1));
        uint8_t rho = static_cast<uint8_t>(__builtin_clzll(w) + 1);
        if (rho > regs[idx]) regs[idx] = rho;
    }

    double estimate() const {
        double sum = 0.0;
        int zeros = 0;
        for (size_t i = 0; i < M; ++i) {
            sum += std::ldexp(1.0, -static_cast<int>(regs[i]));
            if (regs[i] == 0) ++zeros;
        }
        double alpha = 0.7213 / (1.0 + 1.079 / static_cast<double>(M));
        double est = alpha * static_cast<double>(M) * static_cast<double>(M) / sum;
        if (est <= 2.5 * static_cast<double>(M) && zeros > 0)
            est = static_cast<double>(M) * std::log(static_cast<double>(M) / static_cast<double>(zeros));
        return est;
    }
};

struct KmerEntry {
    uint64_t key = UINT64_MAX;
    uint32_t total = 0;
    union {
        uint32_t ext_fail = 0;
        int32_t u_pos;
    };
    union {
        uint32_t out_cnt[4];
        int32_t trans_uid[4];
    };
    uint8_t out_mask = 0;
    uint8_t in_mask = 0;
    uint8_t vis_mask = 0;
    KmerEntry() : out_cnt{0, 0, 0, 0} {}
};

class FlatKmerTable {
public:
    std::vector<KmerEntry> slots;
    size_t mask = 0;
    size_t count = 0;

    explicit FlatKmerTable(size_t init_cap = 1 << 16) {
        size_t cap = 1;
        while (cap < init_cap) cap <<= 1;
        slots.resize(cap);
        mask = cap - 1;
    }

    void rehash(size_t new_cap) {
        std::vector<KmerEntry> old = std::move(slots);
        slots.assign(new_cap, KmerEntry{});
        mask = new_cap - 1;
        count = 0;
        for (auto& e : old) {
            if (e.key != UINT64_MAX) {
                size_t idx = splitmix64(e.key) & mask;
                while (slots[idx].key != UINT64_MAX) idx = (idx + 1) & mask;
                slots[idx] = e;
                ++count;
            }
        }
    }

    KmerEntry& get_or_insert(uint64_t key) {
        if ((count + 1) * 10 >= slots.size() * 7) rehash(slots.size() << 1);
        size_t idx = splitmix64(key) & mask;
        while (true) {
            if (slots[idx].key == key) return slots[idx];
            if (slots[idx].key == UINT64_MAX) { slots[idx].key = key; ++count; return slots[idx]; }
            idx = (idx + 1) & mask;
        }
    }

    KmerEntry* find_mut(uint64_t key) {
        size_t idx = splitmix64(key) & mask;
        while (true) {
            if (slots[idx].key == key) return &slots[idx];
            if (slots[idx].key == UINT64_MAX) return nullptr;
            idx = (idx + 1) & mask;
        }
    }
    const KmerEntry* find(uint64_t key) const {
        size_t idx = splitmix64(key) & mask;
        while (true) {
            if (slots[idx].key == key) return &slots[idx];
            if (slots[idx].key == UINT64_MAX) return nullptr;
            idx = (idx + 1) & mask;
        }
    }
};


struct ShardedKmerTable {
    static constexpr size_t N_SHARDS = 64;
    std::array<FlatKmerTable, N_SHARDS> shards;

    explicit ShardedKmerTable(size_t total_init_cap = 1ULL << 16) {
        size_t per_s = std::max<size_t>(1ULL << 10, (total_init_cap + N_SHARDS - 1) / N_SHARDS);
        for (size_t s = 0; s < N_SHARDS; ++s) shards[s] = FlatKmerTable(per_s);
    }

    static inline size_t shard_of(uint64_t key) {
        return (splitmix64(key) >> 58) & (N_SHARDS - 1);
    }

    inline KmerEntry& get_or_insert_in(size_t s, uint64_t key) {
        return shards[s].get_or_insert(key);
    }
    inline KmerEntry* find_mut(uint64_t key) {
        return shards[shard_of(key)].find_mut(key);
    }
    inline const KmerEntry* find(uint64_t key) const {
        return shards[shard_of(key)].find(key);
    }
    void clear_all() {
        for (size_t s = 0; s < N_SHARDS; ++s) {
            shards[s].slots.clear();
            shards[s].slots.shrink_to_fit();
            shards[s].count = 0;
        }
    }
};

struct DeNovoStats {
    int status = 0;
    int k_used = 0;
    double eps_hat = 0.005;
    int n_unitigs = 0;
    int n_loci = 0;
    int n_transcripts = 0;
};

static DeNovoStats run_denovo_pipeline(
    const std::vector<std::string>& r1_files,
    const std::vector<std::string>& r2_files,
    const std::string& out_fasta_path,
    int n_threads,
    int stranded_mode
) {
    DeNovoStats stats;
    // Calibration also runs in parallel. Resolve the request before it
    // starts and restore the caller's thread setting on every return.
    n_threads = denovo_threads(n_threads);
#ifdef _OPENMP
    struct OmpThreadGuard {
        int prev;
        explicit OmpThreadGuard(int nt) : prev(omp_get_max_threads()) {
            if (nt > 0) omp_set_num_threads(nt);
        }
        ~OmpThreadGuard() { omp_set_num_threads(prev); }
    } omp_guard(n_threads);
#endif
    if (r1_files.empty()) { stats.status = -2; return stats; }
    bool is_paired = !r2_files.empty();
    if (is_paired && r1_files.size() != r2_files.size()) { stats.status = -3; return stats; }
    if (is_paired) {
        wpe::PeRunStats pst = wpe::run_denovo_pe(r1_files, r2_files, out_fasta_path, n_threads, stranded_mode);
        stats.status = pst.status;
        stats.k_used = pst.k_used;
        stats.eps_hat = pst.eps_hat;
        stats.n_unitigs = static_cast<int>(pst.n_unitigs);
        stats.n_loci = static_cast<int>(pst.n_loci);
        stats.n_transcripts = static_cast<int>(pst.n_transcripts);
        return stats;
    }

    constexpr size_t kChunkReads = 65536;
    auto stream_all_chunks = [&](auto&& fn_chunk) -> int {
        std::vector<std::string> c1, c2;
        c1.reserve(kChunkReads);
        c2.reserve(kChunkReads);
        for (size_t fi = 0; fi < r1_files.size(); ++fi) {
            StreamingSeqReader sr1, sr2;
            if (!sr1.open(r1_files[fi])) return -2;
            if (is_paired && !sr2.open(r2_files[fi])) return -2;
            if (sr1.io_error || (is_paired && sr2.io_error)) return -4;
            while (true) {
                size_t n1 = sr1.read_chunk(c1, kChunkReads);
                size_t n2 = is_paired ? sr2.read_chunk(c2, kChunkReads) : 0;
                if (sr1.io_error || (is_paired && sr2.io_error)) return -4;
                if (is_paired && n1 != n2) return -3;
                if (n1 == 0) break;
                if (stranded_mode == 2) {
                    for (auto& s : c1) s = revcomp_str(s);
                } else if (is_paired) {
                    for (auto& s : c2) s = revcomp_str(s);
                }
                fn_chunk(c1, c2);
            }
            if (!sr1.close() || (is_paired && !sr2.close())) return -4;
        }
        return 0;
    };

    auto _t_dn_start = std::chrono::steady_clock::now();
    auto _t_pass = _t_dn_start;
    // Pass 0: streaming HLL and solid-word sketch, length histogram and routing sample.
    // A single-end stream may also populate a compact cache for the layout engine.
    constexpr size_t LR_MIN_LENGTH = 250;
    std::vector<wl::Read> lr_reads;
    constexpr uint64_t bloom_start = 5000000ULL;
    auto bloom_width = [](double distinct) {
        double target_slots = std::max(static_cast<double>(1ULL << 25), 32.0 * distinct);
        size_t bits = 22;
        while (bits < 34 && static_cast<double>(1ULL << bits) < target_slots) ++bits;
        return bits;
    };
    HyperLogLog14 hll_raw;
    uint64_t n_bp = 0, n_reads_total = 0;
    // Exact zero-hash Pass-0 read-length histogram (100% deterministic over all reads)
    std::vector<uint64_t> len_hist_fast(8192, 0);
    std::map<size_t, uint64_t> len_hist_tail;
    uint64_t len_hist_tot = 0;
    // Order-invariant bottom-K sample used strictly for binary short-vs-noisy-LR routing (not LR k_m calibration)
    std::priority_queue<std::pair<uint64_t, std::string>> seq_kmv;
    std::unordered_set<uint64_t> seq_kmv_seen;
    seq_kmv_seen.reserve(8192);
    auto seq_content_hash = [](const std::string& s, bool canonical_rc) -> uint64_t {
        uint64_t hf = 14695981039346656037ULL ^ static_cast<uint64_t>(s.size());
        for (char c : s) {
            int b = wl::b2i(c);
            hf ^= static_cast<uint64_t>(b + 2);
            hf *= 1099511628211ULL;
        }
        uint64_t h1 = splitmix64(hf);
        if (!canonical_rc) return h1;
        uint64_t hr = 14695981039346656037ULL ^ static_cast<uint64_t>(s.size());
        for (size_t i = s.size(); i > 0; --i) {
            int b = wl::b2i(s[i - 1]);
            int br = (b >= 0) ? (3 - b) : -1;
            hr ^= static_cast<uint64_t>(br + 2);
            hr *= 1099511628211ULL;
        }
        return std::min(h1, splitmix64(hr));
    };

    constexpr size_t SUB_BITS = 25;
    constexpr size_t SUB_MASK = (1ULL << SUB_BITS) - 1ULL;
    std::vector<uint8_t> sub_sketch(1ULL << (SUB_BITS - 2), 0);
    uint64_t sub_solid_distinct = 0, sub_obs_total = 0, sub_obs_solid = 0;
    constexpr int K_SKETCH = 21;
    constexpr uint64_t KM_SKETCH_MASK = (1ULL << (2 * K_SKETCH)) - 1ULL;

    auto scan_pass0 = [&](const std::string& r, uint64_t ch) {
        ++n_reads_total;
        n_bp += r.size();
        if (r.size() < 8192) ++len_hist_fast[r.size()];
        else ++len_hist_tail[r.size()];
        ++len_hist_tot;
        if (!is_paired) {
            bool is_uns = (stranded_mode == 0 || stranded_mode == 3);
            if ((seq_kmv.size() < 4096 || ch < seq_kmv.top().first) && seq_kmv_seen.find(ch) == seq_kmv_seen.end()) {
                std::string rs = lr_norm_dna(r);
                if (is_uns) {
                    std::string rc_s = revcomp_str(rs);
                    if (rc_s < rs) rs = std::move(rc_s);
                }
                if (seq_kmv.size() == 4096) { seq_kmv_seen.erase(seq_kmv.top().first); seq_kmv.pop(); }
                seq_kmv_seen.insert(ch);
                seq_kmv.push({ch, std::move(rs)});
            }
        }
    };

    // Hash and collect in parallel. Register maxima commute; the count-min
    // sketch does not, so replay its sampled words in the exact stream order.
    auto scan_chunk = [&](const std::vector<std::string>& chunk, std::vector<std::string>* qualities, auto&& read_next) {
        if (chunk.empty()) return;
        const int io = !is_paired;
        const int groups = std::max(1, omp_get_max_threads() - io);
        const size_t first = lr_reads.size();
        if (qualities) lr_reads.resize(first + chunk.size());
        const bool is_uns = stranded_mode == 0 || stranded_mode == 3;
        std::vector<uint64_t> seq_hash(chunk.size());
        std::vector<HyperLogLog14> regs(groups);
        std::vector<std::vector<uint64_t>> sampled(groups);
#pragma omp parallel for schedule(static)
        for (int z = -io; z < groups; ++z) {
            if (z == -1) { read_next(); continue; }
            size_t a = z * chunk.size() / groups, b = (z + 1) * chunk.size() / groups;
            for (size_t i = a; i < b; ++i) {
                const std::string& r = chunk[i];
                if (!is_paired) seq_hash[i] = seq_content_hash(r, is_uns);
                if (qualities) {
                    std::string copy = r;
                    wl::prepare_read(lr_reads[first + i], copy, (*qualities)[i], !is_uns);
                }
                uint64_t km = 0, rc = 0;
                int valid = 0;
                for (char c : r) {
                    int base = wl::b2i(c);
                    if (base < 0) { valid = 0; km = rc = 0; continue; }
                    km = ((km << 2) | (uint64_t)base) & KM_SKETCH_MASK;
                    rc = (rc >> 2) | ((uint64_t)(3 - base) << (2 * (K_SKETCH - 1)));
                    if (++valid < K_SKETCH) continue;
                    uint64_t ck = std::min(km, rc), h = splitmix64(ck);
                    regs[z].add_hash(h);
                    if ((h & 63ULL) == 0ULL) sampled[z].push_back(ck);
                }
            }
        }
        for (size_t i = 0; i < chunk.size(); ++i) scan_pass0(chunk[i], seq_hash[i]);
        for (int z = 0; z < groups; ++z) {
            for (size_t i = 0; i < hll_raw.regs.size(); ++i)
                hll_raw.regs[i] = std::max(hll_raw.regs[i], regs[z].regs[i]);
            for (uint64_t ck : sampled[z]) {
                uint64_t h = splitmix64(ck);
                ++sub_obs_total;
                uint64_t s1 = (h >> 6) & SUB_MASK;
                uint64_t s2 = splitmix64(ck ^ 0x517cc1b727220a95ULL) & SUB_MASK;
                uint8_t c1v = (sub_sketch[s1 >> 2] >> ((s1 & 3) * 2)) & 3;
                uint8_t c2v = (sub_sketch[s2 >> 2] >> ((s2 & 3) * 2)) & 3;
                uint8_t mn_before = std::min(c1v, c2v);
                if (c1v < 3) sub_sketch[s1 >> 2] = static_cast<uint8_t>((sub_sketch[s1 >> 2] & ~(3 << ((s1 & 3) * 2))) | ((c1v + 1) << ((s1 & 3) * 2)));
                if (c2v < 3) sub_sketch[s2 >> 2] = static_cast<uint8_t>((sub_sketch[s2 >> 2] & ~(3 << ((s2 & 3) * 2))) | ((c2v + 1) << ((s2 & 3) * 2)));
                if (mn_before == 1) ++sub_solid_distinct;
                if (mn_before >= 1) ++sub_obs_solid;
            }
        }
    };

    // Double buffer one file at a time. Estimation always uses the original
    // untrimmed records. Keep a provisional copy only while the prefix median
    // is in the long-read range. This affects I/O, never routing: if the cache
    // was discarded and the full-stream test chooses layout, reread as below.
    auto scan_single = [&]() -> int {
        std::vector<std::string> a, b, qa, qb;
        bool cache = true;
        uint64_t n_short = 0;
        size_t packed = 0;
        auto discard = [&] {
            std::vector<wl::Read>().swap(lr_reads);
            cache = false;
        };
        for (auto& file : r1_files) {
            StreamingSeqReader sr;
            if (!sr.open(file)) return -2;
            if (sr.io_error) return -4;
            auto read_next = [&]() {
                sr.read_chunk(b, 4096, &qb);
                if (stranded_mode == 2) {
                    for (auto& s : b) s = revcomp_str(s);
                    for (auto& q : qb) std::reverse(q.begin(), q.end());
                }
            };
            read_next();
            while (!b.empty()) {
                a.swap(b);
                qa.swap(qb);
                if (cache) {
                    for (auto& r : a) n_short += r.size() < LR_MIN_LENGTH;
                    if (n_short > (n_reads_total + a.size()) / 2) discard();
                }
                const size_t first = lr_reads.size();
                scan_chunk(a, cache ? &qa : nullptr, read_next);
                if (cache) {
                    // The graph route streams its input. Bound speculative
                    // storage by the space its counting filter would take
                    // on this prefix (plus at most one input block).
                    for (size_t i = first; i < lr_reads.size(); ++i)
                        packed += lr_reads[i].bases.capacity() + lr_reads[i].qualities.capacity();
                    if (n_bp >= bloom_start) {
                        size_t bytes = 1ULL << (bloom_width(hll_raw.estimate()) - 2);
                        if (packed + lr_reads.capacity() * sizeof(wl::Read) > bytes) discard();
                    }
                }
            }
            if (!sr.close()) return -4;
        }
        return 0;
    };
    int rc0 = is_paired ? stream_all_chunks([&](const std::vector<std::string>& c1, const std::vector<std::string>& c2) {
        scan_chunk(c1, nullptr, [](){});
        scan_chunk(c2, nullptr, [](){});
    }) : scan_single();
    if (rc0 != 0) { stats.status = rc0; return stats; }
    if (n_reads_total == 0 || len_hist_tot == 0) {
        GzTextWriter empty_out;
        if (!empty_out.open(out_fasta_path) || !empty_out.close()) { stats.status = -6; return stats; }
        return stats;
    }
    std::vector<std::string> seq_res;
    seq_res.reserve(seq_kmv.size());
    while (!seq_kmv.empty()) { seq_res.push_back(seq_kmv.top().second); seq_kmv.pop(); }
    sub_sketch.clear();
    sub_sketch.shrink_to_fit();

    size_t med_len = 150;
    {
        uint64_t target = len_hist_tot / 2, acc = 0;
        bool found = false;
        for (size_t li = 0; li < 8192; ++li) {
            if (len_hist_fast[li] == 0) continue;
            acc += len_hist_fast[li];
            if (acc > target) { med_len = li; found = true; break; }
        }
        if (!found) {
            for (const auto& kv : len_hist_tail) {
                acc += kv.second;
                if (acc > target) { med_len = kv.first; break; }
            }
        }
    }
    double d_raw = std::max(1000.0, hll_raw.estimate());
    double g_solid = std::max(2000.0, static_cast<double>(sub_solid_distinct) * 64.0);

    // Long-read layout engine dispatch for single-end reads (median length >= 250 bp):
    // Estimate pairwise banded edit rate on the Pass-0 reservoir and route single-end reads with >= 3
    // overlapping pairs and either (med_len >= 250 && (eps_df > 0.001 || med_len >= 600)) or eps_df > 0.015 to the
    // self-calibrating open-syncmer layout + consensus engine.
    if (!is_paired && seq_res.size() >= 4) {
        int n_probe_pairs = 0;
        bool allow_rc_p0 = (stranded_mode == 0 || stranded_mode == 3);
        double eps_df = lr_estimate_depth_free_error(seq_res, allow_rc_p0, n_probe_pairs);
        seq_res.clear();
        seq_res.shrink_to_fit();
        if (n_probe_pairs >= 3 && ((med_len >= LR_MIN_LENGTH && (eps_df > 0.001 || med_len >= 600)) || eps_df > 0.015)) {
            int rc_lr = 0;
            if (lr_reads.empty()) {
                lr_reads.reserve(static_cast<size_t>(n_reads_total));
                std::vector<std::string> c1, q1;
                // Fold a block into packed reads before loading the next. Keep
                // the parser's scratch space proportional to one short-read
                // block, even when the median molecule is several kb long.
                const size_t block = std::max<size_t>(1, kChunkReads * 150 / std::max<size_t>(150, med_len));
                c1.reserve(block);
                q1.reserve(block);
                for (size_t fi = 0; fi < r1_files.size(); ++fi) {
                    StreamingSeqReader sr1;
                    if (!sr1.open(r1_files[fi])) { rc_lr = -2; break; }
                    if (sr1.io_error) { rc_lr = -4; break; }
                    while (true) {
                        size_t n1 = sr1.read_chunk(c1, block, &q1);
                        if (sr1.io_error) { rc_lr = -4; break; }
                        if (n1 == 0) break;
                        const size_t first = lr_reads.size();
                        lr_reads.resize(first + n1);
#pragma omp parallel for schedule(static)
                        for (size_t i = 0; i < n1; ++i) {
                            if (stranded_mode == 2) {
                                c1[i] = revcomp_str(c1[i]);
                                std::reverse(q1[i].begin(), q1[i].end());
                            }
                            wl::prepare_read(lr_reads[first + i], c1[i], q1[i], !allow_rc_p0);
                        }
                    }
                }
            }
            if (rc_lr != 0) { stats.status = rc_lr; return stats; }
            int km_u = 12, nl_u = 0;
            int lr_sm = (stranded_mode == 2) ? 1 : stranded_mode;
            auto lr_isos = run_denovo_longread_core(std::move(lr_reads), n_threads, lr_sm, km_u, nl_u);
            GzTextWriter fout;
            if (!fout.open(out_fasta_path)) { stats.status = -6; return stats; }
            for (const auto& x : lr_isos) {
                std::string rec = ">WEFT_L" + std::to_string(x.locus_id) + "_T" + std::to_string(x.iso_idx) +
                                  " abundance=" + std::to_string(x.support) + " len=" + std::to_string(x.seq.size()) +
                                  " mode=longread_denovo\n" + x.seq + "\n";
                if (!fout.write_str(rec)) { stats.status = -6; return stats; }
            }
            if (!fout.close()) { stats.status = -6; return stats; }
            stats.k_used = km_u;
            stats.eps_hat = eps_df;
            stats.n_unitigs = static_cast<int>(lr_isos.size());
            stats.n_loci = nl_u;
            stats.n_transcripts = static_cast<int>(lr_isos.size());
            stats.status = 0;
            return stats;
        }
    } else {
        seq_res.clear();
        seq_res.shrink_to_fit();
    }

    std::vector<wl::Read>().swap(lr_reads);
    // Depth-invariant k derived from solid k-mer cardinality G_solid
    double g_ds = 2.0 * g_solid;
    int k_dim = static_cast<int>(std::ceil(std::log((g_ds * g_ds) / 0.001) / std::log(4.0)));
    int k = std::max(19, std::min(31, k_dim));
    k = std::min(k, std::max(15, static_cast<int>(med_len / 3)));
    if ((k & 1) == 0) --k;
    stats.k_used = k;

    const uint64_t k_mask = (k == 32) ? UINT64_MAX : ((1ULL << (2 * k)) - 1ULL);
    bool add_rc = (stranded_mode == 0);

    bool log_prog = (n_reads_total >= 100000ULL);
    auto log_stage = [&](const char* msg, uint64_t v1 = 0, uint64_t v2 = 0) {
        if (!log_prog) return;
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - _t_pass).count();
        double tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - _t_dn_start).count();
        if (v2 > 0)
            std::fprintf(stderr, "[weft] %-22s %6.2fs (total %6.2fs) | %llu / %llu\n", msg, dt, tot, (unsigned long long)v1, (unsigned long long)v2);
        else if (v1 > 0)
            std::fprintf(stderr, "[weft] %-22s %6.2fs (total %6.2fs) | %llu\n", msg, dt, tot, (unsigned long long)v1);
        else
            std::fprintf(stderr, "[weft] %-22s %6.2fs (total %6.2fs)\n", msg, dt, tot);
        std::fflush(stderr);
        _t_pass = std::chrono::steady_clock::now();
    };
    log_stage("Pass 0 calibration", n_reads_total, static_cast<uint64_t>(k));

    int nt_dn = 1;
#ifdef _OPENMP
    nt_dn = std::max(1, omp_get_max_threads());
#endif

    // Pass 1 : Data-Sized Canonical 2-Bit Counting Bloom Filter (64-slice OpenMP parallel, zero locks!)
    bool use_bloom = n_bp >= bloom_start;
    size_t bloom_bits = use_bloom ? bloom_width(d_raw) : 22;
    const size_t bloom_mask = (1ULL << bloom_bits) - 1ULL;
    const size_t bloom_shift = bloom_bits - 6;  // top 6 bits -> 64 disjoint byte slices!
    std::vector<uint8_t> bloom;
    if (use_bloom) {
        bloom.assign(1ULL << (bloom_bits - 2), 0);
        int rc1 = stream_all_chunks([&](const std::vector<std::string>& c1, const std::vector<std::string>& c2) {
            std::vector<std::array<std::vector<uint64_t>, 64>> tl_h(nt_dn);
            auto process_vec = [&](const std::vector<std::string>& vec) {
                for (size_t b0 = 0; b0 < vec.size(); b0 += 8192) {
                    size_t b1 = std::min(vec.size(), b0 + 8192);
                    for (auto& tb : tl_h) for (auto& bv : tb) bv.clear();
#pragma omp parallel
                    {
                        int tid = 0;
#ifdef _OPENMP
                        tid = omp_get_thread_num();
#endif
                        auto& buckets = tl_h[tid];
#pragma omp for schedule(static)
                        for (size_t i = b0; i < b1; ++i) {
                            const auto& r = vec[i];
                            uint64_t km = 0; int valid = 0;
                            for (char c : r) {
                                int b = base_to_2bit(c);
                                if (b < 0) { valid = 0; km = 0; continue; }
                                km = ((km << 2) | static_cast<uint64_t>(b)) & k_mask;
                                if (++valid >= k) {
                                    uint64_t ckm = canonical_kmer(km, k);
                                    uint64_t h1 = splitmix64(ckm) & bloom_mask;
                                    uint64_t h2 = splitmix64(ckm ^ 0x517cc1b727220a95ULL) & bloom_mask;
                                    buckets[h1 >> bloom_shift].push_back(h1);
                                    buckets[h2 >> bloom_shift].push_back(h2);
                                }
                            }
                        }
                    }
#pragma omp parallel for schedule(dynamic, 1)
                    for (int s = 0; s < 64; ++s) {
                        for (int t = 0; t < nt_dn; ++t) {
                            for (uint64_t h : tl_h[t][s]) {
                                size_t byte_i = h >> 2;
                                int shift = static_cast<int>((h & 3) * 2);
                                uint8_t cur = (bloom[byte_i] >> shift) & 3;
                                if (cur < 3) bloom[byte_i] = static_cast<uint8_t>((bloom[byte_i] & ~(3 << shift)) | ((cur + 1) << shift));
                            }
                        }
                    }
                }
            };
            process_vec(c1);
            process_vec(c2);
        });
        if (rc1 != 0) { stats.status = rc1; return stats; }
    }
    log_stage("Pass 1 Bloom filter", use_bloom ? (1ULL << (bloom_bits - 22)) : 0);

    auto bloom_solid = [&](uint64_t km) -> bool {
        if (!use_bloom) return true;
        uint64_t ckm = canonical_kmer(km, k);
        uint64_t h1 = splitmix64(ckm) & bloom_mask;
        uint64_t h2 = splitmix64(ckm ^ 0x517cc1b727220a95ULL) & bloom_mask;
        uint8_t c1v = (bloom[h1 >> 2] >> ((h1 & 3) * 2)) & 3;
        uint8_t c2v = (bloom[h2 >> 2] >> ((h2 & 3) * 2)) & 3;
        return (c1v >= 2 && c2v >= 2);
    };

    // Pass 2: 64-Shard Lock-Free OpenMP Parallel Solid k-mer & Transition Counter
    // (1 hash lookup per solid k-mer instead of 2; addition is commutative -> 100% deterministic!)
    size_t init_cap = use_bloom ? std::max<size_t>(1ULL << 18, static_cast<size_t>(g_solid * 2.5)) : (1ULL << 16);
    ShardedKmerTable table(init_cap);
    uint64_t n_kmer_total_obs = 0, n_kmer_solid_obs = 0;
    struct KmerObs { uint64_t km; uint8_t out_b; };  // out_b in 0..3 if next k-mer is solid, else 4
    std::vector<std::array<std::vector<KmerObs>, ShardedKmerTable::N_SHARDS>> tl_obs(nt_dn);
    int rc2 = stream_all_chunks([&](const std::vector<std::string>& c1, const std::vector<std::string>& c2) {
        auto count_vec = [&](const std::vector<std::string>& vec) {
            for (size_t b0 = 0; b0 < vec.size(); b0 += 8192) {
                size_t b1 = std::min(vec.size(), b0 + 8192);
                uint64_t chunk_tot = 0, chunk_sol = 0;
                for (auto& tb : tl_obs) for (auto& bv : tb) bv.clear();
#pragma omp parallel reduction(+:chunk_tot, chunk_sol)
                {
                    int tid = 0;
#ifdef _OPENMP
                    tid = omp_get_thread_num();
#endif
                    auto& buckets = tl_obs[tid];
                    auto scan_one = [&](const std::string& r) {
                        uint64_t km = 0, prev_km = 0;
                        int valid = 0;
                        bool has_prev = false;
                        for (size_t i = 0; i < r.size(); ++i) {
                            int b = base_to_2bit(r[i]);
                            if (b < 0) {
                                if (has_prev) { buckets[ShardedKmerTable::shard_of(prev_km)].push_back({prev_km, 5u}); has_prev = false; }
                                valid = 0; km = 0; continue;
                            }
                            km = ((km << 2) | static_cast<uint64_t>(b)) & k_mask;
                            if (++valid >= k) {
                                bool solid_cur = bloom_solid(km);
                                ++chunk_tot;
                                if (solid_cur) ++chunk_sol;
                                if (has_prev) {
                                    buckets[ShardedKmerTable::shard_of(prev_km)].push_back({prev_km, solid_cur ? static_cast<uint8_t>(b) : uint8_t(4)});
                                }
                                prev_km = km;
                                has_prev = solid_cur;
                            }
                        }
                        if (has_prev) buckets[ShardedKmerTable::shard_of(prev_km)].push_back({prev_km, 5u});
                    };
#pragma omp for schedule(static)
                    for (size_t i = b0; i < b1; ++i) {
                        scan_one(vec[i]);
                        if (add_rc) scan_one(revcomp_str(vec[i]));
                    }
                }
                n_kmer_total_obs += chunk_tot;
                n_kmer_solid_obs += chunk_sol;
#pragma omp parallel for schedule(dynamic, 1)
                for (size_t s = 0; s < ShardedKmerTable::N_SHARDS; ++s) {
                    for (int t = 0; t < nt_dn; ++t) {
                        for (const auto& ob : tl_obs[t][s]) {
                            auto& e = table.get_or_insert_in(s, ob.km);
                            if (e.total < UINT32_MAX) ++e.total;
                            if (ob.out_b < 4 && e.out_cnt[ob.out_b] < UINT32_MAX) ++e.out_cnt[ob.out_b];
                            if (ob.out_b == 4 && e.ext_fail < UINT32_MAX) ++e.ext_fail;
                        }
                    }
                }
            }
        };
        count_vec(c1);
        count_vec(c2);
    });
    tl_obs.clear();
    tl_obs.shrink_to_fit();
    if (rc2 != 0) { stats.status = rc2; return stats; }
    bloom.clear();
    bloom.shrink_to_fit();

    uint64_t total_kmer_entries = 0;
    for (size_t s = 0; s < ShardedKmerTable::N_SHARDS; ++s) total_kmer_entries += table.shards[s].count;
    log_stage("Pass 2 k-mer table", total_kmer_entries);

    // Pass 2b: OpenMP-parallel error calibration & branch/tip pruning across all 64 shards
    uint64_t err_num = 0, err_den = 0, n_solid_dist = 0;
    int n_branch_tests_raw = 0;
#pragma omp parallel for reduction(+:err_num, err_den, n_solid_dist, n_branch_tests_raw) schedule(dynamic, 1)
    for (size_t s = 0; s < ShardedKmerTable::N_SHARDS; ++s) {
        for (const auto& e : table.shards[s].slots) {
            if (e.key == UINT64_MAX) continue;
            if (e.total >= 2) ++n_solid_dist;
            int nb_s = 0;
            uint32_t mx = 0, sm = 0;
            for (int b = 0; b < 4; ++b) {
                if (e.out_cnt[b] >= 2) ++nb_s;
                mx = std::max(mx, e.out_cnt[b]);
                sm += e.out_cnt[b];
            }
            if (nb_s >= 2) ++n_branch_tests_raw;
            if (e.total >= 10 && sm + e.ext_fail >= 10) {
                err_den += sm + e.ext_fail;
                err_num += e.ext_fail;
                for (int b = 0; b < 4; ++b) if (e.out_cnt[b] < mx && e.out_cnt[b] * 10 < sm) err_num += e.out_cnt[b];
            }
        }
    }
    // Continuous 1-pseudo-error conjugate Beta posterior (replaces hard err_den<500 / 10,000 switches):
    // Prior center eps_prior comes from Poisson solid-fraction estimate when Bloom is active (else 0.005);
    // Beta(1, 1/eps_prior - 1) has exact 1 pseudo-error weight, smoothly yielding eps_prior at err_den=0 and
    // converging continuously to exact local ext_fail + minor-branch MLE err_num/err_den with zero jump.
    double eps_prior = 0.005;
    if (use_bloom && n_kmer_total_obs > 0 && n_kmer_solid_obs < n_kmer_total_obs && n_solid_dist > 0) {
        double r_mean = static_cast<double>(n_kmer_solid_obs) / static_cast<double>(n_solid_dist);
        if (r_mean >= 3.0) {
            double mu = std::max(0.5, r_mean);
            for (int it = 0; it < 10; ++it) {
                double em = std::exp(-mu);
                double denom = std::max(1e-9, 1.0 - em);
                mu = std::max(0.1, r_mean * (1.0 - (1.0 + mu) * em) / denom);
            }
            double p_true_solid = std::max(0.1, 1.0 - std::exp(-mu));
            double p_solid = static_cast<double>(n_kmer_solid_obs) / static_cast<double>(n_kmer_total_obs);
            double p_errfree_k = std::max(1e-6, std::min(1.0, p_solid / p_true_solid));
            double eps_s = 1.0 - std::pow(p_errfree_k, 1.0 / static_cast<double>(k));
            eps_prior = std::max(eps_prior, std::min(0.10, eps_s));
        }
    }
    double eps_post = (static_cast<double>(err_num) + 1.0) / (static_cast<double>(err_den) + (1.0 / eps_prior));
    double eps_hat = std::max(0.002, std::min(0.10, eps_post));
    stats.eps_hat = eps_hat;
    int n_branch_tests = std::max(1, n_branch_tests_raw);

    // Parallel out_mask computation
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < ShardedKmerTable::N_SHARDS; ++s) {
        for (auto& e : table.shards[s].slots) {
            if (e.key == UINT64_MAX || e.total < 2) continue;
            uint32_t top_c = 0; int top_b = -1;
            for (int b = 0; b < 4; ++b) if (e.out_cnt[b] > top_c) { top_c = e.out_cnt[b]; top_b = b; }
            if (top_b < 0 || top_c < 2) continue;
            uint8_t om = 0;
            for (int b = 0; b < 4; ++b) {
                if (e.out_cnt[b] < 2) continue;
                uint64_t nxt = ((e.key << 2) | static_cast<uint64_t>(b)) & k_mask;
                const auto* en = table.find(nxt);
                if (!en || en->total < 2) continue;
                if (b == top_b || local_channel_mdl_branch_test(
                        static_cast<double>(e.out_cnt[b]), static_cast<double>(e.out_cnt[top_b] + e.out_cnt[b]),
                        eps_hat, 0.05, 4, n_branch_tests)) {
                    om |= static_cast<uint8_t>(1 << b);
                }
            }
            e.out_mask = om;
        }
    }

    // Low-RAM parallel in_mask & incoming branch pruning (direct 4-predecessor lookup -> zero O(E) intermediate buffers!):
    {
        struct KillEdge { uint64_t prev_km; uint8_t b; };
        std::vector<std::array<std::vector<KillEdge>, ShardedKmerTable::N_SHARDS>> kill_bkt(ShardedKmerTable::N_SHARDS);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t s = 0; s < ShardedKmerTable::N_SHARDS; ++s) {
            for (auto& e : table.shards[s].slots) {
                if (e.key == UINT64_MAX || e.total < 2) continue;
                uint8_t last_b = static_cast<uint8_t>(e.key & 3ULL);
                uint8_t im = 0;
                uint32_t ic[4] = {0, 0, 0, 0};
                for (int fb = 0; fb < 4; ++fb) {
                    uint64_t prev_km = (static_cast<uint64_t>(fb) << (2 * (k - 1))) | (e.key >> 2);
                    const auto* ep = table.find(prev_km);
                    if (ep && (ep->out_mask & (1 << last_b))) {
                        im |= static_cast<uint8_t>(1 << fb);
                        ic[fb] = ep->out_cnt[last_b];
                    }
                }
                if (im & (im - 1)) {
                    uint32_t top_in = std::max(std::max(ic[0], ic[1]), std::max(ic[2], ic[3]));
                    for (int fb = 0; fb < 4; ++fb) {
                        if (!(im & (1 << fb))) continue;
                        if (ic[fb] < top_in && !local_channel_mdl_branch_test(
                                static_cast<double>(ic[fb]), static_cast<double>(top_in + ic[fb]),
                                eps_hat, 0.05, 4, n_branch_tests)) {
                            im &= static_cast<uint8_t>(~(1 << fb));
                            uint64_t prev_km = (static_cast<uint64_t>(fb) << (2 * (k - 1))) | (e.key >> 2);
                            kill_bkt[s][ShardedKmerTable::shard_of(prev_km)].push_back({prev_km, last_b});
                        }
                    }
                }
                e.in_mask = im;
            }
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t s = 0; s < ShardedKmerTable::N_SHARDS; ++s) {
            for (size_t src = 0; src < ShardedKmerTable::N_SHARDS; ++src) {
                for (const auto& ke : kill_bkt[src][s]) {
                    auto* ep = table.shards[s].find_mut(ke.prev_km);
                    if (ep) ep->out_mask &= static_cast<uint8_t>(~(1 << ke.b));
                }
            }
        }
    }
    // Union handoff: out_cnt[4] is never read after Pass 2b -> initialize trans_uid[4] = -1 for Pass 3!
    // Likewise ext_fail -> u_pos, the k-mer's offset in its outgoing unitig (0 for every unitig it starts).
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < ShardedKmerTable::N_SHARDS; ++s) {
        for (auto& e : table.shards[s].slots) {
            if (e.key == UINT64_MAX) continue;
            e.trans_uid[0] = e.trans_uid[1] = e.trans_uid[2] = e.trans_uid[3] = -1;
        }
    }
    log_stage("Pass 2b branch pruning");

    auto popcnt4 = [](uint8_t m) -> int {
        static const int lut[16] = {0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4};
        return lut[m & 15];
    };
    auto kmer_to_str = [&](uint64_t km) -> std::string {
        std::string s(k, 'A');
        static const char dec[4] = {'A', 'C', 'G', 'T'};
        for (int i = k - 1; i >= 0; --i) { s[i] = dec[km & 3ULL]; km >>= 2; }
        return s;
    };

    std::vector<std::string> unitig_seqs;
    std::vector<uint64_t> unitig_start_km, unitig_end_km;

    auto trace_unitig = [&](uint64_t start_km, int b_first) {
        auto* es = table.find_mut(start_km);
        if (!es || (es->vis_mask & (1 << b_first))) return;
        int uid = static_cast<int>(unitig_seqs.size());
        std::string seq = kmer_to_str(start_km);
        static const char dec[4] = {'A', 'C', 'G', 'T'};
        uint64_t cur = start_km;
        int b = b_first;
        while (true) {
            auto* ec = table.find_mut(cur);
            if (!ec || (ec->vis_mask & (1 << b))) break;
            ec->vis_mask |= static_cast<uint8_t>(1 << b);
            ec->trans_uid[b] = uid;
            ec->u_pos = static_cast<int32_t>(seq.size()) - k;
            seq.push_back(dec[b]);
            uint64_t nxt = ((cur << 2) | static_cast<uint64_t>(b)) & k_mask;
            const auto* en = table.find(nxt);
            if (!en) { cur = nxt; break; }
            if (popcnt4(en->in_mask) == 1 && popcnt4(en->out_mask) == 1) {
                int nb = 0;
                while (nb < 4 && !(en->out_mask & (1 << nb))) ++nb;
                cur = nxt; b = nb;
                if (cur == start_km && b == b_first) break;
            } else { cur = nxt; break; }
        }
        unitig_seqs.push_back(std::move(seq));
        unitig_start_km.push_back(start_km);
        unitig_end_km.push_back(cur);
    };

    for (size_t s = 0; s < ShardedKmerTable::N_SHARDS; ++s) {
        for (size_t i = 0; i < table.shards[s].slots.size(); ++i) {
            const auto& e = table.shards[s].slots[i];
            if (e.key == UINT64_MAX || e.out_mask == 0) continue;
            if (!(popcnt4(e.in_mask) == 1 && popcnt4(e.out_mask) == 1)) {
                for (int b = 0; b < 4; ++b)
                    if ((e.out_mask & (1 << b)) && !(e.vis_mask & (1 << b))) trace_unitig(e.key, b);
            }
        }
    }
    for (size_t s = 0; s < ShardedKmerTable::N_SHARDS; ++s) {
        for (size_t i = 0; i < table.shards[s].slots.size(); ++i) {
            const auto& e = table.shards[s].slots[i];
            if (e.key == UINT64_MAX || e.out_mask == 0) continue;
            for (int b = 0; b < 4; ++b) {
                if (!(e.out_mask & (1 << b)) || (e.vis_mask & (1 << b))) continue;
                // Only pure cycles (every k-mer 1-in/1-out) remain: start at the minimum k-mer, not the first hash slot.
                uint64_t start_km = e.key, cur = e.key;
                int b_start = b, cb = b;
                while (true) {
                    cur = ((cur << 2) | static_cast<uint64_t>(cb)) & k_mask;
                    const auto* en = table.find(cur);
                    if (cur == e.key || !en || popcnt4(en->in_mask) != 1 || popcnt4(en->out_mask) != 1) break;
                    cb = 0;
                    while (!(en->out_mask & (1 << cb))) ++cb;
                    if (cur < start_km) { start_km = cur; b_start = cb; }
                }
                trace_unitig(start_km, b_start);
            }
        }
    }

    int n_u = static_cast<int>(unitig_seqs.size());
    stats.n_unitigs = n_u;
    log_stage("Pass 3 unitig compact", static_cast<uint64_t>(n_u));
    if (n_u == 0) {
        GzTextWriter ofs;
        if (!ofs.open(out_fasta_path) || !ofs.close()) { stats.status = -6; return stats; }
        return stats;
    }
    // Canonicalize unitig IDs by (start_km, end_km, seq) so DAG topology, cycle-breaking, and output FASTA are
    // 100% invariant to hash-table capacity, shard partitioning, thread count, and input FASTQ read order!
    {
        std::vector<int> u_perm(n_u);
        std::iota(u_perm.begin(), u_perm.end(), 0);
        std::sort(u_perm.begin(), u_perm.end(), [&](int a, int b) {
            if (unitig_start_km[a] != unitig_start_km[b]) return unitig_start_km[a] < unitig_start_km[b];
            if (unitig_end_km[a] != unitig_end_km[b]) return unitig_end_km[a] < unitig_end_km[b];
            return unitig_seqs[a] < unitig_seqs[b];
        });
        std::vector<int> old_to_new(n_u);
        std::vector<std::string> n_seqs(n_u);
        std::vector<uint64_t> n_sk(n_u), n_ek(n_u);
        for (int ni = 0; ni < n_u; ++ni) {
            int oi = u_perm[ni];
            old_to_new[oi] = ni;
            n_seqs[ni] = std::move(unitig_seqs[oi]);
            n_sk[ni] = unitig_start_km[oi];
            n_ek[ni] = unitig_end_km[oi];
        }
        unitig_seqs = std::move(n_seqs);
        unitig_start_km = std::move(n_sk);
        unitig_end_km = std::move(n_ek);
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t s = 0; s < ShardedKmerTable::N_SHARDS; ++s) {
            for (auto& e : table.shards[s].slots) {
                if (e.key == UINT64_MAX) continue;
                for (int b = 0; b < 4; ++b) if (e.trans_uid[b] >= 0) e.trans_uid[b] = old_to_new[e.trans_uid[b]];
            }
        }
    }

    std::unordered_map<uint64_t, std::vector<int>> starts_at;
    starts_at.reserve(static_cast<size_t>(n_u) * 2);
    for (int u = 0; u < n_u; ++u) starts_at[unitig_start_km[u]].push_back(u);

    std::vector<std::vector<int>> u_adj(n_u);
    std::vector<int> uf(n_u);
    std::iota(uf.begin(), uf.end(), 0);
    auto uf_find = [&](int x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
    auto uf_union = [&](int a, int b) { a = uf_find(a); b = uf_find(b); if (a != b) uf[a] = b; };
    for (int u = 0; u < n_u; ++u) {
        auto it = starts_at.find(unitig_end_km[u]);
        if (it != starts_at.end()) {
            for (int v : it->second) if (v != u) { u_adj[u].push_back(v); uf_union(u, v); }
        }
    }

    // Pass 4: OpenMP-Parallel Streamed Read-Anchored Gap Bridge & PE-Link Contraction (>= 2 independent reads)
    {
        int n_u0 = n_u;
        std::vector<int> u_in_deg(n_u0, 0), u_out_deg(n_u0, 0);
        for (int u = 0; u < n_u0; ++u) {
            u_out_deg[u] = static_cast<int>(u_adj[u].size());
            for (int v : u_adj[u]) if (v < n_u0) ++u_in_deg[v];
        }
        struct BridgeRec { int cnt = 0; std::string seq; };
        std::map<std::pair<int, int>, BridgeRec> gap_bridges;
        // Mates link inward (FR) or outward (RF). Non-overlapping same-unitig pairs vote library-wide.
        std::map<std::pair<int, int>, int> pe_links, pe_links_rf;
        int64_t n_fr = 0, n_rf = 0;

        int rc_g = stream_all_chunks([&](const std::vector<std::string>& c1, const std::vector<std::string>& c2) {
            std::vector<std::map<std::pair<int, int>, BridgeRec>> tl_gaps(nt_dn);
            std::vector<std::map<std::pair<int, int>, int>> tl_pe(nt_dn), tl_pe_rf(nt_dn);
            std::vector<int64_t> tl_fr(nt_dn, 0), tl_rf(nt_dn, 0);
#pragma omp parallel
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                auto& lg = tl_gaps[tid];
                auto& lp = tl_pe[tid];
                auto& lp_rf = tl_pe_rf[tid];
                int64_t l_fr = 0, l_rf = 0;
                std::string ra, rb;
                struct ReadEnds { int first = -1, last = -1, first_pos = -1, last_pos = -1; };
                // Records read-anchored gap bridges and returns the read's first/last unitig IDs (-1 if none) and offsets therein.
                auto scan_gap = [&](const std::string& r) -> ReadEnds {
                    ReadEnds ends;
                    uint64_t km = 0; int valid = 0, last_u = -1, last_pos = -1;
                    for (size_t i = 0; i < r.size(); ++i) {
                        int b = base_to_2bit(r[i]);
                        if (b < 0) { valid = 0; km = 0; last_u = -1; continue; }
                        if (valid >= k) {
                            const auto* e = table.find(km);
                            if (e && e->trans_uid[b] >= 0) {
                                int uid = e->trans_uid[b], cur_pos = static_cast<int>(i);
                                if (ends.first < 0) { ends.first = uid; ends.first_pos = e->u_pos; }
                                ends.last = uid; ends.last_pos = e->u_pos;
                                if (last_u >= 0 && uid != last_u && u_out_deg[last_u] == 0 && u_in_deg[uid] == 0) {
                                    int gap = cur_pos - last_pos;
                                    if (gap >= 2 && gap <= k + 45) {
                                        int s_pos = last_pos - k;
                                        if (s_pos >= 0 && cur_pos <= static_cast<int>(r.size())) {
                                            auto& br = lg[{last_u, uid}];
                                            br.cnt += 1;
                                            std::string cand_s = r.substr(s_pos, cur_pos - s_pos); if (br.seq.empty() || cand_s < br.seq) br.seq = std::move(cand_s);
                                        }
                                    }
                                }
                                last_u = uid; last_pos = cur_pos;
                            }
                        }
                        km = ((km << 2) | static_cast<uint64_t>(b)) & k_mask;
                        ++valid;
                    }
                    return ends;
                };
                auto add_link = [&](std::map<std::pair<int, int>, int>& links, int u, int v) {
                    if (u < 0 || v < 0 || u == v || u_out_deg[u] != 0 || u_in_deg[v] != 0) return false;
                    links[{u, v}] += 1;
                    return true;
                };
                // Non-overlapping same-unitig pairs unambiguously separate inward (FR) from outward (RF).
                auto vote = [&](const ReadEnds& a, const ReadEnds& b) {
                    if (a.first < 0 || a.last != a.first || b.first != a.first || b.last != a.first) return;
                    if (a.first_pos > a.last_pos || b.first_pos > b.last_pos) return;
                    if (a.last_pos + k < b.first_pos) ++l_fr;
                    else if (b.last_pos + k < a.first_pos) ++l_rf;
                };
#pragma omp for schedule(static)
                for (size_t i = 0; i < c1.size(); ++i) {
                    if (!is_paired) {
                        scan_gap(c1[i]);
                        if (add_rc) { revcomp_into(c1[i], ra); scan_gap(ra); }
                    } else {
                        const std::string& a = (stranded_mode == 2) ? c2[i] : c1[i];
                        const std::string& b = (stranded_mode == 2) ? c1[i] : c2[i];
                        const ReadEnds ea = scan_gap(a), eb = scan_gap(b);
                        vote(ea, eb);
                        bool fr = add_link(lp, ea.last, eb.first), rf = add_link(lp_rf, eb.last, ea.first);
                        if (add_rc) {
                            revcomp_into(a, ra);
                            revcomp_into(b, rb);
                            const ReadEnds ca = scan_gap(ra), cb = scan_gap(rb);
                            vote(cb, ca);
                            // A self-complementary link is the same evidence on both strands: count the pair once.
                            if (!fr || cb.last != ea.last || ca.first != eb.first) add_link(lp, cb.last, ca.first);
                            if (!rf || ca.last != eb.last || cb.first != ea.first) add_link(lp_rf, ca.last, cb.first);
                        }
                    }
                }
                tl_fr[tid] = l_fr;
                tl_rf[tid] = l_rf;
            }
            for (int t = 0; t < nt_dn; ++t) {
                for (auto& kv : tl_gaps[t]) {
                    auto& dst = gap_bridges[kv.first];
                    dst.cnt += kv.second.cnt;
                    if (!kv.second.seq.empty() && (dst.seq.empty() || kv.second.seq < dst.seq)) dst.seq = std::move(kv.second.seq);
                }
                for (const auto& kv : tl_pe[t]) pe_links[kv.first] += kv.second;
                for (const auto& kv : tl_pe_rf[t]) pe_links_rf[kv.first] += kv.second;
                n_fr += tl_fr[t];
                n_rf += tl_rf[t];
            }
        });
        if (rc_g != 0) { stats.status = rc_g; return stats; }
        for (const auto& kv : (n_rf > n_fr ? pe_links_rf : pe_links)) {
            int u1 = kv.first.first, u2 = kv.first.second;
            if (kv.second >= 2 && !gap_bridges.count({u1, u2})) {
                const std::string& s1 = unitig_seqs[u1];
                const std::string& s2 = unitig_seqs[u2];
                int max_ov = std::min<int>(k - 1, static_cast<int>(std::min(s1.size(), s2.size())) - 1);
                for (int ov = max_ov; ov >= 13; --ov) {
                    if (s1.compare(s1.size() - ov, ov, s2, 0, ov) == 0 &&
                        static_cast<int>(s1.size()) >= k && static_cast<int>(s2.size()) >= k) {
                        gap_bridges[{u1, u2}] = {kv.second, s1.substr(s1.size() - k) + s2.substr(ov, k - ov)};
                        break;
                    }
                }
            }
        }
        std::unordered_map<int, int> out_hits, in_hits;
        for (const auto& kv : gap_bridges)
            if (kv.second.cnt >= 2 && !kv.second.seq.empty()) { out_hits[kv.first.first]++; in_hits[kv.first.second]++; }
        std::vector<int> merged_into(n_u0, -1);
        auto resolve_u = [&](int u) -> int { while (merged_into[u] >= 0) u = merged_into[u]; return u; };
        bool any_merged = false;
        for (const auto& kv : gap_bridges) {
            int raw_u1 = kv.first.first, raw_u2 = kv.first.second;
            if (kv.second.cnt < 2 || out_hits[raw_u1] != 1 || in_hits[raw_u2] != 1) continue;
            int u1 = resolve_u(raw_u1), u2 = resolve_u(raw_u2);
            if (u1 == u2) continue;
            const std::string& s1 = unitig_seqs[u1];
            const std::string& s2 = unitig_seqs[u2];
            const std::string& br = kv.second.seq;
            if (static_cast<int>(s1.size()) >= k && static_cast<int>(s2.size()) >= k &&
                static_cast<int>(br.size()) >= k &&
                s1.compare(s1.size() - k, k, br, 0, k) == 0 &&
                br.compare(br.size() - k, k, s2, 0, k) == 0) {
                unitig_seqs[u1] = s1 + br.substr(k) + s2.substr(k);
                u_adj[u1] = u_adj[u2];
                u_adj[u2].clear();
                unitig_seqs[u2].clear();
                merged_into[u2] = u1;
                uf_union(u1, u2);
                any_merged = true;
            }
        }
        if (any_merged) {
#pragma omp parallel for schedule(dynamic, 1)
            for (size_t s = 0; s < ShardedKmerTable::N_SHARDS; ++s) {
                for (auto& e : table.shards[s].slots) {
                    if (e.key == UINT64_MAX) continue;
                    for (int b = 0; b < 4; ++b) if (e.trans_uid[b] >= 0) e.trans_uid[b] = resolve_u(e.trans_uid[b]);
                }
            }
            for (int u = 0; u < n_u0; ++u) for (int& v : u_adj[u]) v = resolve_u(v);
        }
    }
    log_stage("Pass 4 gap-bridge scan");

    std::unordered_map<int, int> root_to_loc;
    std::vector<std::vector<int>> loc_unitigs;
    std::vector<int> u_to_loc(n_u, -1);
    for (int u = 0; u < n_u; ++u) {
        if (unitig_seqs[u].empty()) continue;
        int r = uf_find(u);
        auto it = root_to_loc.find(r);
        int lid = (it == root_to_loc.end()) ? static_cast<int>(loc_unitigs.size()) : it->second;
        if (it == root_to_loc.end()) { root_to_loc[r] = lid; loc_unitigs.push_back({}); }
        u_to_loc[u] = lid;
        loc_unitigs[lid].push_back(u);
    }

    // Work-bounded repeat-hub decomposition for intractable hairballs (> 4,096 unitigs, e.g. shared adapters/TSO/telomeres):
    // Solves single- and multi-member gene-family loci up to 4,096 unitigs intact; only decomposes gigantic repeat hairballs
    // where exact full-space EM would stall, preserving long hub unitigs (>= 150 bp) as candidate loci rather than dropping them.
    constexpr size_t kMaxExactLocusUnitigs = 4096;
    {
        std::vector<std::vector<int>> split_loci;
        split_loci.reserve(loc_unitigs.size());
        for (auto& us : loc_unitigs) {
            if (us.size() <= kMaxExactLocusUnitigs) {
                split_loci.push_back(std::move(us));
                continue;
            }
            std::unordered_map<int, int> loc_idx;
            loc_idx.reserve(us.size() * 2);
            for (size_t i = 0; i < us.size(); ++i) loc_idx[us[i]] = static_cast<int>(i);
            const int m = static_cast<int>(us.size());
            std::vector<int> ind(m, 0), outd(m, 0);
            for (int i = 0; i < m; ++i)
                for (int v : u_adj[us[i]]) { auto it = loc_idx.find(v); if (it != loc_idx.end()) { ++outd[i]; ++ind[it->second]; } }
            std::vector<uint8_t> is_hub(m, 0);
            for (int i = 0; i < m; ++i)
                if ((ind[i] >= 2 && outd[i] >= 2) || ind[i] >= 3 || outd[i] >= 3) is_hub[i] = 1;
            std::vector<int> luf(m);
            std::iota(luf.begin(), luf.end(), 0);
            auto lfind = [&](int x) { while (luf[x] != x) { luf[x] = luf[luf[x]]; x = luf[x]; } return x; };
            for (int i = 0; i < m; ++i) {
                if (is_hub[i]) { u_adj[us[i]].clear(); continue; }
                std::vector<int> kept_e;
                for (int v : u_adj[us[i]]) {
                    auto it = loc_idx.find(v);
                    if (it != loc_idx.end() && !is_hub[it->second]) {
                        kept_e.push_back(v);
                        int a = lfind(i), b = lfind(it->second);
                        if (a != b) luf[a] = b;
                    }
                }
                u_adj[us[i]] = std::move(kept_e);
            }
            std::map<int, std::vector<int>> sub_c;
            for (int i = 0; i < m; ++i) {
                if (!is_hub[i]) sub_c[lfind(i)].push_back(us[i]);
                else if (unitig_seqs[us[i]].size() >= 150) split_loci.push_back({us[i]});
            }
            for (auto& kv : sub_c) {
                if (kv.second.size() <= kMaxExactLocusUnitigs) {
                    split_loci.push_back(std::move(kv.second));
                } else {
                    const auto& su = kv.second;
                    std::unordered_map<int, int> si;
                    for (size_t i = 0; i < su.size(); ++i) si[su[i]] = static_cast<int>(i);
                    const int sm = static_cast<int>(su.size());
                    std::vector<int> sind(sm, 0), soutd(sm, 0);
                    for (int i = 0; i < sm; ++i)
                        for (int v : u_adj[su[i]]) { auto it = si.find(v); if (it != si.end()) { ++soutd[i]; ++sind[it->second]; } }
                    std::vector<int> suf(sm); std::iota(suf.begin(), suf.end(), 0);
                    auto sfind = [&](int x) { while (suf[x] != x) { suf[x] = suf[suf[x]]; x = suf[x]; } return x; };
                    for (int i = 0; i < sm; ++i) {
                        if (sind[i] + soutd[i] >= 3) { u_adj[su[i]].clear(); continue; }
                        std::vector<int> ke;
                        for (int v : u_adj[su[i]]) {
                            auto it = si.find(v);
                            if (it != si.end() && sind[it->second] + soutd[it->second] < 3) {
                                ke.push_back(v);
                                int a = sfind(i), b = sfind(it->second);
                                if (a != b) suf[a] = b;
                            }
                        }
                        u_adj[su[i]] = std::move(ke);
                    }
                    std::map<int, std::vector<int>> sub2;
                    for (int i = 0; i < sm; ++i) sub2[sfind(i)].push_back(su[i]);
                    for (auto& kv2 : sub2) split_loci.push_back(std::move(kv2.second));
                }
            }
        }
        loc_unitigs = std::move(split_loci);
        std::fill(u_to_loc.begin(), u_to_loc.end(), -1);
        for (size_t lid = 0; lid < loc_unitigs.size(); ++lid)
            for (int u : loc_unitigs[lid]) u_to_loc[u] = static_cast<int>(lid);
    }

    int n_loci = static_cast<int>(loc_unitigs.size());
    stats.n_loci = n_loci;

    std::vector<SegmentDAG> loc_dags(n_loci);
    std::vector<int> u_to_local(n_u, -1);
    for (int lid = 0; lid < n_loci; ++lid) {
        const auto& us = loc_unitigs[lid];
        int m = static_cast<int>(us.size());
        std::unordered_map<int, int> indeg;
        indeg.reserve(static_cast<size_t>(m) * 2);
        for (int u : us) indeg[u] = 0;
        for (int u : us) for (int v : u_adj[u]) if (indeg.count(v)) ++indeg[v];
        using HeapItem = std::pair<int, int>;
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
        for (int u : us) pq.push({indeg[u], u});
        std::vector<int> order;
        order.reserve(m);
        std::unordered_set<int> placed;
        placed.reserve(static_cast<size_t>(m) * 2);
        while (static_cast<int>(order.size()) < m && !pq.empty()) {
            auto [d, u] = pq.top(); pq.pop();
            (void)d;
            if (placed.count(u)) continue;
            placed.insert(u);
            order.push_back(u);
            for (int v : u_adj[u]) {
                if (indeg.count(v) && !placed.count(v)) {
                    --indeg[v];
                    pq.push({indeg[v], v});
                }
            }
        }
        for (int u : us) if (!placed.count(u)) order.push_back(u);
        for (int idx = 0; idx < m; ++idx) u_to_local[order[idx]] = idx;
        SegmentDAG& dag = loc_dags[lid];
        dag.n_nodes = m;
        dag.k_overlap = k;
        dag.lengths.resize(m);
        dag.node_seqs.resize(m);
        dag.edges.assign(m, {});
        dag.in_edges.assign(m, {});
        dag.is_start.assign(m, 0);
        dag.is_end.assign(m, 0);
        dag.eps_hat = eps_hat;
        dag.phi_disp = 0.05;
        dag.alpha_fwer = 0.01;
        dag.med_read_len_bp = static_cast<double>(med_len);
        double loc_bp = 0.0;
        for (int idx = 0; idx < m; ++idx) {
            dag.node_seqs[idx] = unitig_seqs[order[idx]];
            double el = std::max(1.0, static_cast<double>(dag.node_seqs[idx].size()) - static_cast<double>(k));
            dag.lengths[idx] = el;
            loc_bp += el;
        }
        dag.locus_len_bp = std::max(100.0, loc_bp);
        for (int idx = 0; idx < m; ++idx) {
            int u = order[idx];
            for (int v : u_adj[u]) {
                int vl = u_to_local[v];
                if (vl > idx && u_to_loc[v] == lid) { dag.edges[idx].push_back(vl); dag.in_edges[vl].push_back(idx); }
            }
            std::sort(dag.edges[idx].begin(), dag.edges[idx].end());
            dag.edges[idx].erase(std::unique(dag.edges[idx].begin(), dag.edges[idx].end()), dag.edges[idx].end());
        }
        for (int idx = 0; idx < m; ++idx) {
            std::sort(dag.in_edges[idx].begin(), dag.in_edges[idx].end());
            dag.in_edges[idx].erase(std::unique(dag.in_edges[idx].begin(), dag.in_edges[idx].end()), dag.in_edges[idx].end());
            if (dag.in_edges[idx].empty()) dag.is_start[idx] = 1;
            if (dag.edges[idx].empty()) dag.is_end[idx] = 1;
        }
        {
            ChannelModel cm0;
            size_t k_off = static_cast<size_t>(std::max(0, k - 1));
            cm0.read_bp = static_cast<double>(med_len > k_off + 1 ? med_len - k_off : 1);
            if (len_hist_tot > 0) {
                auto lh_q = [&](double q) -> size_t {
                    uint64_t tgt = std::min<uint64_t>(len_hist_tot - 1, static_cast<uint64_t>(q * static_cast<double>(len_hist_tot)));
                    uint64_t acc = 0;
                    for (size_t li = 0; li < 8192; ++li) {
                        if (len_hist_fast[li] == 0) continue;
                        acc += len_hist_fast[li];
                        if (acc > tgt) return li;
                    }
                    for (const auto& kv : len_hist_tail) {
                        acc += kv.second;
                        if (acc > tgt) return kv.first;
                    }
                    return med_len;
                };
                constexpr int B = 16;
                std::map<size_t, double> mb;
                for (int b = 0; b < B; ++b) {
                    size_t rl = lh_q((b + 0.5) / static_cast<double>(B));
                    size_t eff_l = (rl > k_off + 1) ? (rl - k_off) : 1;
                    mb[eff_l] += 1.0 / B;
                }
                for (const auto& kv : mb) cm0.bins.push_back({static_cast<double>(kv.first), kv.second});
            }
            if (cm0.bins.empty()) cm0.bins.push_back({std::max(15.0, cm0.read_bp), 1.0});
            dag.ch_models.push_back(std::move(cm0));
        }
    }

    using MeuKey = std::tuple<std::vector<int>, std::vector<int>, uint8_t>;
    std::vector<std::map<MeuKey, std::pair<double, int64_t>>> loc_agg_meus(n_loci);
    auto thread_one = [&](const std::string& r, int& out_lid, std::vector<int>& out_path) {
        out_lid = -1;
        out_path.clear();
        if (static_cast<int>(r.size()) < k + 1) return;
        uint64_t km = 0; int valid = 0;
        for (size_t i = 0; i < r.size(); ++i) {
            int b = base_to_2bit(r[i]);
            if (b < 0) { valid = 0; km = 0; continue; }
            if (valid >= k) {
                const auto* e = table.find(km);
                if (e && e->trans_uid[b] >= 0) {
                    int uid = e->trans_uid[b];
                    int lid = u_to_loc[uid];
                    int loc_v = u_to_local[uid];
                    if (lid >= 0 && loc_v >= 0) {
                        if (out_lid < 0) out_lid = lid;
                        if (lid == out_lid) {
                            if (out_path.empty()) out_path.push_back(loc_v);
                            else if (loc_v != out_path.back()) {
                                const auto& adj = loc_dags[out_lid].edges[out_path.back()];
                                if (std::binary_search(adj.begin(), adj.end(), loc_v)) out_path.push_back(loc_v);
                            }
                        }
                    }
                }
            }
            km = ((km << 2) | static_cast<uint64_t>(b)) & k_mask;
            ++valid;
        }
    };

    int rc5 = stream_all_chunks([&](const std::vector<std::string>& c1, const std::vector<std::string>& c2) {
        size_t n_c = c1.size();
        struct TlMeu { int lid; MeuKey key; int8_t vote; };
        std::vector<std::vector<TlMeu>> tl_keys(nt_dn);
#pragma omp parallel
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto& lbuf = tl_keys[tid];
            std::vector<int> p1, p2;
            std::string rc_buf;
#pragma omp for schedule(static)
            for (size_t idx = 0; idx < n_c; ++idx) {
                if (is_paired) {
                    int n_ori = add_rc ? 2 : 1;
                    for (int ori = 0; ori < n_ori; ++ori) {
                        int lid1 = -1, lid2 = -1;
                        if (ori == 0) { thread_one(c1[idx], lid1, p1); thread_one(c2[idx], lid2, p2); }
                        else {
                            revcomp_into(c2[idx], rc_buf); thread_one(rc_buf, lid1, p1);
                            revcomp_into(c1[idx], rc_buf); thread_one(rc_buf, lid2, p2);
                        }
                        if (lid1 >= 0 && lid1 == lid2 && !p1.empty() && !p2.empty()) {
                            auto& first = (p1[0] <= p2[0]) ? p1 : p2;
                            auto& second = (p1[0] <= p2[0]) ? p2 : p1;
                            if (first.back() >= second.front()) {
                                int pos_join = find_node_idx(first, second.front());
                                if (pos_join >= 0) {
                                    bool compat = true;
                                    for (size_t k_i = 0; k_i + pos_join < first.size() && k_i < second.size(); ++k_i)
                                        if (first[pos_join + k_i] != second[k_i]) { compat = false; break; }
                                    if (compat) {
                                        std::vector<int> merged(first.begin(), first.begin() + pos_join);
                                        merged.insert(merged.end(), second.begin(), second.end());
                                        // A contained mate must not truncate the longer mate's path.
                                        if (merged.size() < first.size()) merged.insert(merged.end(), first.begin() + merged.size(), first.end());
                                        lbuf.push_back({lid1, {std::move(merged), {}, 1u}, 0});
                                    } else {
                                        lbuf.push_back({lid1, {first, {}, 0u}, 0});
                                        lbuf.push_back({lid1, {second, {}, 0u}, 0});
                                    }
                                } else lbuf.push_back({lid1, {first, second, 1u}, 0});
                            } else lbuf.push_back({lid1, {first, second, 1u}, 0});
                        } else {
                            if (lid1 >= 0 && !p1.empty()) lbuf.push_back({lid1, {p1, {}, 0u}, 0});
                            if (lid2 >= 0 && !p2.empty()) lbuf.push_back({lid2, {p2, {}, 0u}, 0});
                        }
                    }
                } else {
                    // Unstranded reads are evidence for both mirror loci, as in the paired branch above.
                    int n_ori = add_rc ? 2 : 1;
                    for (int ori = 0; ori < n_ori; ++ori) {
                        int lid = -1;
                        if (ori == 0) {
                            thread_one(c1[idx], lid, p1);
                        } else {
                            revcomp_into(c1[idx], rc_buf);
                            thread_one(rc_buf, lid, p1);
                        }
                        if (lid < 0 || p1.empty()) continue;
                        lbuf.push_back({lid, {p1, {}, 0u}, static_cast<int8_t>(add_rc ? (ori == 0 ? 1 : -1) : 0)});
                    }
                }
            }
        }
        for (auto& lbuf : tl_keys) {
            for (auto& e : lbuf) {
                auto& acc = loc_agg_meus[e.lid][e.key];
                acc.first += 1.0;
                acc.second += e.vote;
            }
        }
    });
    if (rc5 != 0) { stats.status = rc5; return stats; }
    log_stage("Pass 5 thread MEUs", static_cast<uint64_t>(n_loci));

    table.clear_all();

    std::vector<std::vector<MEU>> loc_meus(n_loci);
    const bool track_se_strand = (!is_paired && add_rc);
    std::vector<std::vector<std::pair<std::vector<int>, int64_t>>> loc_path_votes(track_se_strand ? n_loci : 0);
    int n_loci_surviving = 0;
    for (int lid = 0; lid < n_loci; ++lid) {
        double w_loc = 0.0;
        loc_meus[lid].reserve(loc_agg_meus[lid].size());
        if (track_se_strand) loc_path_votes[lid].reserve(loc_agg_meus[lid].size());
        for (auto& kv : loc_agg_meus[lid]) {
            w_loc += kv.second.first;
            if (track_se_strand && kv.second.second != 0)
                loc_path_votes[lid].push_back({std::get<0>(kv.first), kv.second.second});
            loc_meus[lid].push_back({std::get<0>(kv.first), std::get<1>(kv.first), kv.second.first, 0u, std::get<2>(kv.first)});
        }
        loc_agg_meus[lid].clear();
        if (w_loc >= 2.0) ++n_loci_surviving;
    }
    int fwer_loci = std::max(n_loci_surviving, 1);
    for (int lid = 0; lid < n_loci; ++lid) loc_dags[lid].n_loci_genome = fwer_loci;

    for (int lid = 0; lid < n_loci; ++lid) {
        auto& dag = loc_dags[lid];
        auto& meus = loc_meus[lid];
        int m = dag.n_nodes;
        if (m <= 2 || meus.empty()) continue;
        std::vector<double> nc(m, 0.0);
        for (const auto& meu : meus) {
            for (int v : meu.path) nc[v] += meu.weight;
            for (int v : meu.mate_path) nc[v] += meu.weight;
        }
        std::vector<int> kill(m, 0);
        for (int u = 0; u < m; ++u) {
            if (static_cast<int>(dag.node_seqs[u].size()) > 2 * k + 4) continue;
            if (dag.in_edges[u].empty() && dag.edges[u].size() == 1) {
                int v = dag.edges[u][0];
                if (dag.in_edges[v].size() >= 2) {
                    double sib_max = 0.0;
                    for (int s : dag.in_edges[v]) if (s != u) sib_max = std::max(sib_max, nc[s]);
                    if (sib_max > nc[u] && !local_channel_mdl_branch_test(nc[u], sib_max + nc[u], std::max(eps_hat, 0.01), 0.05, 4, m))
                        kill[u] = 1;
                }
            }
            if (dag.edges[u].empty() && dag.in_edges[u].size() == 1) {
                int v = dag.in_edges[u][0];
                if (dag.edges[v].size() >= 2) {
                    double sib_max = 0.0;
                    for (int s : dag.edges[v]) if (s != u) sib_max = std::max(sib_max, nc[s]);
                    if (sib_max > nc[u] && !local_channel_mdl_branch_test(nc[u], sib_max + nc[u], std::max(eps_hat, 0.01), 0.05, 4, m))
                        kill[u] = 1;
                }
            }
        }
        bool any_kill = false;
        for (int x : kill) if (x) any_kill = true;
        if (any_kill) {
            for (int u = 0; u < m; ++u) {
                if (kill[u]) { dag.is_start[u] = 0; dag.is_end[u] = 0; dag.edges[u].clear(); dag.in_edges[u].clear(); }
                else {
                    dag.edges[u].erase(std::remove_if(dag.edges[u].begin(), dag.edges[u].end(), [&](int v){ return kill[v]; }), dag.edges[u].end());
                    dag.in_edges[u].erase(std::remove_if(dag.in_edges[u].begin(), dag.in_edges[u].end(), [&](int v){ return kill[v]; }), dag.in_edges[u].end());
                }
            }
            meus.erase(std::remove_if(meus.begin(), meus.end(), [&](const MEU& x){
                for (int v : x.path) if (kill[v]) return true;
                for (int v : x.mate_path) if (kill[v]) return true;
                return false;
            }), meus.end());
        }
    }

    std::vector<LocusSolution> sols(n_loci);
#pragma omp parallel for schedule(dynamic, 4)
    for (int lid = 0; lid < n_loci; ++lid) {
        if (!loc_meus[lid].empty()) sols[lid] = solve_locus_internal(loc_dags[lid], loc_meus[lid]);
    }

    struct EmittedCand { int lid, tidx; std::string seq; double abund, dmdl; int n_unphased; double strand_vote; };
    std::vector<EmittedCand> cands;
    const size_t min_len = std::max<size_t>(100, static_cast<size_t>(2 * k));
    std::vector<double> path_votes;
    std::vector<size_t> matched;
    for (int lid = 0; lid < n_loci; ++lid) {
        const auto& s = sols[lid];
        const size_t n_sol = s.sequences.size();
        path_votes.clear();
        if (track_se_strand && n_sol > 0 && !loc_path_votes[lid].empty()) {
            const size_t n_paths = std::min(n_sol, std::min(s.paths.size(), s.abundances.size()));
            path_votes.assign(n_sol, 0.0);
            for (const auto& pv : loc_path_votes[lid]) {
                const auto& sp = pv.first;
                if (sp.empty()) continue;
                matched.clear();
                double sum_ab = 0.0;
                for (size_t j = 0; j < n_paths; ++j) {
                    const auto& fp = s.paths[j];
                    if (sp.size() <= fp.size()
                        && std::search(fp.begin(), fp.end(), sp.begin(), sp.end()) != fp.end()) {
                        matched.push_back(j);
                        sum_ab += std::max(0.0, s.abundances[j]);
                    }
                }
                if (matched.empty()) continue;
                const double vote = static_cast<double>(pv.second);
                if (matched.size() == 1) {
                    path_votes[matched[0]] += vote;
                } else if (sum_ab > 0.0) {
                    for (size_t j : matched)
                        path_votes[j] += vote * (std::max(0.0, s.abundances[j]) / sum_ab);
                } else {
                    const double share = vote / static_cast<double>(matched.size());
                    for (size_t j : matched) path_votes[j] += share;
                }
            }
        }
        for (size_t i = 0; i < n_sol; ++i) {
            const std::string& seq = s.sequences[i];
            if (seq.size() < min_len) continue;
            const double sv = (i < path_votes.size()) ? path_votes[i] : 0.0;
            cands.push_back({lid, static_cast<int>(i + 1), seq, s.abundances[i], s.delta_mdl, static_cast<int>(s.unphased_bridges.size()), sv});
        }
    }
    if (add_rc) {
        std::sort(cands.begin(), cands.end(), [](const EmittedCand& a, const EmittedCand& b) {
            if (a.seq.size() != b.seq.size()) return a.seq.size() > b.seq.size();
            if (a.abund != b.abund) return a.abund > b.abund;
            return a.seq < b.seq;
        });
    }
    GzTextWriter ofs;
    if (!ofs.open(out_fasta_path)) { stats.status = -6; return stats; }
    std::unordered_set<std::string> seen_canon;
    std::unordered_set<uint64_t> seen_rc_kmers;
    int tx_id = 0;
    for (const auto& c : cands) {
        const std::string& seq = c.seq;
        if (add_rc) {
            std::string rc = revcomp_str(seq);
            const std::string& canon = (seq < rc) ? seq : rc;
            if (seen_canon.count(canon)) continue;
            int n_samp = 0, n_hit = 0;
            size_t step_s = std::max<size_t>(1, (rc.size() > static_cast<size_t>(k)) ? (rc.size() - k) / 32 : 1);
            for (size_t pos = 0; pos + static_cast<size_t>(k) <= rc.size(); pos += step_s) {
                uint64_t km_s = 0; bool ok_k = true;
                for (int j = 0; j < k; ++j) {
                    int b = base_to_2bit(rc[pos + j]);
                    if (b < 0) { ok_k = false; break; }
                    km_s = (km_s << 2) | static_cast<uint64_t>(b);
                }
                if (ok_k) { ++n_samp; if (seen_rc_kmers.count(km_s)) ++n_hit; }
            }
            if (n_samp >= 4 && n_hit * 4 >= n_samp * 3) continue;
            seen_canon.insert(canon);
            for (size_t pos = 0; pos + static_cast<size_t>(k) <= seq.size(); pos += step_s) {
                uint64_t km_s = 0; bool ok_k = true;
                for (int j = 0; j < k; ++j) {
                    int b = base_to_2bit(seq[pos + j]);
                    if (b < 0) { ok_k = false; break; }
                    km_s = (km_s << 2) | static_cast<uint64_t>(b);
                }
                if (ok_k) seen_rc_kmers.insert(km_s);
            }
        }
        ++tx_id;
        char hdr[256];
        int hn = std::snprintf(hdr, sizeof(hdr),
            ">WEFT_DN_L%d_T%d len=%zu abund=%.4g delta_mdl=%.4g unphased_bridges=%d\n",
            c.lid, c.tidx, seq.size(), c.abund, c.dmdl, c.n_unphased);
        const std::string& out_seq = (c.strand_vote < 0.0) ? revcomp_str(seq) : seq;
        std::string rec;
        rec.reserve((size_t)std::max(0, hn) + out_seq.size() + 2);
        if (hn > 0) rec.append(hdr, (size_t)hn);
        rec.append(out_seq);
        rec.push_back('\n');
        if (!ofs.write_str(rec)) { stats.status = -6; return stats; }
    }
    if (!ofs.close()) { stats.status = -6; return stats; }
    stats.n_transcripts = tx_id;
    log_stage("Pass 6 solve & write", static_cast<uint64_t>(tx_id));
    return stats;
}

}  // namespace weft

// ---------------------------------------------------------------------------
// Clean C ABI for Python ctypes / zero-dependency wheel compilation
// ---------------------------------------------------------------------------
#include "ref_guided/engine.hpp"

extern "C" {

int weft_solve_locus_c(
    int n_nodes,
    const double* lengths,
    int n_edges,
    const int* edge_u,
    const int* edge_v,
    const int* is_start,
    const int* is_end,
    int n_meus,
    const int* meu_path_offsets,
    const int* meu_path_nodes,
    const int* meu_mate_offsets,
    const int* meu_mate_nodes,
    const double* meu_weights,
    int n_loci_genome,
    double locus_len_bp,
    double bg_density_per_bp,
    double eps_hat,
    double phi_disp,
    double alpha_fwer,
    int max_out_paths,
    int max_out_nodes,
    int* out_n_paths,
    int* out_path_offsets,
    int* out_path_nodes,
    double* out_abundances,
    int* out_n_unphased,
    int* out_unphased_nodes,
    double* out_delta_mdl,
    double* out_gamma_3p,
    double* out_theta0,
    int k_overlap
) {
    try {
        if (n_nodes <= 0 || !lengths || !is_start || !is_end || n_edges < 0 || n_meus < 0 ||
            !out_n_paths || !out_path_offsets || !out_path_nodes || !out_abundances ||
            !out_n_unphased || !out_unphased_nodes || !out_delta_mdl || !out_gamma_3p || !out_theta0) {
            return -1;
        }
        weft::SegmentDAG dag;
        dag.n_nodes = n_nodes;
        dag.lengths.assign(lengths, lengths + n_nodes);
        for (int i = 0; i < n_nodes; ++i) {
            if (!std::isfinite(dag.lengths[i]) || dag.lengths[i] <= 0.0) return -1;
        }
        dag.edges.assign(n_nodes, {});
        dag.in_edges.assign(n_nodes, {});
        for (int i = 0; i < n_edges; ++i) {
            if (!edge_u || !edge_v) return -1;
            int u = edge_u[i], v = edge_v[i];
            if (u < 0 || u >= n_nodes || v < 0 || v >= n_nodes || u >= v) return -1;
            dag.edges[u].push_back(v);
            dag.in_edges[v].push_back(u);
        }
        for (int i = 0; i < n_nodes; ++i) {
            std::sort(dag.edges[i].begin(), dag.edges[i].end());
            dag.edges[i].erase(std::unique(dag.edges[i].begin(), dag.edges[i].end()), dag.edges[i].end());
            std::sort(dag.in_edges[i].begin(), dag.in_edges[i].end());
            dag.in_edges[i].erase(std::unique(dag.in_edges[i].begin(), dag.in_edges[i].end()), dag.in_edges[i].end());
        }
        dag.is_start.assign(is_start, is_start + n_nodes);
        dag.is_end.assign(is_end, is_end + n_nodes);
        dag.n_loci_genome = n_loci_genome;
        dag.locus_len_bp = locus_len_bp;
        dag.bg_density_per_bp = bg_density_per_bp;
        dag.eps_hat = eps_hat;
        dag.phi_disp = phi_disp;
        dag.alpha_fwer = alpha_fwer;
    dag.k_overlap = k_overlap;

        std::vector<weft::MEU> meus;
        meus.reserve(n_meus);
        for (int i = 0; i < n_meus; ++i) {
            if (!meu_path_offsets || !meu_weights) return -1;
            weft::MEU m;
            int a = meu_path_offsets[i], b = meu_path_offsets[i + 1];
            if (b <= a || !meu_path_nodes) return -1;
            m.path.assign(meu_path_nodes + a, meu_path_nodes + b);
            for (int v : m.path) if (v < 0 || v >= n_nodes) return -1;
            if (meu_mate_offsets && meu_mate_nodes) {
                int ma = meu_mate_offsets[i], mb = meu_mate_offsets[i + 1];
                if (mb < ma) return -1;
                if (mb > ma) {
                    m.mate_path.assign(meu_mate_nodes + ma, meu_mate_nodes + mb);
                    for (int v : m.mate_path) if (v < 0 || v >= n_nodes) return -1;
                }
            }
            if (!std::isfinite(meu_weights[i]) || meu_weights[i] < 0.0) return -1;
            m.weight = meu_weights[i];
            meus.push_back(std::move(m));
        }

        auto sol = weft::solve_locus_internal(dag, meus);
        int np = std::min(static_cast<int>(sol.paths.size()), max_out_paths);
        *out_n_paths = np;
        *out_delta_mdl = sol.delta_mdl;
        *out_gamma_3p = sol.gamma_3p;
        *out_theta0 = sol.theta0;

        int pos = 0;
        out_path_offsets[0] = 0;
        for (int i = 0; i < np; ++i) {
            out_abundances[i] = sol.abundances[i];
            for (int v : sol.paths[i]) {
                if (pos < max_out_nodes) out_path_nodes[pos++] = v;
            }
            out_path_offsets[i + 1] = pos;
        }
        int nu = std::min(static_cast<int>(sol.unphased_bridges.size()), n_nodes);
        *out_n_unphased = nu;
        for (int i = 0; i < nu; ++i) out_unphased_nodes[i] = sol.unphased_bridges[i];
        return 0;
    } catch (...) {
        return -5;
    }
}

int weft_denovo_assemble_c(
    int n_r1,
    const char** r1_paths,
    int n_r2,
    const char** r2_paths,
    const char* out_fasta_path,
    int n_threads,
    int stranded_mode,
    int* out_k_used,
    double* out_eps_hat,
    int* out_n_unitigs,
    int* out_n_loci,
    int* out_n_transcripts
) {
    try {
        if (n_r1 <= 0 || !r1_paths || !out_fasta_path) return -1;
        std::vector<std::string> r1, r2;
        for (int i = 0; i < n_r1; ++i) r1.emplace_back(r1_paths[i]);
        for (int i = 0; i < n_r2; ++i) r2.emplace_back(r2_paths[i]);
        auto st = weft::run_denovo_pipeline(r1, r2, std::string(out_fasta_path), n_threads, stranded_mode);
        if (out_k_used) *out_k_used = st.k_used;
        if (out_eps_hat) *out_eps_hat = st.eps_hat;
        if (out_n_unitigs) *out_n_unitigs = st.n_unitigs;
        if (out_n_loci) *out_n_loci = st.n_loci;
        if (out_n_transcripts) *out_n_transcripts = st.n_transcripts;
        return st.status;
    } catch (...) {
        return -5;
    }
}

int weft_ref_assemble_c(
    int n_bams,
    const char** bam_paths,
    const char* out_gtf,
    const char* ref_fasta,
    const char* out_fasta,
    int stranded_mode,
    int threads,
    int use_umi,
    const char* umi_tag,
    const char* cb_tag,
    const char* guide_gtf,
    const char* out_cell_matrix,
    int* out_n_tx
) {
    try {
        if (n_bams <= 0 || !bam_paths || !out_gtf) return -1;
        std::vector<std::string> bams;
        bams.reserve(n_bams);
        for (int i = 0; i < n_bams; ++i) {
            if (!bam_paths[i]) return -1;
            bams.emplace_back(bam_paths[i]);
        }
        std::string rf = ref_fasta ? std::string(ref_fasta) : std::string();
        std::string ofa = out_fasta ? std::string(out_fasta) : std::string();
        std::string ut = (umi_tag && umi_tag[0]) ? std::string(umi_tag) : std::string("UB");
        std::string ct = (cb_tag && cb_tag[0]) ? std::string(cb_tag) : std::string("CB");
        std::string gg = guide_gtf ? std::string(guide_gtf) : std::string();
        std::string ocm = out_cell_matrix ? std::string(out_cell_matrix) : std::string();
        const int eff_threads = weft::denovo_threads(threads);
        return weft::rg::run(bams, std::string(out_gtf), rf, ofa, stranded_mode, eff_threads,
                             use_umi != 0, ut, ct, gg, ocm, out_n_tx);
    } catch (...) {
        weft::rg::last_error_buf() = "unexpected C++ exception in reference-guided assembler";
        return -5;
    }
}

int weft_ref_assemble_v2_c(
    int n_bams,
    const char** bam_paths,
    const char* out_gtf,
    const char* ref_fasta,
    const char* out_fasta,
    int stranded_mode,
    int threads,
    int use_umi,
    const char* umi_tag,
    const char* cb_tag,
    const char* guide_gtf,
    const char* out_cell_matrix,
    int estimate_only,
    const char* out_gene_abund,
    const char* out_ballgown_dir,
    const char* htslib_path,
    int* out_n_tx
) {
    try {
        if (n_bams <= 0 || !bam_paths || !out_gtf) return -1;
        std::vector<std::string> bams;
        bams.reserve(n_bams);
        for (int i = 0; i < n_bams; ++i) {
            if (!bam_paths[i]) return -1;
            bams.emplace_back(bam_paths[i]);
        }
        std::string rf = ref_fasta ? std::string(ref_fasta) : std::string();
        std::string ofa = out_fasta ? std::string(out_fasta) : std::string();
        std::string ut = (umi_tag && umi_tag[0]) ? std::string(umi_tag) : std::string("UB");
        std::string ct = (cb_tag && cb_tag[0]) ? std::string(cb_tag) : std::string("CB");
        std::string gg = guide_gtf ? std::string(guide_gtf) : std::string();
        std::string ocm = out_cell_matrix ? std::string(out_cell_matrix) : std::string();
        std::string oga = out_gene_abund ? std::string(out_gene_abund) : std::string();
        std::string obg = out_ballgown_dir ? std::string(out_ballgown_dir) : std::string();
        std::string hts = htslib_path ? std::string(htslib_path) : std::string();
        const int eff_threads = weft::denovo_threads(threads);
        return weft::rg::run(bams, std::string(out_gtf), rf, ofa, stranded_mode, eff_threads,
                             use_umi != 0, ut, ct, gg, ocm, out_n_tx,
                             estimate_only != 0, oga, obg, hts);
    } catch (...) {
        weft::rg::last_error_buf() = "unexpected C++ exception in reference-guided assembler";
        return -5;
    }
}

const char* weft_ref_last_error() {
    return weft::rg::last_error();
}

const char* weft_ref_last_warning() {
    return weft::rg::last_warning();
}

}  // extern "C"

#ifdef WEFT_PYTHON_EXTENSION
#include <Python.h>
static PyMethodDef WeftCoreMethods[] = {{nullptr, nullptr, 0, nullptr}};
static struct PyModuleDef weftcoremodule = {
    PyModuleDef_HEAD_INIT, "_weft_core", "WEFT native C++20/OpenMP core", -1, WeftCoreMethods,
    nullptr, nullptr, nullptr, nullptr
};
PyMODINIT_FUNC PyInit__weft_core(void) {
    return PyModule_Create(&weftcoremodule);
}
#endif
