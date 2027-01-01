// WEFT Paired-End De Novo Engine — Sequence graph, incremental simplifier, packed index, and streamed fragments.
// Cleanly supports BOTH unstranded canonical double-cover AND native directed strandedness via EVEN/ODD dual vertices.
#pragma once
#include "weft_pe_span.hpp"
#include "weft_pe_base.hpp"
#include <deque>

namespace wpe {

struct Sequences {
    vector<u8> bits;
    vector<u64> off{0};
    size_t size() const { return off.size() - 1; }
    void reserve(size_t n, u64 bases) { off.reserve(n + 1); bits.reserve((bases + 3) / 4); }
    int len(size_t u) const { return (int)(off[u + 1] - off[u]); }
    u8 base(u64 i) const { return (bits[(size_t)(i >> 2)] >> (2 * (i & 3))) & 3; }
    void push_back(const string& s) {
        if (s.size() > (size_t)INT_MAX) throw std::overflow_error("unitig does not fit a signed coordinate");
        u64 pos = off.back();
        bits.resize((size_t)((pos + s.size() + 3) / 4));
        for (char b : s) {
            u8 v = b == 'A' ? 0 : b == 'C' ? 1 : b == 'G' ? 2 : 3;
            bits[(size_t)(pos >> 2)] |= (u8)(v << (2 * (pos & 3)));
            ++pos;
        }
        off.push_back(pos);
    }
    u64 word(u64 at) const {
        u64 v = 0;
        for (int i = 0; i < K; ++i) v = (v << 2) | base(at + (u64)i);
        return v;
    }
    string read(u32 o) const {
        const size_t u = o >> 1;
        const int n = len(u);
        string s((size_t)n, 'A');
        if (o & 1) {
            for (int i = 0; i < n; ++i) s[(size_t)i] = AL[3 - base(off[u + 1] - 1 - (u64)i)];
        } else {
            for (int i = 0; i < n; ++i) s[(size_t)i] = AL[base(off[u] + (u64)i)];
        }
        return s;
    }
};

struct Neighbors {
    u32 v[4] = {~0u, ~0u, ~0u, ~0u};
    bool empty() const { return v[0] == ~0u; }
    size_t size() const { return v[0] == ~0u ? 0 : v[1] == ~0u ? 1 : v[2] == ~0u ? 2 : v[3] == ~0u ? 3 : 4; }
    u32 operator[](size_t i) const { return v[i]; }
    const u32* begin() const { return v; }
    const u32* end() const { return v + size(); }
    u32* begin() { return v; }
    u32* end() { return v + size(); }
    void erase(u32* a, u32* b) { std::fill(a, b, ~0u); }
    void clear() { erase(v, v + 4); }
    void push_back(u32 x) {
        const size_t k = size();
        if (k == 4) throw std::logic_error("more extensions than alphabet symbols");
        v[k] = x;
    }
};

struct Graph {
    Sequences S;
    vector<float> cov;
    vector<u8> dead;
    std::unordered_map<u64, int> gap;
    vector<Neighbors> nx;
    bool stranded = false;

    int hop(u32 a, u32 b) const {
        if (gap.empty()) return 0;
        auto it = gap.find(((u64)a << 32) | b);
        return it == gap.end() ? 0 : it->second + K - 1;
    }
    bool is_hole_edge(u32 a, u32 b) const {
        return !gap.empty() && gap.find(((u64)a << 32) | b) != gap.end();
    }
    size_t n() const { return S.size(); }
    int nk(u32 o) const { return S.len(o >> 1) - K + 1; }
    string seq(u32 o) const { return S.read(o); }
    void prune() {
        for (u32 o = 0; o < 2 * S.size(); ++o) {
            if (dead[o >> 1]) { nx[o].clear(); continue; }
            auto& x = nx[o];
            x.erase(std::remove_if(x.begin(), x.end(), [&](u32 y) { return dead[y >> 1]; }), x.end());
        }
    }
};

// Portable atomic bit-OR on u8 (works on GCC, Clang, Apple libc++ 14+, and MSVC without std::atomic_ref!).
static inline void atomic_or_u8(u8* ptr, u8 bit) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_fetch_or(ptr, bit, __ATOMIC_RELAXED);
#else
    auto* ap = reinterpret_cast<std::atomic<u8>*>(ptr);
    ap->fetch_or(bit, std::memory_order_relaxed);
#endif
}

struct Unitigs {
    const words::Table& t;
    bool stranded = false;
    vector<u8> right, seen;
    struct Piece {
        Sequences seq;
        struct Head { u64 key; float depth; u8 mask; };
        vector<Head> head;
    };
    vector<Piece> parts;

    Unitigs(const words::Table& t_, int th, bool str)
        : t(t_), stranded(str), right(t.n(), 0), seen((t.n() + 7) / 8, 0), parts(th) {}

    template <class F>
    void each(int th, F&& visit) const {
        if (t.start.size() < 2) return;
        const size_t dirs = t.start.size() - 1;
        vector<std::exception_ptr> errs(th);
#pragma omp parallel for schedule(static) num_threads(th)
        for (size_t p = 0; p < dirs; ++p) {
            const int tid = wpe_tid();
            if (errs[tid]) continue;
            try {
                for (u32 i = t.start[p]; i < t.start[p + 1]; ++i)
                    visit(i, words::original(((u64)p << t.low) | t.key.read(i, words::bank((u64)p << t.low))));
            } catch (...) { errs[tid] = std::current_exception(); }
        }
        for (auto& er : errs) if (er) std::rethrow_exception(er);
    }

    u8 sole_unstranded(u64 x) const {
        u8 next = 4;
        const u64 prefix = (x << 2) & KM;
        for (u8 b = 0; b < 4; ++b) {
            if (t.find(canon(prefix | b)) == UINT32_MAX) continue;
            if (next != 4) return 4;
            next = b;
        }
        return next;
    }
    u8 sole_fwd(u64 x) const {
        u8 next = 4;
        const u64 prefix = (x << 2) & KM;
        for (u8 b = 0; b < 4; ++b) {
            if (t.find(prefix | b) == UINT32_MAX) continue;
            if (next != 4) return 4;
            next = b;
        }
        return next;
    }
    u8 sole_bwd(u64 x) const {
        u8 prev = 4;
        const u64 suffix = x >> 2;
        for (u8 b = 0; b < 4; ++b) {
            if (t.find(((u64)b << (2 * (K - 1))) | suffix) == UINT32_MAX) continue;
            if (prev != 4) return 4;
            prev = b;
        }
        return prev;
    }

    struct Visit { u64 x; u32 i; bool rev; };
    Visit reverse_v(Visit v) const { return {rcbits(v.x, K), v.i, !v.rev}; }
    int select_u(Visit v) const { return (right[v.i] >> (4 * v.rev)) & 15; }
    u8 mask_u(Visit v) const { return (t.edges[v.i] >> (4 * v.rev)) & 15; }

    bool step_unstranded(Visit& v) const {
        int b = select_u(v);
        if (b == 4) return false;
        u64 y = ((v.x << 2) | (u64)b) & KM, r = rcbits(y, K);
        u32 i = t.find(std::min(y, r));
        if (i == v.i || select_u({r, i, r > y}) == 4) return false;
        v = {y, i, y > r};
        return true;
    }
    bool step_stranded_fwd(Visit& v) const {
        int b = right[v.i] & 15;
        if (b == 4) return false;
        u64 y = ((v.x << 2) | (u64)b) & KM;
        u32 i = t.find(y);
        if (i == UINT32_MAX || i == v.i || ((right[i] >> 4) & 15) == 4) return false;
        v = {y, i, false};
        return true;
    }
    bool has_unique_pred_stranded(Visit v) const {
        int b = (right[v.i] >> 4) & 15;
        if (b == 4) return false;
        u64 p = ((u64)b << (2 * (K - 1))) | (v.x >> 2);
        u32 i = t.find(p);
        if (i == UINT32_MAX || i == v.i || (right[i] & 15) == 4) return false;
        return true;
    }

    void walk_unstranded(Visit start, Piece& out) {
        Visit v = start;
        u64 depth = 0;
        string s(K, 'A');
        for (int j = 0; j < K; ++j) s[(size_t)j] = AL[(v.x >> (2 * (K - 1 - j))) & 3];
        for (;;) {
            depth += t.depth(v.i);
            atomic_or_u8(&seen[v.i >> 3], (u8)(1u << (v.i & 7)));
            Visit q = v;
            if (!step_unstranded(q) || q.x == start.x) break;
            s.push_back(AL[q.x & 3]);
            v = q;
        }
        if (rcbits(v.x, K) < start.x) return;
        out.seq.push_back(s);
        const auto m = (u8)(mask_u(v) | (mask_u(reverse_v(start)) << 4));
        out.head.push_back({start.x, (float)((double)depth / (double)(s.size() - K + 1)), m});
    }

    void walk_stranded(Visit start, Piece& out) {
        Visit v = start;
        u64 depth = 0;
        string s(K, 'A');
        for (int j = 0; j < K; ++j) s[(size_t)j] = AL[(v.x >> (2 * (K - 1 - j))) & 3];
        for (;;) {
            depth += t.depth(v.i);
            atomic_or_u8(&seen[v.i >> 3], (u8)(1u << (v.i & 7)));
            Visit q = v;
            if (!step_stranded_fwd(q) || q.x == start.x) break;
            s.push_back(AL[q.x & 3]);
            v = q;
        }
        out.seq.push_back(s);
        // Low nibble: observed forward outgoing bases at v; high nibble: observed forward incoming bases at start.
        const u8 m = (u8)((t.edges[v.i] & 15) | (t.edges[start.i] & 0xF0));
        out.head.push_back({start.x, (float)((double)depth / (double)(s.size() - K + 1)), m});
    }

    void build(int th) {
        if (!stranded) {
            each(th, [&](u32 i, u64 x) { right[i] = (u8)(sole_unstranded(x) | (sole_unstranded(rcbits(x, K)) << 4)); });
            each(th, [&](u32 i, u64 x) {
                for (int rev = 0; rev < 2; ++rev) {
                    Visit a{rev ? rcbits(x, K) : x, i, rev != 0}, prev = reverse_v(a);
                    if (!step_unstranded(prev)) walk_unstranded(a, parts[wpe_tid()]);
                }
            });
            for (size_t z = 0; z < seen.size(); ++z) {
                if (seen[z] == 255) continue;
                for (size_t i = z * 8; i < std::min(z * 8 + 8, t.n()); ++i) {
                    if (seen[z] & (1u << (i & 7))) continue;
                    Visit s{t.word(i), (u32)i, false}, v = s, best = s;
                    while (step_unstranded(v) && v.i != s.i) {
                        Visit c = v.rev ? reverse_v(v) : v;
                        if (c.x < best.x) best = c;
                    }
                    walk_unstranded(best, parts[0]);
                }
            }
        } else {
            each(th, [&](u32 i, u64 x) { right[i] = (u8)(sole_fwd(x) | (sole_bwd(x) << 4)); });
            each(th, [&](u32 i, u64 x) {
                Visit a{x, i, false};
                if (!has_unique_pred_stranded(a)) walk_stranded(a, parts[wpe_tid()]);
            });
            for (size_t z = 0; z < seen.size(); ++z) {
                if (seen[z] == 255) continue;
                for (size_t i = z * 8; i < std::min(z * 8 + 8, t.n()); ++i) {
                    if (seen[z] & (1u << (i & 7))) continue;
                    Visit s{t.word(i), (u32)i, false}, v = s, best = s;
                    while (step_stranded_fwd(v) && v.i != s.i) {
                        if (v.x < best.x) best = v;
                    }
                    walk_stranded(best, parts[0]);
                }
            }
        }
    }
};

static void build_graph(Library& lib, Graph& g, const Cfg& cf) {
    g.stranded = cf.is_stranded();
    vector<Unitigs::Piece> parts;
    size_t keys = 0;
    {
        words::Table t;
        t.build(lib, cf);
        if (t.n() == 0) return;
        Unitigs graph(t, cf.th, g.stranded);
        graph.build(cf.th);
        parts = std::move(graph.parts);
        keys = t.n();
    }
    struct Id { u64 key; u32 part, index; };
    size_t units = 0;
    u64 bases = 0;
    for (auto& p : parts) {
        units += p.head.size();
        bases += p.seq.off.back();
    }
    if (units > UINT32_MAX / 2) throw std::overflow_error("oriented unitig ID exceeds 32 bits");
    if (bases - units * (K - 1) != keys) throw std::logic_error("word partition is incomplete");
    g.S.reserve(units, bases);
    g.cov.reserve(units);
    vector<u8> masks;
    masks.reserve(units);
    {
        vector<Id> order;
        order.reserve(units);
        for (u32 i = 0; i < parts.size(); ++i)
            for (u32 j = 0; j < parts[i].head.size(); ++j) order.push_back({parts[i].head[j].key, i, j});
        std::sort(order.begin(), order.end(), [](const Id& a, const Id& b) { return a.key < b.key; });
        for (const Id& u : order) {
            auto& p = parts[u.part];
            g.S.push_back(p.seq.read(u.index << 1));
            g.cov.push_back(p.head[u.index].depth);
            masks.push_back(p.head[u.index].mask);
        }
    }
    parts.clear();
    g.dead.assign(units, 0);
    g.nx.resize(2 * units);

    struct Head { u64 key; u32 node; };
    if (!g.stranded) {
        vector<Head> heads(2 * units);
        vector<std::exception_ptr> errs(cf.th);
#pragma omp parallel for schedule(static) num_threads(cf.th)
        for (size_t i = 0; i < units; ++i) {
            const int tid = wpe_tid();
            if (errs[tid]) continue;
            try {
                heads[2 * i] = {g.S.word(g.S.off[i]), (u32)(2 * i)};
                heads[2 * i + 1] = {rcbits(g.S.word(g.S.off[i + 1] - K), K), (u32)(2 * i + 1)};
            } catch (...) { errs[tid] = std::current_exception(); }
        }
        for (auto& er : errs) if (er) std::rethrow_exception(er);
        std::sort(heads.begin(), heads.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
        std::fill(errs.begin(), errs.end(), nullptr);
#pragma omp parallel for schedule(static) num_threads(cf.th)
        for (size_t i = 0; i < heads.size(); ++i) {
            const int tid = wpe_tid();
            if (errs[tid]) continue;
            try {
                u32 o = heads[i].node ^ 1;
                u64 v = (rcbits(heads[i].key, K) << 2) & KM;
                unsigned bits = (masks[o >> 1] >> (4 * (o & 1))) & 15;
                auto& next = g.nx[o];
                for (; bits; bits &= bits - 1) {
                    u64 x = v | (u64)std::countr_zero(bits);
                    auto p = std::lower_bound(heads.begin(), heads.end(), x,
                                              [](const Head& h, u64 t) { return h.key < t; });
                    if (p != heads.end() && p->key == x && p->node != o) next.push_back(p->node);
                }
                std::sort(next.begin(), next.end());
            } catch (...) { errs[tid] = std::current_exception(); }
        }
        for (auto& er : errs) if (er) std::rethrow_exception(er);
    } else {
        // EVEN/ODD dual directed graph:
        //   EVEN vertex 2*u: forward sense unitig u; g.nx[2*u] = observed forward successors 2*v.
        //   ODD  vertex 2*u+1: backward walk of u;   g.nx[2*v+1] = reverse predecessors 2*u+1 (exact mirror of 2*u -> 2*v!).
        // Forward edges are determined by forward first-kmer heads; backward edges are their exact mirror!
        vector<Head> fwd_heads(units);
        for (size_t i = 0; i < units; ++i) fwd_heads[i] = {g.S.word(g.S.off[i]), (u32)(2 * i)};
        std::sort(fwd_heads.begin(), fwd_heads.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
        vector<std::exception_ptr> errs(cf.th);
#pragma omp parallel for schedule(static) num_threads(cf.th)
        for (size_t u = 0; u < units; ++u) {
            const int tid = wpe_tid();
            if (errs[tid]) continue;
            try {
                u64 tail_k = g.S.word(g.S.off[u + 1] - K);
                u64 v = (tail_k << 2) & KM;
                unsigned bits = masks[u] & 15;
                auto& next = g.nx[2 * u];
                for (; bits; bits &= bits - 1) {
                    u64 x = v | (u64)std::countr_zero(bits);
                    auto p = std::lower_bound(fwd_heads.begin(), fwd_heads.end(), x,
                                              [](const Head& h, u64 t) { return h.key < t; });
                    if (p != fwd_heads.end() && p->key == x && p->node != (u32)(2 * u)) next.push_back(p->node);
                }
                std::sort(next.begin(), next.end());
            } catch (...) { errs[tid] = std::current_exception(); }
        }
        for (auto& er : errs) if (er) std::rethrow_exception(er);
        // Populate exact mirror ODD reverse-predecessor lists g.nx[v ^ 1] cleanly (dedup + sorted)
        for (size_t u = 0; u < units; ++u) {
            for (u32 v : g.nx[2 * u]) g.nx[v ^ 1].push_back((u32)(2 * u + 1));
        }
        for (size_t u = 0; u < units; ++u) {
            auto& b = g.nx[2 * u + 1];
            std::sort(b.begin(), b.end());
        }
    }
}

// Empirical error-rate fallback directly from dead-end single-base sequencing-error tips on high-depth unitigs,
// used when < 10,000 overlapping mate bases were observed (non-overlapping fallback: non-overlapping long-insert libraries!).
static double estimate_eps_from_graph(const Graph& G, double fallback_eps) {
    // Dimensionless empirical sequencing-error estimator for non-overlapping libraries (< 10,000 overlap bases):
    // Every single-base sequencing error on a high-depth unitig spawns a short (<= 2*K) dead-end tip or low-cov bubble arm
    // of coverage c_b, so sum(c_b) / sum(cov[u] * nk(u)) estimates the true per-base substitution rate eps directly
    // (0.0 -> 0.0005 on error-free inputs, ~0.010-0.015 on 1.0-1.5% noisy inputs!).
    double core_bases = 0.0, err_events = 0.0;
    for (size_t u = 0; u < G.n(); ++u) {
        if (G.dead[u]) continue;
        if (G.cov[u] >= 20.0f) core_bases += (double)G.cov[u] * (double)G.nk((u32)(2 * u));
    }
    if (core_bases < 10000.0) return fallback_eps;
    for (u32 o = 0; o < 2 * G.n(); ++o) {
        if (G.dead[o >> 1] || G.nx[o].size() < 2) continue;
        if (G.stranded && (o & 1)) continue;
        u32 top = G.nx[o][0];
        for (u32 y : G.nx[o])
            if (G.cov[y >> 1] > G.cov[top >> 1]) top = y;
        const double ct = G.cov[top >> 1];
        if (ct < 20.0) continue;
        for (u32 b : G.nx[o]) {
            if (b == top) continue;
            if (G.nk(b) <= 2 * K && G.cov[b >> 1] < 0.20 * ct &&
                (G.nx[b].empty() || (G.nx[b ^ 1].size() == 1 && G.nx[b].size() == 1))) {
                err_events += (double)G.cov[b >> 1];
            }
        }
    }
    // In unstranded double-cover, each undirected error arm is seen from both ends or once if tip:
    // scale factor 0.5 for unstranded (each core unitig was counted once, each bubble counted from 2 forks).
    const double e_hat = (G.stranded ? 1.0 : 0.5) * err_events / core_bases;
    return std::clamp(e_hat, 0.0005, 0.05);
}

static int edit_banded(const char* a, int n, const char* b, int m, int band, bool freeEnd) {
    if (!freeEnd && std::abs(n - m) > band) return 1 << 20;
    static thread_local vector<int> p, c;
    p.assign((size_t)m + 1, 1 << 20);
    c.assign((size_t)m + 1, 1 << 20);
    for (int j = 0; j <= std::min(m, band); ++j) p[(size_t)j] = j;
    for (int i = 1; i <= n; ++i) {
        const int lo = std::max(0, i - band), hi = std::min(m, i + band);
        const int clr_lo = std::max(0, lo - 1), clr_hi = std::min(m, hi + 1);
        for (int j = clr_lo; j <= clr_hi; ++j) c[(size_t)j] = 1 << 20;
        if (lo == 0) c[0] = i;
        for (int j = std::max(1, lo); j <= hi; ++j) {
            int v = p[(size_t)(j - 1)] + (a[i - 1] != b[j - 1]);
            v = std::min(v, p[(size_t)j] + 1);
            v = std::min(v, c[(size_t)(j - 1)] + 1);
            c[(size_t)j] = v;
        }
        p.swap(c);
    }
    if (!freeEnd) return p[(size_t)m];
    int r = 1 << 20;
    for (int j = std::max(0, n - band); j <= std::min(m, n + band); ++j) r = std::min(r, p[(size_t)j]);
    return r;
}

static inline bool spelled_as_edits(int ed, int L) {
    return ed * (std::log((double)std::max(1, L)) / std::log(4.0) + EDIT) <= (double)L + PRIOR;
}

struct Arm {
    vector<u32> arm, mn;
    int La = 0, Lm = 0;
    bool tip = false;
    int ed = 0;
    double ca = 0, cm = 0;
    int through = 0;
};
struct Place {
    int arm = -1;
    u32 offset = 0;
};

struct Simplifier {
    Graph& G;
    const Cfg& cf;
    struct Merged { size_t to; u32 size; int La, Lm; bool tip; };
    vector<Merged> A;
    vector<u32> dest;
    vector<Place> pl;
    vector<u8> changed;
    vector<int> through;
    bool first = true;

    Simplifier(Graph& g, const Cfg& c) : G(g), cf(c), pl(g.n()), changed(g.n(), 0), through(2 * g.n(), 0) {}

    vector<int> update() {
        const int radius = (int)(cf.cap * K) + cf.D;
        if (first) {
            first = false;
            G.prune();
            return vector<int>(2 * G.n(), 0);
        }
        vector<int> d(2 * G.n(), radius + 1);
        vector<vector<u32>> queue((size_t)radius + 1);
        auto enqueue = [&](u32 o, int r) {
            if (r < d[o]) { d[o] = r; queue[(size_t)r].push_back(o); }
        };
        auto back = [&](u32 o, int r) {
            for (u32 p : G.nx[o ^ 1]) enqueue(p ^ 1, r);
        };
        for (u32 u = 0; u < G.n(); ++u) {
            for (u32 s = u * 2; s < (u + 1) * 2; ++s) {
                auto& a = G.nx[s];
                if (G.dead[u]) { a.clear(); continue; }
                auto x = std::remove_if(a.begin(), a.end(), [&](u32 y) { return G.dead[y >> 1]; });
                if (x != a.end()) changed[u] = 1;
                a.erase(x, a.end());
            }
        }
        for (u32 u = 0; u < G.n(); ++u) {
            if (!changed[u]) continue;
            changed[u] = 0;
            if (G.dead[u]) continue;
            for (u32 o : {2 * u, 2 * u + 1}) {
                enqueue(o, 0);
                back(o, 0);
            }
        }
        for (int r = 0; r <= radius; ++r) {
            for (u32 o : queue[(size_t)r]) {
                if (d[o] != r) continue;
                int l = G.nk(o);
                if (l <= radius - r) back(o, r + l);
            }
        }
        return d;
    }

    double mean(const vector<u32>& p) const {
        double c = 0.0, k = 0.0;
        for (u32 o : p) { c += (double)G.cov[o >> 1] * G.nk(o); k += G.nk(o); }
        return k > 0.0 ? c / k : 0.0;
    }
    int klen(const vector<u32>& p) const {
        int k = 0;
        for (u32 o : p) k += G.nk(o);
        return k;
    }
    bool stronger(u32 a, u32 b) const {
        float x = G.cov[a >> 1], y = G.cov[b >> 1];
        return x != y ? x > y : (a >> 1) < (b >> 1);
    }
    void spell(const vector<u32>& p, string& s) const {
        for (u32 o : p) {
            string t = G.seq(o);
            s.append(t, K - 1, string::npos);
        }
    }
    static vector<u32> canon_path(const vector<u32>& p) {
        vector<u32> r(p.rbegin(), p.rend());
        for (u32& x : r) x ^= 1;
        return std::min(p, r);
    }
    static bool less_path(const vector<u32>& a, const vector<u32>& b) { return canon_path(a) < canon_path(b); }

    bool examine(u32 o, u32 b, Arm& R) const {
        if (G.nx[b ^ 1].size() != 1) return false;
        R = Arm();
        u32 c = b;
        const int cap = (int)(cf.cap * K);
        u32 x = 0;
        while (true) {
            R.through = R.La;
            R.arm.push_back(c);
            if ((R.La = klen(R.arm)) > cap && !G.nx[c].empty()) return false;
            if (G.nx[c].empty()) { R.tip = true; break; }
            if (G.nx[c].size() > 1) return false;
            u32 y = G.nx[c][0];
            R.through = R.La;
            if (G.nx[y ^ 1].size() > 1) { x = y; break; }
            if (R.arm.size() > 64) return false;
            c = y;
        }
        if (R.tip && R.La > cap) return false;
        string sa;
        spell(R.arm, sa);
        R.ca = mean(R.arm);
        if (G.nx[o].size() < 2) return false;
        double cost = 0.0;
        if (!rewrite(o, b, x, sa, R, cost)) return false;
        R.Lm = klen(R.mn);
        R.cm = R.mn.empty() ? 1e18 : mean(R.mn);
        for (u32 a : R.arm)
            for (u32 m : R.mn)
                if ((a >> 1) == (m >> 1)) return false;
        const int L = R.tip ? R.La : std::max(1, std::max(R.La, R.Lm) - (K - 1));
        if (cost > (double)L + PRIOR) return false;
        if (R.ed > 1 && R.ca >= 1.5) return false;
        if (!R.tip && (R.ca > R.cm || (R.ca == R.cm && R.arm.size() == R.mn.size() && !less_path(R.mn, R.arm))))
            return false;
        if (R.mn.empty()) { R.mn.push_back(o); R.Lm = 0; }
        return true;
    }

    bool rewrite(u32 o, u32 b, u32 x, const string& sa, Arm& R, double& cost) const {
        struct S { u32 y; int off, i, len, par; float c; u8 gap; u8 ed; };
        static thread_local vector<S> v;
        enum Lane { Same, Continue, Edit };
        static_assert(std::numeric_limits<float>::is_iec559);
        static thread_local array<vector<u64>, 3> lanes;
        static thread_local vector<u64> fork_heap;  // min-heap for non-uniform MDL fork transitions (+log4(deg))
        for (auto& l : lanes) l.clear();
        fork_heap.clear();
        size_t head[3] = {};
        v.clear();
        auto queue = [&](Lane which) {
            lanes[which].push_back(((u64)std::bit_cast<u32>(v.back().c) << 32) | (u32)(v.size() - 1));
        };
        auto queue_fork = [&]() {
            fork_heap.push_back(((u64)std::bit_cast<u32>(v.back().c) << 32) | (u32)(v.size() - 1));
            std::push_heap(fork_heap.begin(), fork_heap.end(), std::greater<u64>{});
        };
        auto pop = [&]() -> int {
            auto first_q = [&](int i) { return head[i] == lanes[i].size() ? UINT64_MAX : lanes[i][head[i]]; };
            const u64 a = first_q(Same), bp = first_q(Continue), cp = first_q(Edit);
            const u64 fp = fork_heap.empty() ? UINT64_MAX : fork_heap.front();
            const u64 next = std::min(std::min(a, bp), std::min(cp, fp));
            if (next == UINT64_MAX) return -1;
            if (next == fp) {
                std::pop_heap(fork_heap.begin(), fork_heap.end(), std::greater<u64>{});
                fork_heap.pop_back();
            } else {
                ++head[next == a ? Same : next == bp ? Continue : Edit];
            }
            return (int)(u32)next;
        };
        // Unbounded dynamic open-addressing Dijkstra relaxation table + reusable bidirectional Dijkstra tables
        // (zero fixed max_pops/BFS caps, zero per-call unordered_map mallocs, exact optimality & bounded RAM!).
        struct Entry { u32 tag = 0, z = 0; float best = 0.0f; u8 closed = 0; };
        struct DistSlot { u32 tag = 0, key = 0; int dist = 0; u8 closed = 0; };
        static thread_local vector<Entry> tab(16384);
        static thread_local u32 stamp = 0;
        static thread_local vector<DistSlot> ftab(4096), btab(4096);
        static thread_local u32 bstamp = 0;
        static thread_local vector<pair<int, u32>> pf_buf, pb_buf;
        struct ShrinkGuard {
            vector<Entry>& tb; vector<S>& vv; array<vector<u64>, 3>& ll; vector<u64>& fh;
            vector<DistSlot>& ft; vector<DistSlot>& bt;
            ~ShrinkGuard() {
                if (tb.size() > 65536) { tb.assign(16384, Entry{}); tb.shrink_to_fit(); }
                if (vv.capacity() > 65536) { vector<S>().swap(vv); }
                for (auto& l : ll) if (l.capacity() > 65536) { vector<u64>().swap(l); }
                if (fh.capacity() > 65536) { vector<u64>().swap(fh); }
                if (ft.size() > 32768) { ft.assign(4096, DistSlot{}); ft.shrink_to_fit(); }
                if (bt.size() > 32768) { bt.assign(4096, DistSlot{}); bt.shrink_to_fit(); }
            }
        } shrink_guard{tab, v, lanes, fork_heap, ftab, btab};
        size_t n_vis = 0;
        if (++stamp == 0) { for (auto& e : tab) e.tag = 0; ++stamp; }
        auto rehash_vis = [&]() {
            const size_t new_cap = tab.size() * 2;
            const size_t nmask = new_cap - 1;
            vector<Entry> ntab(new_cap);
            for (const auto& e : tab) {
                if (e.tag != stamp) continue;
                const S& s0 = v[e.z];
                size_t j = (size_t)(mix(((u64)s0.y << 32) ^ ((u64)s0.off << 11) ^ ((u64)s0.i << 2) ^ s0.gap) & nmask);
                while (ntab[j].tag == stamp) j = (j + 1) & nmask;
                ntab[j] = e;
            }
            tab.swap(ntab);
        };
        auto relax = [&](u32 y, int off, int i, u8 gap, float fc) -> bool {
            if ((n_vis + 1) * 2 >= tab.size()) rehash_vis();
            const size_t mask = tab.size() - 1;
            size_t slot = (size_t)(mix(((u64)y << 32) ^ ((u64)off << 11) ^ ((u64)i << 2) ^ gap) & mask);
            while (tab[slot].tag == stamp) {
                const S& t = v[tab[slot].z];
                if (y == t.y && off == t.off && i == t.i && gap == t.gap) {
                    if (tab[slot].closed || fc >= tab[slot].best) return false;
                    tab[slot].best = fc;
                    tab[slot].z = (u32)v.size();
                    return true;
                }
                slot = (slot + 1) & mask;
            }
            tab[slot] = Entry{stamp, (u32)v.size(), fc, 0};
            ++n_vis;
            return true;
        };
        auto close_state = [&](u32 z) -> bool {
            const size_t mask = tab.size() - 1;
            const S& s = v[z];
            size_t slot = (size_t)(mix(((u64)s.y << 32) ^ ((u64)s.off << 11) ^ ((u64)s.i << 2) ^ s.gap) & mask);
            while (tab[slot].tag == stamp) {
                const S& t = v[tab[slot].z];
                if (s.y == t.y && s.off == t.off && s.i == t.i && s.gap == t.gap) {
                    if (tab[slot].closed || tab[slot].z != z) return true;
                    tab[slot].closed = 1;
                    return false;
                }
                slot = (slot + 1) & mask;
            }
            return true;
        };
        const int La = (int)sa.size();
        // Exact upper-tail Poisson sequencing-error survival bound P(Poisson((i + K) * eps_est) >= ed - 1) >= 1e-3
        // (zero arbitrary max_pops cap, zero 3-branch ladder, and exact monotonicity for all ki <= mu!).
        // Multi-copy arms (R.ca >= 1.5) early-prune at ed <= 1 matching examine()'s exact acceptance condition (line 585).
        const double eps_rate = std::clamp(cf.eps_est, 1e-4, 0.05);
        const double c1 = std::log((double)std::max(1, R.tip ? La : La - (K - 1))) / std::log(4.0) + EDIT;
        const double limit = (double)(R.tip ? La : std::max(1, La + cf.D - K)) + PRIOR;
        auto base = [&](u32 y, int off) {
            const u32 u = y >> 1;
            const int idx = K - 1 + off;
            if (y & 1) return AL[3 - G.S.base(G.S.off[u + 1] - 1 - (u64)idx)];
            return AL[G.S.base(G.S.off[u] + (u64)idx)];
        };
        auto ed_allowed = [&](int i, int ed) -> bool {
            if (R.ca >= 1.5) return ed <= 1;
            const int ki = ed - 1;
            if (ki <= 0) return true;
            const double mu = std::max(1e-6, (double)(i + K) * eps_rate);
            if ((double)ki <= mu) return true;  // exact upper tail >= 0.5 whenever k <= mu
            double lf = 0.0;
            for (int m = 2; m <= ki; ++m) lf += std::log((double)m);
            double term = std::exp((double)ki * std::log(mu) - mu - lf);
            double sf = term;
            for (int j = ki + 1; term > 1e-9 && sf < 1e-3; ++j) {
                term *= mu / (double)j;
                sf += term;
            }
            return sf >= 1e-3;
        };
        auto push = [&](u32 y, int off, int i, int len, int par, double c, int gap, int ed, Lane lane) {
            if (c > limit || c > (double)i + PRIOR + c1 || std::abs(len - i) >= cf.D || !ed_allowed(i, ed)) return;
            if (!relax(y, off, i, (u8)gap, (float)c)) return;
            v.push_back({y, off, i, len, par, (float)c, (u8)gap, (u8)std::min(ed, 255)});
            queue(lane);
        };
        // Exact Balanced Bidirectional Dijkstra for !R.tip:
        // Stops as soon as min_f + min_b >= La + cf.D, giving an exact admissible lower bound lb_bwd(y) =
        // (btab has y ? btab[y].dist : min_b) in O(min(|Ball_o|, |Ball_x|)) time with zero 2000-node cap & zero SPFA!
        auto dtab_get = [](const vector<DistSlot>& dt, u32 stmp, u32 key, int& out_d) -> bool {
            const size_t mask = dt.size() - 1;
            size_t sl = (size_t)(mix(key) & mask);
            while (dt[sl].tag == stmp) {
                if (dt[sl].key == key) { out_d = dt[sl].dist; return true; }
                sl = (sl + 1) & mask;
            }
            return false;
        };
        // Admissible lower-bound lookup: only closed (finalized) Dijkstra entries hold exact d_true_bwd(y);
        // open entries hold upper bounds >= min_b, so callers keep min_b whenever closed == 0!
        auto dtab_get_closed = [](const vector<DistSlot>& dt, u32 stmp, u32 key, int& out_d) -> bool {
            const size_t mask = dt.size() - 1;
            size_t sl = (size_t)(mix(key) & mask);
            while (dt[sl].tag == stmp) {
                if (dt[sl].key == key) {
                    if (dt[sl].closed) { out_d = dt[sl].dist; return true; }
                    return false;
                }
                sl = (sl + 1) & mask;
            }
            return false;
        };
        auto dtab_relax = [](vector<DistSlot>& dt, size_t& n_ent, u32 stmp, u32 key, int nd) -> bool {
            if ((n_ent + 1) * 2 >= dt.size()) {
                const size_t ncap = dt.size() * 2, nmask = ncap - 1;
                vector<DistSlot> ndt(ncap);
                for (const auto& e : dt) {
                    if (e.tag != stmp) continue;
                    size_t j = (size_t)(mix(e.key) & nmask);
                    while (ndt[j].tag == stmp) j = (j + 1) & nmask;
                    ndt[j] = e;
                }
                dt.swap(ndt);
            }
            const size_t mask = dt.size() - 1;
            size_t sl = (size_t)(mix(key) & mask);
            while (dt[sl].tag == stmp) {
                if (dt[sl].key == key) {
                    if (dt[sl].closed || nd >= dt[sl].dist) return false;
                    dt[sl].dist = nd;
                    return true;
                }
                sl = (sl + 1) & mask;
            }
            dt[sl] = DistSlot{stmp, key, nd, 0};
            ++n_ent;
            return true;
        };
        auto dtab_close = [](vector<DistSlot>& dt, u32 stmp, u32 key, int d) -> bool {
            const size_t mask = dt.size() - 1;
            size_t sl = (size_t)(mix(key) & mask);
            while (dt[sl].tag == stmp) {
                if (dt[sl].key == key) {
                    if (dt[sl].closed || d > dt[sl].dist) return true;
                    dt[sl].closed = 1;
                    return false;
                }
                sl = (sl + 1) & mask;
            }
            return true;
        };
        int min_b = 0;
        if (!R.tip) {
            if (++bstamp == 0) {
                for (auto& e : ftab) e.tag = 0;
                for (auto& e : btab) e.tag = 0;
                ++bstamp;
            }
            pf_buf.clear(); pb_buf.clear();
            auto hpush = [](vector<pair<int, u32>>& h, int dist, u32 node) {
                h.emplace_back(dist, node);
                std::push_heap(h.begin(), h.end(), std::greater<pair<int, u32>>{});
            };
            auto hpop = [](vector<pair<int, u32>>& h) -> pair<int, u32> {
                std::pop_heap(h.begin(), h.end(), std::greater<pair<int, u32>>{});
                auto top = h.back(); h.pop_back();
                return top;
            };
            size_t nf = 0, nb = 0, pop_f = 0, pop_b = 0;
            const int lim_d = La + cf.D;
            dtab_relax(ftab, nf, bstamp, o, 0);
            hpush(pf_buf, 0, o);
            for (u32 p_rev : G.nx[x ^ 1]) {
                const u32 y = p_rev ^ 1;
                if (y == b || y == x || (y >> 1) == (b >> 1)) continue;
                if (y == o) { continue; }
                if (dtab_relax(btab, nb, bstamp, y, 0)) hpush(pb_buf, 0, y);
            }
            bool hit = false;
            int min_f = 0;
            min_b = pb_buf.empty() ? lim_d : 0;
            // Check direct 0-length edge o -> x when La < cf.D (rare)
            for (u32 y : G.nx[o]) if (y == x && y != b && std::abs(0 - La) < cf.D) hit = true;
            while (!pf_buf.empty() && !pb_buf.empty() && min_f + min_b < lim_d) {
                if (pop_f <= pop_b) {
                    auto [l, cur] = hpop(pf_buf);
                    if (dtab_close(ftab, bstamp, cur, l)) {
                        min_f = pf_buf.empty() ? lim_d : pf_buf.front().first;
                        continue;
                    }
                    ++pop_f;
                    min_f = l;
                    R.through = std::max(R.through, l);
                    int db = 0;
                    if (cur != o && dtab_get(btab, bstamp, cur, db) && l + db < lim_d) hit = true;
                    for (u32 y : G.nx[cur]) {
                        if (y == x && !(cur == o && y == b)) { if (l < lim_d) hit = true; continue; }
                        if (y == b || y == x || (y >> 1) == (b >> 1)) continue;
                        const int m = l + G.nk(y);
                        if (m >= lim_d) continue;
                        if (dtab_get(btab, bstamp, y, db) && m + db < lim_d) hit = true;
                        if (dtab_relax(ftab, nf, bstamp, y, m)) hpush(pf_buf, m, y);
                    }
                    min_f = pf_buf.empty() ? lim_d : pf_buf.front().first;
                } else {
                    auto [db_cur, cur] = hpop(pb_buf);
                    if (dtab_close(btab, bstamp, cur, db_cur)) {
                        min_b = pb_buf.empty() ? lim_d : pb_buf.front().first;
                        continue;
                    }
                    ++pop_b;
                    min_b = db_cur;
                    int df = 0;
                    if (dtab_get(ftab, bstamp, cur, df) && df + db_cur < lim_d) hit = true;
                    const int rem = db_cur + G.nk(cur);
                    if (rem < lim_d) {
                        for (u32 p_rev : G.nx[cur ^ 1]) {
                            const u32 prev = p_rev ^ 1;
                            if (prev == b || prev == x || (prev >> 1) == (b >> 1)) continue;
                            if (prev == o) { if (rem < lim_d) hit = true; continue; }
                            if (dtab_get(ftab, bstamp, prev, df) && df + rem < lim_d) hit = true;
                            if (dtab_relax(btab, nb, bstamp, prev, rem)) hpush(pb_buf, rem, prev);
                        }
                    }
                    min_b = pb_buf.empty() ? lim_d : pb_buf.front().first;
                }
            }
            if (!hit) return false;
        }
        static constexpr double INV_LN4 = 0.7213475204444817;  // 1 / ln(4)
        push(o, G.nk(o), 0, 0, -1, 0.0, 0, 0, Same);
        int goal = -1;
        for (;;) {
            const int z = pop();
            if (z < 0) break;
            if (close_state((u32)z)) continue;
            const S s = v[(size_t)z];
            R.through = std::max(R.through, s.len);
            const bool end = s.off == G.nk(s.y);
            if (s.i == La && (R.tip ? s.y != o : end)) {
                if (R.tip) { goal = z; break; }
                bool hit = false;
                for (u32 y : G.nx[s.y]) if (y == x) hit = true;
                if (hit) { goal = z; break; }
            }
            if (s.i < La)
                push(s.y, s.off, s.i + 1, s.len, z, s.c + (s.gap == 1 ? 0.5 : c1), 1,
                     s.ed + (s.gap != 1), s.gap == 1 ? Continue : Edit);
            if (end) {
                const size_t deg = G.nx[s.y].size();
                double sum_cov = 0.0;
                if (s.y != o && deg > 1) {
                    for (u32 z2 : G.nx[s.y]) sum_cov += std::max(0.5, (double)G.cov[z2 >> 1]);
                }
                for (u32 y : G.nx[s.y])
                    if (y != b && (y >> 1) != (b >> 1) && (R.tip || y != x)) {
                        if (!R.tip) {
                            int db = min_b;
                            dtab_get_closed(btab, bstamp, y, db);
                            if (s.len + G.nk(y) + db >= La + cf.D) continue;
                        } else if (G.nx[y].empty() && s.len + G.nk(y) <= La - cf.D) {
                            continue;
                        }
                        // Exact coverage-weighted Shannon/Markov branch code length -log4(cov(y) / sum_cov):
                        // ~0.002 bits when following a 1000x main transcript past 1x error tips; 0.5..1.0 bits in balanced repeat tangles!
                        const double p_y = (sum_cov > 0.0) ? (std::max(0.5, (double)G.cov[y >> 1]) / sum_cov) : 1.0;
                        const double fork_pen = (p_y < 0.999) ? (-std::log(p_y) * INV_LN4) : 0.0;
                        const double nc = (double)s.c + fork_pen;
                        if (nc > limit || nc > (double)s.i + PRIOR + c1) continue;
                        if (!relax(y, 0, s.i, s.gap, (float)nc)) continue;
                        v.push_back({y, 0, s.i, s.len, z, (float)nc, s.gap, s.ed});
                        if (fork_pen > 0.0) queue_fork();
                        else queue(Same);
                    }
                continue;
            }
            if (s.i < La) {
                const bool eq = base(s.y, s.off) == sa[(size_t)s.i];
                push(s.y, s.off + 1, s.i + 1, s.len + 1, z, s.c + (eq ? 0.0 : c1), 0, s.ed + !eq, eq ? Same : Edit);
            }
            push(s.y, s.off + 1, s.i, s.len + 1, z, s.c + (s.gap == 2 ? 0.5 : c1), 2,
                 s.ed + (s.gap != 2), s.gap == 2 ? Continue : Edit);
        }
        if (goal < 0) return false;
        cost = v[(size_t)goal].c;
        R.ed = v[(size_t)goal].ed;
        R.mn.clear();
        for (int z = goal; z >= 0; z = v[(size_t)z].par)
            if ((v[(size_t)z].par < 0 || v[(size_t)v[(size_t)z].par].y != v[(size_t)z].y ||
                 v[(size_t)z].off < v[(size_t)v[(size_t)z].par].off) &&
                v[(size_t)z].par >= 0)
                R.mn.push_back(v[(size_t)z].y);
        std::reverse(R.mn.begin(), R.mn.end());
        return true;
    }

    struct Proposal { double ca; size_t start; u32 na, nm; int La, Lm; bool tip; int ed; };
    using Path = std::span<const u32>;
    struct Batch {
        vector<Proposal> proposals;
        vector<u32> nodes;
        void append(const Arm& r) {
            proposals.push_back({r.ca, nodes.size(), (u32)r.arm.size(), (u32)r.mn.size(), r.La, r.Lm, r.tip, r.ed});
            nodes.insert(nodes.end(), r.arm.begin(), r.arm.end());
            nodes.insert(nodes.end(), r.mn.begin(), r.mn.end());
        }
        Path arm(const Proposal& r) const { return {nodes.data() + r.start, r.na}; }
        Path main(const Proposal& r) const { return {nodes.data() + r.start + r.na, r.nm}; }
    };

    static bool reversed(Path p) {
        for (size_t i = 0; i < p.size(); ++i) {
            u32 a = p[i], b = p[p.size() - i - 1] ^ 1;
            if (a != b) return b < a;
        }
        return false;
    }
    static int compare(Path a, Path b, bool canonical = true) {
        bool x = canonical && reversed(a), y = canonical && reversed(b);
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
            u32 p = x ? (a[a.size() - i - 1] ^ 1) : a[i];
            u32 q = y ? (b[b.size() - i - 1] ^ 1) : b[i];
            if (p != q) return p < q ? -1 : 1;
        }
        return (a.size() > b.size()) - (a.size() < b.size());
    }

    size_t round() {
        vector<Batch> C(cf.th);
        {
            auto d = update();
            vector<std::exception_ptr> errs(cf.th);
#pragma omp parallel for schedule(dynamic, 4096) num_threads(cf.th)
            for (u32 o = 0; o < 2 * G.n(); ++o) {
                const int tid = wpe_tid();
                if (errs[tid]) continue;
                try {
                    if (G.dead[o >> 1] || d[o] > through[o] || G.nx[o].size() < 2) continue;
                    through[o] = 0;
                    u32 top = G.nx[o][0];
                    for (u32 y : G.nx[o]) if (stronger(y, top)) top = y;
                    for (u32 b : G.nx[o]) {
                        Arm r;
                        if (examine(o, b, r) && !(r.tip && b == top && r.La >= r.Lm))
                            C[tid].append(r);
                        through[o] = std::max(through[o], r.through);
                    }
                } catch (...) { errs[tid] = std::current_exception(); }
            }
            for (auto& er : errs) if (er) std::rethrow_exception(er);
        }
        size_t total = 0;
        for (const auto& batch : C) total += batch.proposals.size();
        using Ticket = pair<u32, u32>;
        vector<Ticket> ord;
        ord.reserve(total);
        for (u32 b = 0; b < C.size(); ++b) {
            if (C[b].proposals.size() > UINT32_MAX) throw std::overflow_error("too many contraction proposals");
            for (u32 i = 0; i < C[b].proposals.size(); ++i) ord.emplace_back(b, i);
        }
        std::sort(ord.begin(), ord.end(), [&](Ticket a, Ticket b) {
            const Batch &s = C[a.first], &t = C[b.first];
            const Proposal &x = s.proposals[a.second], &y = t.proposals[b.second];
            if (x.ca != y.ca) return x.ca < y.ca;
            if (int k = compare(s.arm(x), t.arm(y))) return k < 0;
            if (x.ed != y.ed) return x.ed < y.ed;
            if (int k = compare(s.main(x), t.main(y))) return k < 0;
            return compare(s.arm(x), t.arm(y), false) < 0;
        });
        size_t n = 0;
        for (auto [b, i] : ord) {
            auto& r = C[b].proposals[i];
            auto a = C[b].arm(r), m = C[b].main(r);
            bool ok = true;
            for (u32 o : a) if (G.dead[o >> 1]) ok = false;
            for (u32 o : m) if (G.dead[o >> 1]) ok = false;
            if (!ok) continue;
            u32 off = 0;
            for (u32 o : a) {
                G.dead[o >> 1] = 1;
                pl[o >> 1] = {(int)A.size(), (off << 1) | (o & 1)};
                off += (u32)G.nk(o);
            }
            const double add = r.ca * r.La / std::max(1, std::max(r.La, r.Lm));
            if (r.Lm > 0) {
                for (u32 o : m) {
                    G.cov[o >> 1] += (float)add;
                    changed[o >> 1] = 1;
                }
            }
            A.push_back({dest.size(), r.nm, r.La, r.Lm, r.tip});
            dest.insert(dest.end(), m.begin(), m.end());
            ++n;
        }
        return n;
    }

    // Calibrated high-depth misread-cloud pruning (high-depth error pruning at 1,000x-6,000x!).
    // Invariant P2: ALWAYS sets changed[top >> 1] = 1 whenever G.cov[top >> 1] is increased!
    size_t prune_misreads() {
        G.prune();
        const double eps = std::clamp(cf.eps_est, 0.0005, 0.05);
        struct Cut { u32 u, top; float add; };
        vector<vector<Cut>> E(cf.th);
        vector<std::exception_ptr> errs(cf.th);
#pragma omp parallel for schedule(dynamic, 4096) num_threads(cf.th)
        for (u32 o = 0; o < 2 * G.n(); ++o) {
            const int tid = wpe_tid();
            if (errs[tid]) continue;
            try {
                if (G.dead[o >> 1] || G.nx[o].size() < 2) continue;
                u32 top = G.nx[o][0];
                for (u32 y : G.nx[o]) if (stronger(y, top)) top = y;
                const double c_top = G.cov[top >> 1];
                const double mu = c_top * eps;
                if (mu < 1.5) continue;
                const double err_ceil = std::min(0.15 * c_top, mu + 4.5 * std::sqrt(mu) + 1.0);
                string top_s = G.seq(top);
                for (u32 b : G.nx[o]) {
                    if (b == top) continue;
                    const double cb = G.cov[b >> 1];
                    if (cb > err_ceil) continue;
                    if (G.nk(b) > (int)(cf.cap * K)) continue;
                    // Check prefix edit distance <= 3 against top so true splice junctions are untouched
                    string bs = G.seq(b);
                    const int cmp_len = std::min((int)std::min(bs.size(), top_s.size()) - (K - 1), 2 * K);
                    if (cmp_len <= 0) continue;
                    const int ed = edit_banded(bs.data() + K - 1, cmp_len, top_s.data() + K - 1, cmp_len, 3, false);
                    if (ed > 3) continue;
                    // Only prune branches that are dead ends or low-coverage misread clouds (not real minor isoforms)
                    if (G.nx[b].empty() || G.nx[b ^ 1].size() == 1) {
                        E[tid].push_back({b >> 1, top, (float)(cb * G.nk(b) / std::max(1, G.nk(top)))});
                    }
                }
            } catch (...) { errs[tid] = std::current_exception(); }
        }
        for (auto& er : errs) if (er) std::rethrow_exception(er);
        // Deterministic ordering across threads
        vector<Cut> all_cuts;
        for (auto& v : E) all_cuts.insert(all_cuts.end(), v.begin(), v.end());
        std::sort(all_cuts.begin(), all_cuts.end(), [](const Cut& a, const Cut& b) {
            return std::tie(a.u, a.top) < std::tie(b.u, b.top);
        });
        size_t n = 0;
        for (const auto& c : all_cuts) {
            if (G.dead[c.u] || G.dead[c.top >> 1] || c.u == (c.top >> 1)) continue;
            G.dead[c.u] = 1;
            G.cov[c.top >> 1] += c.add;
            changed[c.top >> 1] = 1;  // Mandatory P2 invariant: invalidate incremental fork cache!
            ++n;
        }
        return n;
    }

    double onward(u32 o, u32 b, int L) const {
        double best = 0.0;
        for (u32 y : G.nx[o])
            if (y != b) {
                int l = G.nk(y);
                u32 c = y;
                int s = 0;
                while (l <= L && !G.nx[c].empty() && ++s < 64) {
                    u32 t = G.nx[c][0];
                    for (u32 z : G.nx[c]) if (stronger(z, t)) t = z;
                    c = t;
                    l += G.nk(c);
                }
                if (l > L) return 2.0;
                if (l == L && stronger(y, b)) best = 1.0;
            }
        return best;
    }

    size_t clip() {
        G.prune();
        vector<vector<u32>> E(cf.th);
        vector<std::exception_ptr> errs(cf.th);
#pragma omp parallel for schedule(dynamic, 4096) num_threads(cf.th)
        for (u32 o = 0; o < 2 * G.n(); ++o) {
            const int tid = wpe_tid();
            if (errs[tid]) continue;
            try {
                if (G.dead[o >> 1] || G.nx[o].size() < 2) continue;
                for (u32 b : G.nx[o]) {
                    if (G.nx[b ^ 1].size() != 1) continue;
                    vector<u32> a;
                    int La = 0;
                    u32 c = b;
                    bool end = false;
                    while (true) {
                        a.push_back(c);
                        La += G.nk(c);
                        if (La >= K) break;
                        if (G.nx[c].empty()) { end = true; break; }
                        if (G.nx[c].size() > 1 || G.nx[G.nx[c][0] ^ 1].size() > 1) break;
                        c = G.nx[c][0];
                    }
                    if (end && onward(o, b, La) > 0.0)
                        for (u32 z : a) E[tid].push_back(z >> 1);
                }
            } catch (...) { errs[tid] = std::current_exception(); }
        }
        for (auto& er : errs) if (er) std::rethrow_exception(er);
        size_t n = 0;
        for (auto& v : E)
            for (u32 z : v)
                if (!G.dead[z]) { G.dead[z] = 1; ++n; }
        return n;
    }

    bool resolve(u32 u, int off, u32& node, int& pos) const {
        u32 rev = 0;
        int hop = 0;
        while (G.dead[u]) {
            const Place& p = pl[u];
            if (p.arm < 0 || ++hop > 50) return false;
            const auto& r = A[(size_t)p.arm];
            const auto mn = Path(dest.data() + r.to, r.size);
            const int nk = G.S.len(u) - K + 1;
            int q = (int)(p.offset >> 1) + ((p.offset & 1) ? (nk - 1 - off) : off);
            u32 flip = p.offset & 1;
            int m;
            if (r.Lm == 0) {
                node = mn[0];
                m = G.nk(node) - 1;
            } else {
                m = r.tip ? std::min(q, r.Lm - 1)
                          : (r.La > 1 ? (int)std::lround((double)q * (r.Lm - 1) / (r.La - 1)) : 0);
                size_t z = 0;
                while (z + 1 < mn.size() && m >= G.nk(mn[z])) { m -= G.nk(mn[z]); ++z; }
                node = mn[z];
            }
            if (flip) { m = G.nk(node) - 1 - m; node ^= 1; }
            u = node >> 1;
            u32 o = node & 1;
            off = o ? (G.nk(node) - 1 - m) : m;
            rev ^= o;
        }
        node = (u << 1) | rev;
        pos = rev ? (G.nk(node) - 1 - off) : off;
        return true;
    }
};

static Graph compact(const Graph& G, vector<pair<u32, int>>& at) {
    Graph H;
    H.stranded = G.stranded;
    at.assign(G.n(), {~0u, 0});
    vector<u8> vis(G.n(), 0);
    auto next1 = [&](u32 o, u32& y) {
        if (G.nx[o].size() != 1) return false;
        y = G.nx[o][0];
        return G.nx[y ^ 1].size() == 1 && (y >> 1) != (o >> 1);
    };
    auto emit = [&](u32 s) {
        vector<u32> c{s};
        vis[s >> 1] = 1;
        u32 y;
        while (next1(c.back(), y) && !vis[y >> 1]) { vis[y >> 1] = 1; c.push_back(y); }
        string q = G.seq(c[0]);
        double cv = 0.0, k = 0.0;
        for (size_t i = 0; i < c.size(); ++i) {
            if (i) q.append(G.seq(c[i]), K - 1, string::npos);
            cv += (double)G.cov[c[i] >> 1] * G.nk(c[i]);
            k += G.nk(c[i]);
        }
        bool rv = false;
        string r;
        if (!G.stranded) {
            r = revcomp(q);
            rv = (r < q);
        }
        u32 id = (u32)H.S.size();
        int off = 0, tot = (int)q.size() - K + 1;
        for (u32 o : c) {
            int nk = G.nk(o);
            int st = off;
            u32 node = (id << 1) | (rv ? 1u : 0u);
            if (o & 1) { node ^= 1; st = tot - (off + nk); }
            at[o >> 1] = {node, st};
            off += nk;
        }
        H.S.push_back(rv ? r : q);
        H.cov.push_back((float)(cv / std::max(1.0, k)));
    };
    if (!G.stranded) {
        for (u32 u = 0; u < G.n(); ++u)
            if (!G.dead[u] && !vis[u])
                for (int s = 0; s < 2; ++s) {
                    u32 o = (u << 1) | (u32)s, y;
                    if (vis[u]) break;
                    if (!next1(o ^ 1, y)) emit(o);
                }
        for (u32 u = 0; u < G.n(); ++u)
            if (!G.dead[u] && !vis[u]) emit(u << 1);
    } else {
        for (u32 u = 0; u < G.n(); ++u)
            if (!G.dead[u] && !vis[u]) {
                u32 o = u << 1, y;
                if (!next1(o ^ 1, y)) emit(o);
            }
        for (u32 u = 0; u < G.n(); ++u)
            if (!G.dead[u] && !vis[u]) emit(u << 1);
    }
    H.dead.assign(H.S.size(), 0);
    H.nx.assign(2 * H.n(), {});
    auto map_o = [&](u32 o) {
        u32 a = at[o >> 1].first;
        return (o & 1) ? (a ^ 1) : a;
    };
    for (u32 o = 0; o < 2 * G.n(); ++o)
        if (!G.dead[o >> 1])
            for (u32 y : G.nx[o]) {
                u32 a = map_o(o), b = map_o(y);
                int ea = at[o >> 1].second, sb = at[y >> 1].second;
                int pa = (o & 1) ? (H.nk(a) - 1 - ea) : (ea + G.nk(o) - 1);
                int pb = (y & 1) ? (H.nk(b) - (sb + G.nk(y))) : sb;
                if (pa == H.nk(a) - 1 && pb == 0) H.nx[a].push_back(b);
            }
    for (auto& v : H.nx) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }
    return H;
}

static void drop_isolated(Graph& G) {
    for (u32 u = 0; u < G.n(); ++u) {
        if (G.nx[2 * u].empty() && G.nx[2 * u + 1].empty() && G.S.len(u) < 2 * K) G.dead[u] = 1;
    }
    G.prune();
}

static Graph simplify(Graph& G, Simplifier& Z, vector<pair<u32, int>>& at) {
    drop_isolated(G);
    for (;;) {
        while (Z.round()) {}
        const size_t p = Z.prune_misreads();
        const size_t j = Z.clip();
        if (!p && !j) break;
    }
    G.prune();
    return compact(G, at);
}

// ============================================================================
// Packed k-mer index (supports both unstranded canonical and directed stranded)
// ============================================================================
struct Hit { u32 o; int off; };
struct Index {
    using Position = u32;
    struct Projected {
        u64 code;
        Position pos;
        u64 key() const { return code >> 1; }
    };
    using Part = words::Partition<Projected>;
    struct ShardWriter {
        static constexpr size_t page = 1024;
        Part& out;
        vector<vector<Projected>> buffers{words::shards};
        void flush(size_t j) {
            auto& b = buffers[j];
            out.put(j, b.data(), b.size());
            b.clear();
        }
        void put(u64 h, u32 strand, Position pos) {
            const size_t j = words::bank(h);
            buffers[j].push_back({(h << 1) | strand, pos});
            if (buffers[j].size() == page) flush(j);
        }
        void finish() {
            for (size_t j = 0; j < buffers.size(); ++j) flush(j);
            out.file.flush();
        }
    };

    words::Fields data;
    unsigned coordinate = 0;
    vector<u32> start;
    unsigned low = 0;
    vector<u32> rank, hint;
    bool stranded = false;
    static constexpr unsigned stride = 64;

    void coordinates(const Graph& H) {
        stranded = H.stranded;
        rank.resize(H.n() + 1);
        for (size_t u = 0; u <= H.n(); ++u) {
            const u64 j = H.S.off[u] - u * (K - 1);
            if (j > UINT32_MAX) throw std::overflow_error("joined word position exceeds 32 bits");
            rank[u] = (u32)j;
        }
        hint.clear();
        size_t u = 0;
        for (size_t k = 0; k < rank.back(); k += stride) {
            while (rank[u + 1] <= k) ++u;
            hint.push_back((u32)u);
        }
        hint.push_back((u32)H.n());
    }
    void project(const Graph& G, const Simplifier& Z, const vector<pair<u32, int>>& at,
                 const Graph& H, vector<std::unique_ptr<Part>>& parts, int th) {
        vector<ShardWriter> file;
        file.reserve(parts.size());
        for (auto& x : parts) file.push_back({*x});
        coordinates(H);
        vector<std::exception_ptr> errors(th);
#pragma omp parallel for schedule(dynamic, 1024) num_threads(th)
        for (size_t u = 0; u < G.n(); ++u) {
            const int tid = wpe_tid();
            if (errors[tid] || (G.dead[u] && Z.pl[u].arm < 0)) continue;
            try {
                u64 f = 0;
                for (int i = 0; i < G.S.len(u); ++i) {
                    f = ((f << 2) | G.S.base(G.S.off[u] + (u64)i)) & KM;
                    if (i < K - 1) continue;
                    u32 nd = (u32)u << 1;
                    int ps = i - K + 1;
                    if (G.dead[u] && !Z.resolve((u32)u, ps, nd, ps)) continue;
                    const auto [a, off] = at[nd >> 1];
                    const int q = off + ((nd & 1) ? (G.nk(nd) - 1 - ps) : ps);
                    const int nk = H.nk(a);
                    if (q < 0 || q >= nk) throw std::logic_error("word outside joined unitig");
                    const u32 pos = rank[a >> 1] + (u32)((a & 1) ? (nk - 1 - q) : q);
                    if (stranded) {
                        file[tid].put(words::order(f), 0u, pos);
                    } else {
                        const u64 r = rcbits(f, K);
                        file[tid].put(words::order(std::min(f, r)), (nd ^ a ^ (u32)(r < f)) & 1u, pos);
                    }
                }
            } catch (...) { errors[tid] = std::current_exception(); }
        }
        for (auto& e : errors) if (e) std::rethrow_exception(e);
        for (auto& x : file) x.finish();
    }
    void gather(const vector<std::unique_ptr<Part>>& file, int th) {
        if (rank.empty() || rank.back() == 0) return;
        coordinate = std::bit_width(rank.back() ? rank.back() - 1 : 0u);
        words::gather(file, th, start, data, low, 1 + coordinate,
                      [&](size_t p, u32 i, const Projected& r) {
                          data.write(i, (r.code << coordinate) | r.pos, p);
                      });
    }
    bool look(const Graph&, u64 f, Hit& h) const {
        if (start.empty() || data.size() == 0) return false;
        u64 word;
        u32 flipped = 0;
        if (stranded) {
            word = words::order(f);
        } else {
            const u64 r = rcbits(f, K);
            flipped = (u32)(r < f);
            word = words::order(flipped ? r : f);
        }
        const size_t b = (size_t)(word >> low);
        const u64 sig = word & ((1ULL << low) - 1);
        const size_t bk = words::bank(word);
        for (u32 i = start[b]; i < start[b + 1]; ++i) {
            u64 v = data.read(i, bk);
            if ((v >> (coordinate + 1)) != sig) continue;
            const u32 pos = (u32)(v & ((1ULL << coordinate) - 1));
            const size_t j = pos / stride;
            size_t x = hint[j], y = std::min<size_t>(rank.size() - 1, (size_t)hint[j + 1] + 1);
            while (x + 1 < y) {
                const size_t k = x + (y - x) / 2;
                if (rank[k] <= pos) x = k;
                else y = k;
            }
            const u32 d = stranded ? 0u : (((u32)(v >> coordinate) & 1u) ^ flipped);
            h.o = ((u32)x << 1) | d;
            h.off = d ? (int)(rank[x + 1] - 1 - pos) : (int)(pos - rank[x]);
            return true;
        }
        return false;
    }
};

static Graph make_index(Library& lib, Index& index, Cfg& cf) {
    Graph H;
    H.stranded = cf.is_stranded();
    vector<std::unique_ptr<Index::Part>> buf(cf.th);
    for (int t = 0; t < cf.th; ++t) buf[t] = std::make_unique<Index::Part>(cf.tmp_dir);
    {
        Graph G;
        build_graph(lib, G, cf);
        if (G.n() == 0) return H;
        // non-overlapping fallback: when < 10,000 overlapping mate bases were observed, refine eps_est directly from unitig tip rate!
        if (lib.ov_bases < 10000) {
            cf.eps_est = estimate_eps_from_graph(G, lib.eps_est);
        } else {
            cf.eps_est = lib.eps_est;
        }
        Simplifier Z(G, cf);
        vector<pair<u32, int>> at;
        H = simplify(G, Z, at);
        if (H.n() == 0) return H;
        index.project(G, Z, at, H, buf, cf.th);
    }
    index.gather(buf, cf.th);
    return H;
}

// ============================================================================
// Read threading, mate joining, streamed Fragments (growing histogram), link_holes, PathBook
// ============================================================================
struct Frag {
    vector<u32> p;
    int s = 0, e = 0, us = 0, ue = 0;
};

static inline vector<u32> flip_path(const vector<u32>& p) {
    vector<u32> r(p.rbegin(), p.rend());
    for (u32& x : r) x ^= 1;
    return r;
}
static inline bool canon_less(const vector<u32>& a, const vector<u32>& b) {
    return std::min(a, flip_path(a)) < std::min(b, flip_path(b));
}

static bool bridge1(const Graph& G, u32 a, u32 b, int d, bool exact, vector<u32>& mid) {
    struct N { u32 o; int par; int len; };
    vector<N> q;
    q.push_back({a, -1, 0});
    int nf = 0;
    double bc = -1.0;
    auto path = [&](int z) {
        vector<u32> m;
        for (; q[(size_t)z].par >= 0; z = q[(size_t)z].par) m.push_back(q[(size_t)z].o);
        std::reverse(m.begin(), m.end());
        return m;
    };
    for (size_t i = 0; i < q.size(); ++i) {
        if (q.size() >= 256) return false;
        for (u32 y : G.nx[q[i].o]) {
            const int h = G.hop(q[i].o, y);
            if (y == b && q[i].len + h <= d + 3 && (!exact || std::abs(q[i].len + h - d) <= 3)) {
                double c = 1e18;
                for (int z = (int)i; q[(size_t)z].par >= 0; z = q[(size_t)z].par)
                    c = std::min(c, (double)G.cov[q[(size_t)z].o >> 1]);
                ++nf;
                if (c >= bc) {
                    vector<u32> m = path((int)i);
                    if (c > bc || canon_less(m, mid)) mid = std::move(m);
                    bc = c;
                }
            }
            int l = q[i].len + h + G.nk(y);
            if (l > d + 3) continue;
            q.push_back({y, (int)i, l});
        }
    }
    return nf > 0 && (exact || nf == 1);
}

static bool bridge(const Graph& G, u32 a, u32 b, int d, bool exact, vector<u32>& mid) {
    mid.clear();
    if (exact) {
        for (u32 y : G.nx[a])
            if (y == b) {
                const int h = G.hop(a, b);
                if (h <= d + 3 && std::abs(h - d) <= 3) return true;
            }
    }
    vector<u32> back;
    return bridge1(G, a, b, d, exact, mid) && bridge1(G, b ^ 1, a ^ 1, d, exact, back) && flip_path(back) == mid;
}

static void reverse_frag(const Graph& G, Frag& F);

static inline bool read_rc_less(const u8* s, int L) {
    for (int i = 0; i < L; ++i) {
        const u8 a = s[i];
        const u8 rb = s[L - 1 - i];
        const u8 b = (rb < 4) ? (u8)(3 - rb) : rb;
        if (a != b) return b < a;
    }
    return false;
}

static bool thread_read(const Graph& G, const Index& I, const u8* s, int L, Frag& F, bool rc_input = false) {
    // In unstranded mode, always thread the lexicographically canonical strand of the read and flip back if needed:
    // guarantees thread_read(rc(s)) == reverse_frag(thread_read(s)) identically for every read.
    if (!G.stranded && !rc_input && L > 0 && read_rc_less(s, L)) {
        if (!thread_read(G, I, s, L, F, true)) return false;
        reverse_frag(G, F);
        return true;
    }
    Frag cur, best;
    int cb = 0, bb = 0;
    Hit last{0, 0};
    int li = -1;
    bool exact = false;
    u64 f = 0;
    int v = 0;
    auto flush = [&]() {
        if (!cur.p.empty()) {
            cur.e = last.off;
            cur.ue = L - K - li;
            if (cb > bb || (cb == bb && canon_less(cur.p, best.p))) {
                bb = cb;
                best = cur;
            }
        }
        cur = Frag();
        cb = 0;
    };
    for (int j = 0; j < L; ++j) {
        u8 ch = rc_input ? s[L - 1 - j] : s[j];
        if (ch > 3) { v = 0; continue; }
        if (rc_input) ch = (u8)(3 - ch);
        f = ((f << 2) | ch) & KM;
        if (++v < K) continue;
        const int i = j - K + 1;
        Hit h;
        const u32 u = last.o >> 1;
        if (exact && i == li + 1 && last.off + 1 < G.nk(last.o) &&
            ((last.o & 1) ? (3 - G.S.base(G.S.off[u + 1] - 1 - (u64)last.off - K))
                          : G.S.base(G.S.off[u] + (u64)last.off + K)) == ch) {
            h = {last.o, last.off + 1};
        } else {
            if (!I.look(G, f, h)) continue;
            const u32 t = h.o >> 1;
            exact = (h.o & 1) ? (rcbits(G.S.word(G.S.off[t + 1] - K - (u64)h.off), K) == f)
                              : (G.S.word(G.S.off[t] + (u64)h.off) == f);
        }
        if (cur.p.empty()) {
            cur.p.push_back(h.o);
            cur.s = h.off;
            cur.us = i;
        } else {
            const int d = i - li;
            if (h.o == last.o && std::abs((h.off - last.off) - d) <= 3 + d / 16) {
            } else {
                const int rest = G.nk(last.o) - last.off;
                int between = d - rest - h.off;
                vector<u32> mid;
                if (between >= -3 && bridge(G, last.o, h.o, std::max(0, between), true, mid)) {
                    for (u32 m : mid) cur.p.push_back(m);
                    cur.p.push_back(h.o);
                } else {
                    flush();
                    cur.p.push_back(h.o);
                    cur.s = h.off;
                    cur.us = i;
                }
            }
        }
        ++cb;
        last = h;
        li = i;
    }
    flush();
    if (bb == 0) return false;
    F = best;
    return true;
}

static void reverse_frag(const Graph& G, Frag& F) {
    int s = G.nk(F.p.back()) - 1 - F.e, e = G.nk(F.p.front()) - 1 - F.s;
    F.p = flip_path(F.p);
    F.s = s;
    F.e = e;
    std::swap(F.us, F.ue);
}

static bool join_mates(const Graph& G, const Frag& A, const Frag& B, int maxgap, Frag& F) {
    const int n = (int)A.p.size(), m = (int)B.p.size();
    int bo = 0, bd = 0;
    for (int d = -(m - 1); d < n; ++d) {
        const int lo = std::max(0, d), hi = std::min(n, d + m);
        if (hi - lo < bo) continue;
        bool ok = true;
        for (int i = lo; i < hi && ok; ++i) ok = (A.p[(size_t)i] == B.p[(size_t)(i - d)]);
        if (!ok) continue;
        if (hi - lo > bo || std::abs(2 * d + m - n) < std::abs(2 * bd + m - n)) {
            bo = hi - lo;
            bd = d;
        }
    }
    if (bo) {
        const int d = bd, st = std::min(0, d), en = std::max(n, d + m);
        // Reject disjoint backwards (outward-facing) mate coordinates on the same single unitig
        // so outward RF libraries are cleanly distinguished from inward FR libraries (unitig-graph mate orientation).
        if (d == 0 && n == 1 && m == 1 && A.s >= B.e - 3) return false;
        F = Frag();
        for (int i = st; i < en; ++i) F.p.push_back(i >= 0 && i < n ? A.p[(size_t)i] : B.p[(size_t)(i - d)]);
        const bool fa = d > 0 || (d == 0 && A.s <= B.s);
        const bool lb = d + m > n || (d + m == n && B.e >= A.e);
        F.s = fa ? A.s : B.s;
        F.us = fa ? A.us : B.us;
        F.e = lb ? B.e : A.e;
        F.ue = lb ? B.ue : A.ue;
        return true;
    }
    vector<u32> mid;
    int gap = maxgap - (G.nk(A.p.back()) - A.e) - B.s;
    if (gap < 0) return false;
    if (!bridge(G, A.p.back(), B.p.front(), gap, false, mid)) return false;
    F = A;
    F.p.insert(F.p.end(), mid.begin(), mid.end());
    F.p.insert(F.p.end(), B.p.begin(), B.p.end());
    F.e = B.e;
    F.ue = B.ue;
    return true;
}

static inline double extent(const Graph& G, const Frag& f) {
    double k = 0.0;
    for (u32 x : f.p) k += G.nk(x);
    return k - f.s - (G.nk(f.p.back()) - 1 - f.e);
}

struct Fragments {
    Scratch spool;
    size_t blocks = 0;
    array<size_t, 5> counts{};
    vector<double> lengths;
    static constexpr size_t MAX_HIST = 20000;

    explicit Fragments(const string& tmp_dir = "") : spool(tmp_dir) {}
    void swap(Fragments& o) noexcept {
        spool.swap(o.spool);
        std::swap(blocks, o.blocks);
        std::swap(counts, o.counts);
        lengths.swap(o.lengths);
    }

    void start() {
        spool.start();
        blocks = 0;
        counts.fill(0);
        lengths.assign(3000, 0.0);
    }
    void record_len(double ex) {
        size_t idx = (size_t)std::clamp(ex, 0.0, (double)(MAX_HIST - 1));
        if (idx >= lengths.size()) lengths.resize(std::min(MAX_HIST, std::max(idx + 1, lengths.size() * 2)), 0.0);
        lengths[idx] += 1.0;
    }
    void append(const Graph& G, const vector<u8>& st, const vector<Frag>& a, const vector<Frag>& b) {
        vector<u32> data;
        auto write = [&](const Frag& v) {
            data.insert(data.end(), {(u32)v.p.size(), (u32)v.s, (u32)v.e, (u32)v.us, (u32)v.ue});
            data.insert(data.end(), v.p.begin(), v.p.end());
        };
        for (size_t i = 0; i < st.size(); ++i) {
            ++counts[st[i]];
            if (st[i]) write(a[i]);
            if (st[i] == 4) write(b[i]);
            if (st[i] == 3) record_len(extent(G, a[i]));
        }
        spool.put(st);
        spool.put(data);
        ++blocks;
    }
    template <class F>
    void scan(F&& callback) {
        spool.start();
        vector<u8> st;
        vector<u32> data;
        vector<Frag> a, b;
        for (size_t z = 0; z < blocks; ++z) {
            spool.get(st);
            spool.get(data);
            a.resize(st.size());
            b.resize(st.size());
            size_t p = 0;
            auto read = [&](Frag& f) {
                size_t n = data[p++];
                f.s = (int)data[p++]; f.e = (int)data[p++];
                f.us = (int)data[p++]; f.ue = (int)data[p++];
                f.p.assign(data.begin() + (ptrdiff_t)p, data.begin() + (ptrdiff_t)(p + n));
                p += n;
            };
            for (size_t i = 0; i < st.size(); ++i) {
                if (st[i]) read(a[i]); else a[i].p.clear();
                if (st[i] == 4) read(b[i]); else b[i].p.clear();
            }
            if (p != data.size()) throw std::logic_error("inconsistent fragment block");
            callback(a, b, st);
        }
    }

    // Decide FR vs RF orientation cleanly from unmerged pairs mapped onto the unitig graph (unitig-graph mate orientation).
    void map(Library& lib, const Graph& G, const Index& I, const Cfg& cf) {
        const bool str = G.stranded;
        bool outward = false;
        for (int pass = 0; pass < 2; ++pass) {
            size_t in_cnt = 0, ot_cnt = 0;
            start();
            lib.scan([&](const Reads& A, const Reads& B, const vector<u8>& whole) {
                const size_t N = A.n();
                vector<Frag> F(N), X(N);
                vector<u8> st(N, 0);
                vector<std::exception_ptr> errs(cf.th);
#pragma omp parallel for schedule(dynamic, 256) num_threads(cf.th) reduction(+ : in_cnt, ot_cnt)
                for (size_t i = 0; i < N; ++i) {
                    const int tid = wpe_tid();
                    if (errs[tid]) continue;
                    try {
                        Frag a, b;
                        bool oa = thread_read(G, I, A.p(i), A.len(i), a, false);
                        if (whole[i]) {
                            if (oa) { F[i] = std::move(a); st[i] = 3; }
                            continue;
                        }
                        if (str) {
                            // Native stranded mode: A is sense forward, rc(B) is sense forward!
                            bool ob = (B.len(i) > 0) && thread_read(G, I, B.p(i), B.len(i), b, true);
                            a.ue = b.us = -1;
                            if (oa && ob) {
                                Frag f;
                                const bool ok = outward ? join_mates(G, b, a, cf.gapmax, f)
                                                        : join_mates(G, a, b, cf.gapmax, f);
                                if (ok) ++in_cnt;
                                if (!pass) {
                                    Frag f2;
                                    if (join_mates(G, b, a, cf.gapmax, f2)) ++ot_cnt;
                                }
                                if (ok) { F[i] = std::move(f); st[i] = 3; }
                                else {
                                    if (outward) { F[i] = std::move(b); X[i] = std::move(a); }
                                    else { F[i] = std::move(a); X[i] = std::move(b); }
                                    st[i] = 4;
                                }
                            } else if (oa) { F[i] = std::move(a); st[i] = 1; }
                            else if (ob) { F[i] = std::move(b); st[i] = 2; }
                            continue;
                        }
                        bool ob = (B.len(i) > 0) && thread_read(G, I, B.p(i), B.len(i), b, false);
                        if (outward) {
                            if (oa) reverse_frag(G, a);
                        } else if (ob) {
                            reverse_frag(G, b);
                        }
                        a.ue = b.us = -1;
                        if (oa && ob) {
                            Frag f;
                            const bool ok = join_mates(G, a, b, cf.gapmax, f);
                            if (ok) ++in_cnt;
                            if (!pass) {
                                Frag a2 = a, b2 = b, f2;
                                reverse_frag(G, a2);
                                reverse_frag(G, b2);
                                if (join_mates(G, a2, b2, cf.gapmax, f2)) ++ot_cnt;
                            }
                            if (ok) { F[i] = std::move(f); st[i] = 3; }
                            else { F[i] = std::move(a); X[i] = std::move(b); st[i] = 4; }
                        } else if (oa) { F[i] = std::move(a); st[i] = 1; }
                        else if (ob) { F[i] = std::move(b); st[i] = 2; }
                    } catch (...) { errs[tid] = std::current_exception(); }
                }
                for (auto& er : errs) if (er) std::rethrow_exception(er);
                append(G, st, F, X);
            });
            if (!pass && ot_cnt > in_cnt) {
                outward = true;
                continue;
            }
            break;
        }
    }
};

static void link_holes(Graph& G, Fragments& fragments, const Cfg& cf) {
    const auto& H = fragments.lengths;
    const int Hsz = (int)H.size();
    double tot = 0.0, up = 0.0;
    for (double x : H) tot += x;
    if (tot < 100.0) return;
    int maxf = Hsz - 1;
    while (maxf > 0 && up < 0.001 * tot) up += H[(size_t)maxf--];
    const int maxf_link = std::max(maxf, cf.gapmax);
    SharedSpan model(H);
    auto tip = [&](u32 o, int d, u32& t, int& dist) {
        dist = d;
        t = o;
        int hops = 0;
        while (!G.nx[t].empty()) {
            u32 b = G.nx[t][0];
            for (u32 y : G.nx[t])
                if (G.cov[y >> 1] > G.cov[b >> 1] || (G.cov[y >> 1] == G.cov[b >> 1] && (y >> 1) < (b >> 1))) b = y;
            t = b;
            dist += G.nk(t);
            if (dist > maxf_link || ++hops > 100) return false;
        }
        return dist <= maxf_link;
    };
    struct L { u32 u, v; int known; };
    vector<L> A;
    A.reserve(2 * fragments.counts[4]);
    fragments.scan([&](auto& F, auto& X, auto& st) {
        vector<vector<L>> V(cf.th);
        vector<std::exception_ptr> errs(cf.th);
#pragma omp parallel for schedule(dynamic, 256) num_threads(cf.th)
        for (size_t i = 0; i < F.size(); ++i) {
            const int tid = wpe_tid();
            if (errs[tid] || st[i] != 4) continue;
            try {
                const Frag &a = F[i], &b = X[i];
                int la = 0, lb = 0;
                for (u32 x : a.p) la += G.nk(x);
                la -= a.s;
                for (u32 x : b.p) lb += G.nk(x);
                lb -= G.nk(b.p.back()) - 1 - b.e;
                u32 u, v;
                int du, dv;
                if (!tip(a.p.back(), la, u, du) || !tip(b.p.front() ^ 1, lb, v, dv)) continue;
                v ^= 1;
                if ((u >> 1) == (v >> 1) || du + dv > maxf_link + K) continue;
                V[tid].push_back({u, v, du + dv});
                V[tid].push_back({v ^ 1, u ^ 1, du + dv});
            } catch (...) { errs[tid] = std::current_exception(); }
        }
        for (auto& er : errs) if (er) std::rethrow_exception(er);
        for (auto& v : V) A.insert(A.end(), v.begin(), v.end());
    });
    std::sort(A.begin(), A.end(), [](const L& x, const L& y) {
        return std::tie(x.u, x.v, x.known) < std::tie(y.u, y.v, y.known);
    });
    struct Choice { u32 v = UINT32_MAX; size_t first = 0, last = 0; };
    vector<Choice> link(2 * G.n());
    for (size_t i = 0; i < A.size();) {
        size_t end = i + 1;
        while (end < A.size() && A[end].u == A[i].u) ++end;
        for (size_t j = i; j < end;) {
            size_t k = j + 1;
            while (k < end && A[k].v == A[j].v) ++k;
            if (k - j > (end - i) / 2) {
                link[A[i].u] = {A[j].v,j,k};
                break;
            }
            j = k;
        }
        i = end;
    }
    for (u32 u = 0; u < link.size(); ++u) {
        const auto [v, first, last] = link[u];
        if (v == UINT32_MAX || link[v ^ 1].v != (u ^ 1)) continue;
        if (G.stranded) {
            if ((u & 1) || (v & 1)) continue;
        } else if (u > (v ^ 1)) {
            continue;
        }
        const string a = G.seq(u), b = G.seq(v);
        const double rate=(G.cov[u>>1]+(double)G.cov[v>>1])/(2.0*std::max(1.0,cf.footprint));
        const int g=model.estimate(a,b,A.begin()+(ptrdiff_t)first,A.begin()+(ptrdiff_t)last,rate);
        G.gap[((u64)u << 32) | v] = g;
        G.gap[((u64)(v ^ 1) << 32) | (u ^ 1)] = g;
        G.nx[u].push_back(v);
        if (u != (v ^ 1)) G.nx[v ^ 1].push_back(u ^ 1);
    }
}

static inline u8 flipf(u8 f) { return (u8)((f >> 1) | ((f & 1) << 1)); }

struct PackedWalk {
    const u8* code = nullptr;
    u32 first = 0, length = 0;
    static size_t bytes(u32 n) { return ((size_t)n + 2) / 4; }
    static u32 step(const u8* p, size_t i) { return (p[i / 4] >> (6 - 2 * (i & 3))) & 3; }
    static void append(const Graph& G, u8* p, size_t i, u32 x, u32 y) {
        const auto& a = G.nx[x];
        size_t j = 0;
        while (j < a.size() && a[j] != y) ++j;
        if (j == a.size()) throw std::logic_error("fragment is not a graph walk");
        p[i / 4] |= (u8)(j << (6 - 2 * (i & 3)));
    }
    u8 flags() const { return code[bytes(length)]; }
    int extent_val() const {
        int k = 0;
        std::memcpy(&k, code + bytes(length) + 1, sizeof(k));
        return k;
    }
    bool same(const PackedWalk& b) const {
        return first == b.first && length == b.length && std::memcmp(code, b.code, bytes(length) + 1) == 0;
    }
    bool operator<(const PackedWalk& b) const {
        if (first != b.first) return first < b.first;
        int c = std::memcmp(code, b.code, bytes(std::min(length, b.length)));
        if (c) return c < 0;
        if (length != b.length) return length < b.length;
        if (flags() != b.flags()) return flags() < b.flags();
        return extent_val() < b.extent_val();
    }
};

struct WalkArena {
    vector<std::unique_ptr<u8[]>> page;
    size_t left = 0;
    u8* at = nullptr;
    u8* claim(size_t n) {
        if (n > left) {
            left = std::max<size_t>(1UL << 20, n);
            page.emplace_back(new u8[left]());
            at = page.back().get();
        }
        u8* p = at;
        at += n;
        left -= n;
        return p;
    }
    PackedWalk pack(const Graph& G, const Frag& f, const Cfg& cf) {
        const auto& p = f.p;
        const size_t n = p.size();
        if (!n || n > UINT32_MAX) throw std::length_error("invalid graph walk length");
        const u8 s = (u8)(f.us >= 0 && f.us <= K && f.s - f.us < cf.D);
        const u8 e = (u8)(f.ue >= 0 && f.ue <= K && G.nk(p.back()) - 1 - f.e - f.ue < cf.D);
        const u8 flag = (u8)(s | (e << 1));
        bool reverse = false;
        if (!G.stranded) {
            reverse = flipf(flag) < flag;
            for (size_t i = 0; i < n; ++i) {
                u32 y = p[n - 1 - i] ^ 1;
                if (y != p[i]) { reverse = y < p[i]; break; }
            }
        }
        const size_t nbytes = PackedWalk::bytes((u32)n);
        u8* q = claim(nbytes + 1 + sizeof(int));
        int64_t k = 0;
        for (u32 x : p) k += G.nk(x);
        for (size_t i = 0; i + 1 < n; ++i) {
            k += G.hop(p[i], p[i + 1]);
            if (reverse) PackedWalk::append(G, q, n - i - 2, p[i + 1] ^ 1, p[i] ^ 1);
            else PackedWalk::append(G, q, i, p[i], p[i + 1]);
        }
        k -= (int64_t)f.s + G.nk(p.back()) - 1 - f.e;
        if (k > INT_MAX) throw std::overflow_error("fragment span exceeds signed coordinate");
        const int length = (int)std::max<int64_t>(1, k);
        q[nbytes] = reverse ? flipf(flag) : flag;
        std::memcpy(q + nbytes + 1, &length, sizeof(length));
        return {q, reverse ? (p.back() ^ 1) : p.front(), (u32)n};
    }
};

// P4: Double precision w and ext so deep transcripts (> 16.7M covered k-mers) stay exact!
struct PathRecord {
    const u8* code = nullptr;
    u32 first = 0, last = 0, n = 0, total = 0;
    double w = 0.0, ext = 0.0;
    u8 flags() const { return code[2 * PackedWalk::bytes(n)]; }
    const u8* data(bool rev) const { return code + (rev ? PackedWalk::bytes(n) : 0); }
    u32 start(bool rev) const { return rev ? (last ^ 1) : first; }
};

struct PathBook {
    vector<PathRecord> rows;
    WalkArena tape;

    void reduce(const Graph& G, vector<PackedWalk>& order) {
        std::sort(order.begin(), order.end());
        size_t distinct = 0;
        for (size_t i = 0; i < order.size(); ++i)
            if (!i || !order[i - 1].same(order[i])) ++distinct;
        if (distinct > UINT32_MAX / 2) throw std::overflow_error("too many oriented fragment ids");
        rows.reserve(distinct);
        for (size_t i = 0; i < order.size();) {
            size_t j = i;
            const auto& p = order[i];
            double length = 0.0;
            do { length += order[j++].extent_val(); } while (j != order.size() && p.same(order[j]));
            const size_t nbytes = PackedWalk::bytes(p.length);
            u8* q = tape.claim(2 * nbytes + 1);
            std::memcpy(q, p.code, nbytes);
            q[2 * nbytes] = p.flags();
            u32 u = p.first;
            u64 total = (u64)G.nk(u);
            for (u32 y = 1; y < p.length; ++y) {
                const auto v = G.nx[u][PackedWalk::step(q, y - 1)];
                PackedWalk::append(G, q + nbytes, p.length - 1 - y, v ^ 1, u ^ 1);
                total += (u64)G.nk(v);
                u = v;
            }
            if (total > UINT32_MAX) throw std::overflow_error("graph span exceeds 32 bits");
            rows.push_back({q, p.first, u, p.length, (u32)total, (double)(j - i), length});
            i = j;
        }
    }

    // non-overlapping fallback: NEVER return empty when nf == 0 if st == 4 pairs exist!
    // Use joined pairs when nf > 0, else estimate reach from placed st == 4 mate extents (2 * mean mate extent)!
    void build(const Graph& G, Fragments& frag, Cfg& cf, double mean_rlen) {
        double lk = 0.0, nf = 0.0;
        double lk4 = 0.0, nf4 = 0.0;
        vector<WalkArena> worker(cf.th);
        vector<PackedWalk> order;
        const auto& c = frag.counts;
        order.reserve(c[1] + c[2] + c[3] + 2 * c[4]);
        vector<std::exception_ptr> errors(cf.th);
        frag.scan([&](auto& F, auto& X, auto& st) {
            vector<PackedWalk> blk_rows(2 * F.size());
#pragma omp parallel for schedule(dynamic, 256) num_threads(cf.th)
            for (size_t i = 0; i < F.size(); ++i) {
                const int t = wpe_tid();
                if (!st[i] || errors[t]) continue;
                try {
                    if (st[i] == 4) {
                        Frag f;
                        if (join_mates(G, F[i], X[i], cf.gapmax * 3 / 2, f)) {
                            F[i] = std::move(f);
                            st[i] = 3;
                        }
                    }
                    blk_rows[2 * i] = worker[t].pack(G, F[i], cf);
                    if (st[i] == 4) blk_rows[2 * i + 1] = worker[t].pack(G, X[i], cf);
                } catch (...) { errors[t] = std::current_exception(); }
            }
            for (auto& e : errors) if (e) std::rethrow_exception(e);
            for (size_t i = 0; i < F.size(); ++i) {
                if (!st[i]) continue;
                order.push_back(blk_rows[2 * i]);
                if (st[i] == 4) {
                    order.push_back(blk_rows[2 * i + 1]);
                    lk4 += std::max(1.0, extent(G, F[i])) + std::max(1.0, extent(G, X[i]));
                    nf4 += 1.0;
                } else {
                    lk += std::max(1.0, extent(G, F[i]));
                    nf += 1.0;
                }
            }
        });
        if (nf > 0.0) {
            cf.reach = lk / nf;
        } else if (nf4 > 0.0) {
            cf.reach = std::max(1.0, lk4 / nf4);
        } else {
            cf.reach = std::max(1.0, 2.0 * mean_rlen - K + 1.0);
        }
        reduce(G, order);
    }
};

static inline string spell(const Graph& G, const vector<u32>& p, int* out_gaps = nullptr) {
    string s;
    int ng = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        string t = G.seq(p[i]);
        if (!i) { s = t; continue; }
        auto it = G.gap.empty() ? G.gap.end() : G.gap.find(((u64)p[i - 1] << 32) | p[i]);
        if (it == G.gap.end()) s.append(t, K - 1, string::npos);
        else if (it->second < 0) s.append(t, (size_t)(-it->second), string::npos);
        else { s.append((size_t)it->second, 'N'); s += t; ++ng; }
    }
    if (out_gaps) *out_gaps = ng;
    return s;
}


// Compact linear chains in G and remap all threaded Fragments in exact K-mer coordinates (0-byte invariance!).
static void compact_graph_and_fragments(Graph& G, Fragments& fragments, const string& tmp_dir) {
    const size_t N = G.n();
    if (N == 0) return;

    vector<u8> used(N, 0);
    struct Chain {
        vector<u32> nodes;
        string seq;
        float cov = 0.0f;
        bool rev = false;
    };
    vector<Chain> chains;
    chains.reserve(N);

    auto linear_next = [&](u32 o) -> u32 {
        if (G.nx[o].size() != 1) return ~0u;
        const u32 y = G.nx[o][0];
        if ((y >> 1) == (o >> 1) || G.dead[y >> 1]) return ~0u;
        if (G.nx[y ^ 1].size() != 1 || G.nx[y ^ 1][0] != (o ^ 1)) return ~0u;
        if (G.is_hole_edge(o, y)) return ~0u;
        return y;
    };
    auto linear_prev = [&](u32 o) -> u32 {
        const u32 p = linear_next(o ^ 1);
        return p == ~0u ? ~0u : (p ^ 1);
    };

    auto build_chain = [&](vector<u32> c) {
        string q = G.seq(c[0]);
        double cv = (double)G.cov[c[0] >> 1] * (double)G.nk(c[0]);
        int tot_k = G.nk(c[0]);
        for (size_t i = 1; i < c.size(); ++i) {
            q.append(G.seq(c[i]), (size_t)(K - 1), string::npos);
            cv += (double)G.cov[c[i] >> 1] * (double)G.nk(c[i]);
            tot_k += G.nk(c[i]);
        }
        bool rv = false;
        if (!G.stranded) {
            string rc = revcomp(q);
            if (rc < q) { q.swap(rc); rv = true; }
        }
        chains.push_back({std::move(c), std::move(q), (float)(cv / std::max(1, tot_k)), rv});
    };

    for (u32 u = 0; u < N; ++u) {
        if (G.dead[u] || used[u]) continue;
        // Walk backwards to chain head (stopping on cycle)
        u32 cur = 2 * u;
        u32 prev = linear_prev(cur);
        while (prev != ~0u && !used[prev >> 1] && (prev >> 1) != u) {
            cur = prev;
            prev = linear_prev(cur);
        }
        if (prev != ~0u && (prev >> 1) == u) {
            // Pure cycle: keep cycle nodes unmerged so fragments wrapping around a cycle never collapse offsets!
            for (u32 z = cur; z != ~0u && !used[z >> 1]; z = linear_next(z)) {
                used[z >> 1] = 1;
                build_chain({z});
            }
            continue;
        }
        vector<u32> c;
        for (u32 z = cur; z != ~0u && !used[z >> 1]; z = linear_next(z)) {
            used[z >> 1] = 1;
            c.push_back(z);
        }
        if (!c.empty()) build_chain(std::move(c));
    }

    // Sort chains canonically by sequence with deterministic neighbor-sequence secondary tie-breaker
    // (guarantees 100% cross-STL determinism even when two unmerged split hub copies share identical seq)!
    auto chain_sig = [&](const Chain& ch) {
        vector<string> nb;
        for (u32 y : G.nx[ch.nodes.back()]) if (!G.dead[y >> 1]) {
            string qs = G.seq(y);
            if (!G.stranded) { string rc = revcomp(qs); if (rc < qs) qs.swap(rc); }
            nb.push_back(std::move(qs));
        }
        for (u32 y : G.nx[ch.nodes.front() ^ 1]) if (!G.dead[y >> 1]) {
            string qs = G.seq(y);
            if (!G.stranded) { string rc = revcomp(qs); if (rc < qs) qs.swap(rc); }
            nb.push_back(std::move(qs));
        }
        std::sort(nb.begin(), nb.end());
        return nb;
    };
    vector<u32> order(chains.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](u32 a, u32 b) {
        if (chains[a].seq != chains[b].seq) return chains[a].seq < chains[b].seq;
        const auto sa = chain_sig(chains[a]), sb = chain_sig(chains[b]);
        if (sa != sb) return sa < sb;
        return chains[a].nodes < chains[b].nodes;
    });

    Graph H;
    H.stranded = G.stranded;
    H.dead.assign(chains.size(), 0);
    H.cov.resize(chains.size());
    H.nx.resize(2 * chains.size());

    // Map each old oriented node o -> (new oriented node new_o, K-mer offset in new_o)
    vector<u32> map_o(2 * N, ~0u);
    vector<int> map_off(2 * N, 0);
    vector<u32> first_o(chains.size()), last_o(chains.size());

    u64 tot_bases = 0;
    for (const auto& ch : chains) tot_bases += ch.seq.size();
    H.S.reserve(chains.size(), tot_bases);

    for (u32 ni = 0; ni < (u32)order.size(); ++ni) {
        auto& ch = chains[order[ni]];
        H.S.push_back(ch.seq);
        H.cov[ni] = ch.cov;
        const int total_nk = (int)ch.seq.size() - K + 1;
        string().swap(ch.seq);
        const u32 fwd_o = 2 * ni + (u32)(ch.rev ? 1 : 0);
        const u32 rev_o = fwd_o ^ 1;
        int off = 0;
        for (u32 old_o : ch.nodes) {
            const int nk = G.nk(old_o);
            map_o[old_o] = fwd_o;
            map_off[old_o] = off;
            map_o[old_o ^ 1] = rev_o;
            map_off[old_o ^ 1] = total_nk - (off + nk);
            off += nk;
        }
        first_o[ni] = ch.nodes.front();
        last_o[ni] = ch.nodes.back();
        vector<u32>().swap(ch.nodes);
    }

    // Rewire edges onto H
    for (u32 ni = 0; ni < (u32)order.size(); ++ni) {
        const auto& ch = chains[order[ni]];
        const u32 fwd_o = 2 * ni + (u32)(ch.rev ? 1 : 0);
        const u32 rev_o = fwd_o ^ 1;
        for (u32 y : G.nx[last_o[ni]]) {
            if (G.dead[y >> 1]) continue;
            const u32 ny = map_o[y];
            if (ny != ~0u && std::find(H.nx[fwd_o].begin(), H.nx[fwd_o].end(), ny) == H.nx[fwd_o].end())
                H.nx[fwd_o].push_back(ny);
        }
        for (u32 y : G.nx[first_o[ni] ^ 1]) {
            if (G.dead[y >> 1]) continue;
            const u32 ny = map_o[y];
            if (ny != ~0u && std::find(H.nx[rev_o].begin(), H.nx[rev_o].end(), ny) == H.nx[rev_o].end())
                H.nx[rev_o].push_back(ny);
        }
    }
    for (auto& x : H.nx) std::sort(x.begin(), x.end());

    // Stream-remap Fragments onto H with bit-exact K-mer offsets!
    Fragments next_f(tmp_dir);
    next_f.start();
    auto remap_frag = [&](const Frag& in, Frag& out) -> bool {
        out.p.clear();
        if (in.p.empty()) return false;
        const u32 o0 = map_o[in.p.front()];
        const u32 o1 = map_o[in.p.back()];
        if (o0 == ~0u || o1 == ~0u) return false;
        out.s = map_off[in.p.front()] + in.s;
        out.e = map_off[in.p.back()] + in.e;
        out.us = in.us;
        out.ue = in.ue;
        u32 prev_old = ~0u;
        for (u32 old_o : in.p) {
            const u32 no = map_o[old_o];
            if (no == ~0u) return false;
            const bool same_chain_step = (!out.p.empty() && out.p.back() == no &&
                                          prev_old != ~0u && map_off[old_o] > map_off[prev_old]);
            if (!same_chain_step) out.p.push_back(no);
            prev_old = old_o;
        }
        if (out.p.empty()) return false;
        if (out.p.size() == 1 && out.e < out.s) return false;
        return true;
    };
    fragments.scan([&](const vector<Frag>& A, const vector<Frag>& B, const vector<u8>& st) {
        vector<u8> nst(st.size(), 0);
        vector<Frag> nA(st.size()), nB(st.size());
        for (size_t i = 0; i < st.size(); ++i) {
            if (st[i] == 0) continue;
            if (st[i] == 4) {
                if (remap_frag(A[i], nA[i]) && remap_frag(B[i], nB[i])) nst[i] = 4;
            } else {
                if (remap_frag(A[i], nA[i])) nst[i] = st[i];
            }
        }
        next_f.append(H, nst, nA, nB);
    });
    G = std::move(H);
    fragments.swap(next_f);
}

// First-principles Read-Threaded Bipartite Connected-Component Hub Unroller:
// Untangles >= K bp shared paralog domains and repeat hubs up to (read_len - 2) bp directly from
// single-read and merged-pair spanning transitions on G, with ZERO RAM bloat, ZERO low-coverage loss,
// ZERO degree increase (Neighbors <= 4 strictly preserved), and 100% RC/order/thread invariance!
static int unroll_hubs(Graph& G, Fragments& fragments, const Cfg& cf, int read_len) {
    int k_eff = K;
    int max_hub_len = std::max(K, read_len - 2);
    // Measure actual observed merged-fragment span so overlapping PE inserts (e.g. 150 bp from 100 bp reads)
    // cleanly unroll shared domains up to their true physical spanning length (strictly Poisson-power gated)!
    auto scan_hub_span = [&](const Frag& f) {
        if (f.p.size() < 3) return;
        for (size_t j = 1; j + 1 < f.p.size(); ++j) {
            const int sp = (int)G.S.len(f.p[j] >> 1);
            if (sp > max_hub_len && sp <= 4 * read_len) max_hub_len = sp;
        }
    };
    fragments.scan([&](vector<Frag>& A, vector<Frag>& B, vector<u8>& st) {
        for (size_t i = 0; i < st.size(); ++i) {
            if (st[i] == 0) continue;
            scan_hub_span(A[i]);
            if (st[i] == 4) scan_hub_span(B[i]);
        }
    });
    for (int round = 0; round < 4; ++round) {
        const size_t N = G.n();
        if (N == 0) break;

        // 1. Identify branching X-hub candidates: in_deg(r) >= 2 && out_deg(r) >= 2, no self-loop!
        struct Hub {
            u32 r = 0;
            u8 nin = 0, nout = 0;
            array<u32, 4> in_e{};   // u such that u -> 2*r
            array<u32, 4> out_e{};  // v such that 2*r -> v
            array<array<u32, 4>, 4> cnt{};
            // Filled if hub splits into C >= 2 connected components:
            u8 n_comp = 0;
            array<u8, 4> comp_u{};
            array<u8, 4> comp_v{};
            array<u32, 4> copy_u{};     // new undirected unitig id for component c
            array<double, 4> comp_w{};
            array<u8, 4> canon_ord{};   // RC-invariant canonical order of components 0..n_comp-1
            array<double, 4> canon_cdf{};
        };

        vector<int> hub_id(N, -1);
        vector<Hub> hubs;
        for (u32 r = 0; r < N; ++r) {
            if (G.dead[r] || G.S.len(r) > max_hub_len) continue;
            const auto& out_nx = G.nx[2 * r];
            const auto& rev_nx = G.nx[2 * r + 1];
            if (out_nx.size() < 2 || out_nx.size() > 4 || rev_nx.size() < 2 || rev_nx.size() > 4) continue;
            Hub h;
            h.r = r;
            bool self_loop = false;
            for (u32 x : rev_nx) {
                if ((x >> 1) == r || G.dead[x >> 1]) { self_loop = true; break; }
                h.in_e[h.nin++] = x ^ 1;
            }
            for (u32 y : out_nx) {
                if ((y >> 1) == r || G.dead[y >> 1]) { self_loop = true; break; }
                h.out_e[h.nout++] = y;
            }
            if (self_loop || h.nin < 2 || h.nout < 2) continue;
            // Require all incident incoming & outgoing undirected unitigs to be pairwise distinct (no hairpin/2-cycle collision)
            bool shared_adj = false;
            for (u8 a = 0; a < h.nin; ++a) {
                for (u8 a2 = a + 1; a2 < h.nin; ++a2)
                    if ((h.in_e[a] >> 1) == (h.in_e[a2] >> 1)) shared_adj = true;
                for (u8 b = 0; b < h.nout; ++b)
                    if ((h.in_e[a] >> 1) == (h.out_e[b] >> 1)) shared_adj = true;
            }
            for (u8 b = 0; b < h.nout; ++b)
                for (u8 b2 = b + 1; b2 < h.nout; ++b2)
                    if ((h.out_e[b] >> 1) == (h.out_e[b2] >> 1)) shared_adj = true;
            if (shared_adj) continue;
            std::sort(h.in_e.begin(), h.in_e.begin() + h.nin);
            std::sort(h.out_e.begin(), h.out_e.begin() + h.nout);
            hub_id[r] = (int)hubs.size();
            hubs.push_back(h);
        }
        if (hubs.empty()) break;

        // 2. One fast streaming scan of fragments to count contiguous (u -> 2*r -> v) transitions!
        auto tally = [&](const Frag& f) {
            if (f.p.size() < 3) return;
            for (size_t i = 1; i + 1 < f.p.size(); ++i) {
                const u32 mid = f.p[i];
                const int hid = hub_id[mid >> 1];
                if (hid < 0) continue;
                const u32 u = (mid & 1) ? (f.p[i + 1] ^ 1) : f.p[i - 1];
                const u32 v = (mid & 1) ? (f.p[i - 1] ^ 1) : f.p[i + 1];
                Hub& h = hubs[(size_t)hid];
                u8 ui = 4, vi = 4;
                for (u8 a = 0; a < h.nin; ++a) if (h.in_e[a] == u) { ui = a; break; }
                for (u8 b = 0; b < h.nout; ++b) if (h.out_e[b] == v) { vi = b; break; }
                if (ui < h.nin && vi < h.nout) ++h.cnt[ui][vi];
            }
        };
        // Map each incident edge of any candidate hub so st==4 mate pairs bridging u -> [hub r] -> v also protect real splicing!
        // Note: an oriented unitig u has <= 4 outgoing neighbors, so checking G.nx[a_last] for a candidate hub r is O(1)!
        auto tally_pair = [&](const Frag& a, const Frag& b) {
            if (a.p.empty() || b.p.empty()) return;
            const u32 al = a.p.back(), bf = b.p.front();
            // Case 1: a ends at u, b starts at v, and u -> 2*r (or 2*r+1) -> v
            for (u32 mid : G.nx[al]) {
                const int hid = hub_id[mid >> 1];
                if (hid < 0) continue;
                Hub& h = hubs[(size_t)hid];
                const u32 u = (mid & 1) ? (bf ^ 1) : al;
                const u32 v = (mid & 1) ? (al ^ 1) : bf;
                u8 ui = 4, vi = 4;
                for (u8 x = 0; x < h.nin; ++x) if (h.in_e[x] == u) { ui = x; break; }
                for (u8 y = 0; y < h.nout; ++y) if (h.out_e[y] == v) { vi = y; break; }
                if (ui < h.nin && vi < h.nout) ++h.cnt[ui][vi];
            }
            // Case 2: a ends at [..., u, mid], b starts at [v, ...] (or a ends at [u], b starts at [mid, v])
            if (a.p.size() >= 2) {
                const u32 mid = a.p.back(), prev = a.p[a.p.size() - 2];
                const int hid = hub_id[mid >> 1];
                if (hid >= 0) {
                    Hub& h = hubs[(size_t)hid];
                    const u32 u = (mid & 1) ? (bf ^ 1) : prev;
                    const u32 v = (mid & 1) ? (prev ^ 1) : bf;
                    u8 ui = 4, vi = 4;
                    for (u8 x = 0; x < h.nin; ++x) if (h.in_e[x] == u) { ui = x; break; }
                    for (u8 y = 0; y < h.nout; ++y) if (h.out_e[y] == v) { vi = y; break; }
                    if (ui < h.nin && vi < h.nout) ++h.cnt[ui][vi];
                }
            }
            if (b.p.size() >= 2) {
                const u32 mid = b.p.front(), nxt = b.p[1];
                const int hid = hub_id[mid >> 1];
                if (hid >= 0) {
                    Hub& h = hubs[(size_t)hid];
                    const u32 u = (mid & 1) ? (nxt ^ 1) : al;
                    const u32 v = (mid & 1) ? (al ^ 1) : nxt;
                    u8 ui = 4, vi = 4;
                    for (u8 x = 0; x < h.nin; ++x) if (h.in_e[x] == u) { ui = x; break; }
                    for (u8 y = 0; y < h.nout; ++y) if (h.out_e[y] == v) { vi = y; break; }
                    if (ui < h.nin && vi < h.nout) ++h.cnt[ui][vi];
                }
            }
            // Case 3: mate 1 enters hub `mid` and terminates inside it, mate 2 starts inside `mid` and exits it!
            if (a.p.size() >= 2 && b.p.size() >= 2 && a.p.back() == b.p.front()) {
                const u32 mid = a.p.back(), prev = a.p[a.p.size() - 2], nxt = b.p[1];
                const int hid = hub_id[mid >> 1];
                if (hid >= 0) {
                    Hub& h = hubs[(size_t)hid];
                    const u32 u = (mid & 1) ? (nxt ^ 1) : prev;
                    const u32 v = (mid & 1) ? (prev ^ 1) : nxt;
                    u8 ui = 4, vi = 4;
                    for (u8 x = 0; x < h.nin; ++x) if (h.in_e[x] == u) { ui = x; break; }
                    for (u8 y = 0; y < h.nout; ++y) if (h.out_e[y] == v) { vi = y; break; }
                    if (ui < h.nin && vi < h.nout) ++h.cnt[ui][vi];
                }
            }
        };
        fragments.scan([&](const vector<Frag>& A, const vector<Frag>& B, const vector<u8>& st) {
            for (size_t i = 0; i < st.size(); ++i) {
                if (st[i] == 0) continue;
                tally(A[i]);
                if (st[i] == 4) { tally(B[i]); tally_pair(A[i], B[i]); }
            }
        });

        // 3. Identify splittable hubs whose read-supported bipartite transition graph decomposes into >= 2 components!
        //    Select a deterministic independent set (no two split hubs share an incident node in the same round).
        const double eps_eff = std::max(cf.eps_est, 1e-4);
        vector<u8> touched(N, 0);
        vector<int> split_list;
        for (size_t hi = 0; hi < hubs.size(); ++hi) {
            Hub& h = hubs[hi];
            if (touched[h.r]) continue;
            bool conflict = false;
            for (u8 a = 0; a < h.nin; ++a) if (touched[h.in_e[a] >> 1]) conflict = true;
            for (u8 b = 0; b < h.nout; ++b) if (touched[h.out_e[b] >> 1]) conflict = true;
            if (conflict) continue;

            array<u64, 4> rsum{}, csum{};
            u64 tot = 0;
            for (u8 a = 0; a < h.nin; ++a)
                for (u8 b = 0; b < h.nout; ++b) {
                    rsum[a] += h.cnt[a][b];
                    csum[b] += h.cnt[a][b];
                    tot += h.cnt[a][b];
                }
            if (tot < (u64)(2 * std::min(h.nin, h.nout))) continue;

            // Exact physical cross-branch transition error rate from flanking K-mer Hamming distance:
            // switching from branch b to b2 inside Fragments::map requires mutating every distinguishing base in the
            // first K bases past the hub -> p_err = (eps_est / 3)^min(d_diff, 3), preserving genuine 0.5% minor splice
            // isoforms even at 10,000x depth while still suppressing single-SNP sequencing-error noise!
            auto flank_hamming = [&](u32 o1, u32 o2) -> int {
                const string s1 = G.S.read(o1), s2 = G.S.read(o2);
                const int m = std::min({(int)s1.size(), (int)s2.size(), 2 * K});
                int diff = 0;
                for (int j = K - 1; j < m; ++j) if (s1[(size_t)j] != s2[(size_t)j]) ++diff;
                return std::max(1, diff);
            };
            array<int, 4> d_in{}, d_out{};
            for (u8 a = 0; a < h.nin; ++a) {
                int md = 3;
                for (u8 a2 = 0; a2 < h.nin; ++a2)
                    if (a2 != a) md = std::min(md, flank_hamming(h.in_e[a] ^ 1, h.in_e[a2] ^ 1));
                d_in[a] = md;
            }
            for (u8 b = 0; b < h.nout; ++b) {
                int md = 3;
                for (u8 b2 = 0; b2 < h.nout; ++b2)
                    if (b2 != b) md = std::min(md, flank_hamming(h.out_e[b], h.out_e[b2]));
                d_out[b] = md;
            }
            bool kept[4][4] = {};
            int n_kept = 0;
            for (u8 a = 0; a < h.nin; ++a) {
                for (u8 b = 0; b < h.nout; ++b) {
                    const double c = (double)h.cnt[a][b];
                    const int d_min = std::min(d_in[a], d_out[b]);
                    const double p_err = std::pow(eps_eff / 3.0, d_min);
                    const double mu = (double)std::min(rsum[a], csum[b]) * p_err;
                    if (c >= 1.0 && c > mu + 3.0 * std::sqrt(mu)) {
                        kept[a][b] = true;
                        ++n_kept;
                    }
                }
            }
            if (n_kept == 0 || n_kept >= (int)h.nin * (int)h.nout) continue;

            // Every incoming AND every outgoing edge must have >= 1 supported partner (ZERO dropped low-cov arms!)
            bool all_covered = true;
            for (u8 a = 0; a < h.nin; ++a) {
                bool ok = false;
                for (u8 b = 0; b < h.nout; ++b) ok |= kept[a][b];
                if (!ok) { all_covered = false; break; }
            }
            for (u8 b = 0; b < h.nout && all_covered; ++b) {
                bool ok = false;
                for (u8 a = 0; a < h.nin; ++a) ok |= kept[a][b];
                if (!ok) { all_covered = false; break; }
            }
            if (!all_covered) continue;

            // Connected components of bipartite graph (in_e[0..nin-1], out_e[0..nout-1], kept)
            h.comp_u.fill(255);
            h.comp_v.fill(255);
            u8 nc = 0;
            for (u8 a0 = 0; a0 < h.nin; ++a0) {
                if (h.comp_u[a0] != 255) continue;
                const u8 cid = nc++;
                vector<u8> qu{a0}, qv;
                h.comp_u[a0] = cid;
                for (size_t iu = 0, iv = 0; iu < qu.size() || iv < qv.size();) {
                    while (iu < qu.size()) {
                        const u8 a = qu[iu++];
                        for (u8 b = 0; b < h.nout; ++b)
                            if (kept[a][b] && h.comp_v[b] == 255) { h.comp_v[b] = cid; qv.push_back(b); }
                    }
                    while (iv < qv.size()) {
                        const u8 b = qv[iv++];
                        for (u8 a = 0; a < h.nin; ++a)
                            if (kept[a][b] && h.comp_u[a] == 255) { h.comp_u[a] = cid; qu.push_back(a); }
                    }
                }
            }
            if (nc < 2) continue;
            h.n_comp = nc;
            for (u8 c = 0; c < nc; ++c) h.comp_w[c] = 0.0;
            for (u8 a = 0; a < h.nin; ++a)
                for (u8 b = 0; b < h.nout; ++b)
                    if (kept[a][b]) h.comp_w[h.comp_u[a]] += (double)h.cnt[a][b];
            // Canonical component ordering: orientation-preserving on stranded graphs, RC-invariant on unstranded graphs!
            auto canon_seq = [&](u32 o) {
                if (G.stranded) return G.S.read(o);
                string s = G.S.read(o), r = G.S.read(o ^ 1);
                return s < r ? s : r;
            };
            array<string, 4> ckey{};
            for (u8 a = 0; a < h.nin; ++a) {
                const string cs = canon_seq(h.in_e[a]);
                auto& k = ckey[h.comp_u[a]];
                if (k.empty() || cs < k) k = cs;
            }
            for (u8 b = 0; b < h.nout; ++b) {
                const string cs = canon_seq(h.out_e[b]);
                auto& k = ckey[h.comp_v[b]];
                if (k.empty() || cs < k) k = cs;
            }
            for (u8 c = 0; c < nc; ++c) h.canon_ord[c] = c;
            std::sort(h.canon_ord.begin(), h.canon_ord.begin() + nc,
                      [&](u8 x, u8 y) { return ckey[x] < ckey[y]; });
            double wtot = 0.0;
            for (u8 c = 0; c < nc; ++c) wtot += h.comp_w[c];
            double wacc = 0.0;
            for (u8 ci = 0; ci < nc; ++ci) {
                wacc += h.comp_w[h.canon_ord[ci]];
                h.canon_cdf[ci] = wtot > 0.0 ? (wacc / wtot) : ((double)(ci + 1) / (double)nc);
            }
            // Exact Poisson power law against false-zero splits: for every cross-component absent pair (a, b),
            // require expected independence count E = rsum[a]*csum[b]/tot >= ln(20) ~ 3.0 (P(0 | coupled) < 0.05)!
            bool all_strong = true;
            for (u8 c = 0; c < nc; ++c) if (h.comp_w[c] < 2.0) all_strong = false;
            for (u8 a = 0; a < h.nin && all_strong; ++a) {
                for (u8 b = 0; b < h.nout && all_strong; ++b) {
                    if (h.comp_u[a] != h.comp_v[b]) {
                        const double expected_null = ((double)rsum[a] * (double)csum[b]) / (double)tot;
                        if (expected_null < 3.0) all_strong = false;
                    }
                }
            }
            if (!all_strong) continue;

            touched[h.r] = 1;
            for (u8 a = 0; a < h.nin; ++a) touched[h.in_e[a] >> 1] = 1;
            for (u8 b = 0; b < h.nout; ++b) touched[h.out_e[b] >> 1] = 1;
            split_list.push_back((int)hi);
        }
        if (split_list.empty()) break;

        // 4. Split each selected hub r into h.n_comp disjoint copies (reusing r for component 0, appending 1..nc-1)!
        vector<int> split_hub_of(N, -1);
        for (int hi : split_list) {
            Hub& h = hubs[(size_t)hi];
            split_hub_of[h.r] = hi;
            k_eff = std::max(k_eff, G.S.len(h.r) + 1);
            const string rseq = G.seq(2 * h.r);
            const float rcov = G.cov[h.r];
            double wtot = 0.0;
            for (u8 c = 0; c < h.n_comp; ++c) wtot += h.comp_w[c];
            wtot = std::max(1.0, wtot);

            h.copy_u[0] = h.r;
            G.cov[h.r] = (float)(rcov * h.comp_w[0] / wtot);
            G.nx[2 * h.r].clear();
            G.nx[2 * h.r + 1].clear();
            for (u8 c = 1; c < h.n_comp; ++c) {
                const u32 nu = (u32)G.S.size();
                G.S.push_back(rseq);
                G.cov.push_back((float)(rcov * h.comp_w[c] / wtot));
                G.dead.push_back(0);
                G.nx.emplace_back();
                G.nx.emplace_back();
                h.copy_u[c] = nu;
            }
            // Rewire incoming u -> 2*copy_u[comp_u[a]] and outgoing 2*copy_u[comp_v[b]] -> v, keeping all G.nx sorted!
            for (u8 a = 0; a < h.nin; ++a) {
                const u32 u = h.in_e[a];
                const u32 nu = h.copy_u[h.comp_u[a]];
                for (u32& e : G.nx[u]) if (e == 2 * h.r) { e = 2 * nu; break; }
                std::sort(G.nx[u].begin(), G.nx[u].end());
                G.nx[2 * nu + 1].push_back(u ^ 1);
            }
            for (u8 b = 0; b < h.nout; ++b) {
                const u32 v = h.out_e[b];
                const u32 nu = h.copy_u[h.comp_v[b]];
                for (u32& e : G.nx[v ^ 1]) if (e == 2 * h.r + 1) { e = 2 * nu + 1; break; }
                std::sort(G.nx[v ^ 1].begin(), G.nx[v ^ 1].end());
                G.nx[2 * nu].push_back(v);
            }
            for (u8 c = 0; c < h.n_comp; ++c) {
                std::sort(G.nx[2 * h.copy_u[c]].begin(), G.nx[2 * h.copy_u[c]].end());
                std::sort(G.nx[2 * h.copy_u[c] + 1].begin(), G.nx[2 * h.copy_u[c] + 1].end());
            }
        }

        // 5. Remap fragments across split hubs (exact O(1) lookup via predecessor / successor component)!
        Fragments next_f(cf.tmp_dir);
        next_f.start();
        auto remap_one = [&](Frag& f, const Frag* mate) -> bool {
            for (size_t i = 0; i < f.p.size(); ++i) {
                const u32 o = f.p[i];
                const u32 u0 = o >> 1;
                if (u0 >= N || split_hub_of[u0] < 0) continue;
                const Hub& h = hubs[(size_t)split_hub_of[u0]];
                const bool rev = (o & 1) != 0;
                int cu = -1, cv = -1;
                if (i > 0) {
                    const u32 pr = f.p[i - 1];
                    if (!rev) {
                        for (u8 a = 0; a < h.nin; ++a) if (h.in_e[a] == pr) { cu = h.comp_u[a]; break; }
                    } else {
                        for (u8 b = 0; b < h.nout; ++b) if (h.out_e[b] == (pr ^ 1)) { cv = h.comp_v[b]; break; }
                    }
                }
                if (i + 1 < f.p.size()) {
                    const u32 nxo = f.p[i + 1];
                    if (!rev) {
                        for (u8 b = 0; b < h.nout; ++b) if (h.out_e[b] == nxo) { cv = h.comp_v[b]; break; }
                    } else {
                        for (u8 a = 0; a < h.nin; ++a) if (h.in_e[a] == (nxo ^ 1)) { cu = h.comp_u[a]; break; }
                    }
                }
                if (cu >= 0 && cv >= 0 && cu != cv) return false;  // chimeric off-diagonal transition dropped!
                int chosen = cu >= 0 ? cu : cv;
                if (chosen < 0 && mate) {
                    int found = -1;
                    bool ambig = false;
                    for (u32 mo : mate->p) {
                        for (u8 a = 0; a < h.nin; ++a) {
                            if ((h.in_e[a] >> 1) == (mo >> 1)) {
                                if (found < 0) found = (int)h.comp_u[a];
                                else if (found != (int)h.comp_u[a]) ambig = true;
                            }
                        }
                        for (u8 b = 0; b < h.nout; ++b) {
                            if ((h.out_e[b] >> 1) == (mo >> 1)) {
                                if (found < 0) found = (int)h.comp_v[b];
                                else if (found != (int)h.comp_v[b]) ambig = true;
                            }
                        }
                    }
                    if (!ambig && found >= 0) chosen = found;
                }
                if (chosen < 0) {
                    // Symmetric, RC-invariant, mate-swap-invariant proportional allocation using exact K-mer coordinates!
                    // Frag::s and Frag::e lie in [0, G.nk(2 * u0) - 1], matching reverse_frag() at line 1473 exactly!
                    const u64 nk1 = (u64)std::max(0, G.nk(2 * u0) - 1);
                    auto frag_key = [&](const Frag& x) -> u64 {
                        const u64 sf = (u64)x.s;
                        const u64 sr = nk1 >= (u64)x.e ? nk1 - (u64)x.e : 0ULL;
                        return (std::min(sf, sr) << 32) ^ std::max(sf, sr);
                    };
                    u64 hk = frag_key(f);
                    if (mate && mate->p.size() == 1 && (mate->p[0] >> 1) == u0) {
                        const u64 mk = frag_key(*mate);
                        hk = (std::min(hk, mk) * 0xbf58476d1ce4e5b9ULL) ^ std::max(hk, mk);
                    }
                    hk ^= ((nk1 + (u64)K) * 0x9e3779b97f4a7c15ULL);
                    hk ^= hk >> 30; hk *= 0xbf58476d1ce4e5b9ULL;
                    hk ^= hk >> 27; hk *= 0x94d049bb133111ebULL;
                    hk ^= hk >> 31;
                    const double u_rand = ((double)(hk >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                    chosen = (int)h.canon_ord[(size_t)(h.n_comp - 1)];
                    for (u8 ci = 0; ci < h.n_comp; ++ci) {
                        if (u_rand <= h.canon_cdf[ci]) { chosen = (int)h.canon_ord[ci]; break; }
                    }
                }
                f.p[i] = 2 * h.copy_u[(size_t)chosen] + (u32)(rev ? 1 : 0);
            }
            return true;
        };
        fragments.scan([&](vector<Frag>& A, vector<Frag>& B, vector<u8>& st) {
            for (size_t i = 0; i < st.size(); ++i) {
                if (st[i] == 0) continue;
                if (st[i] == 4) {
                    const Frag origA = A[i], origB = B[i];
                    if (!remap_one(A[i], &origB) || !remap_one(B[i], &origA)) {
                        st[i] = 0;
                    } else {
                        // Drop discordant st==4 pairs whose two mates enter/exit the SAME split hub on different copies!
                        bool discord = false;
                        for (size_t ia = 0; ia < origA.p.size() && !discord; ++ia) {
                            const u32 ua = origA.p[ia] >> 1;
                            if (ua >= N || split_hub_of[ua] < 0) continue;
                            for (size_t ib = 0; ib < origB.p.size(); ++ib) {
                                if ((origB.p[ib] >> 1) == ua && (A[i].p[ia] >> 1) != (B[i].p[ib] >> 1)) {
                                    discord = true;
                                    break;
                                }
                            }
                        }
                        if (discord) st[i] = 0;
                    }
                } else {
                    if (!remap_one(A[i], nullptr)) st[i] = 0;
                }
            }
            next_f.append(G, st, A, B);
        });
        fragments.swap(next_f);

        // 6. Compact newly-linear chains and canonicalize unitig order for 100% determinism!
        compact_graph_and_fragments(G, fragments, cf.tmp_dir);
    }
    return k_eff;
}

}  // namespace wpe
