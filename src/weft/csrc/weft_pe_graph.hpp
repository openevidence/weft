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
        for (auto& l : lanes) l.clear();
        size_t head[3] = {};
        v.clear();
        auto queue = [&](Lane which) {
            lanes[which].push_back(((u64)std::bit_cast<u32>(v.back().c) << 32) | (u32)(v.size() - 1));
        };
        auto pop = [&]() -> int {
            auto first_q = [&](int i) { return head[i] == lanes[i].size() ? UINT64_MAX : lanes[i][head[i]]; };
            const u64 a = first_q(Same), bp = first_q(Continue), cp = first_q(Edit);
            const u64 next = std::min(a, std::min(bp, cp));
            if (next == UINT64_MAX) return -1;
            ++head[next == a ? Same : next == bp ? Continue : Edit];
            return (int)(u32)next;
        };
        constexpr int max_pops = 5000;
        constexpr size_t slots = std::bit_ceil((unsigned)(2 * (max_pops + 1)));
        static thread_local array<u32, slots> tag, where;
        static thread_local u32 stamp;
        if (++stamp == 0) { tag.fill(0); ++stamp; }
        auto visited = [&](u32 z) {
            const S& s = v[z];
            size_t i = (size_t)(mix(((u64)s.y << 32) ^ ((u64)s.off << 11) ^ ((u64)s.i << 2) ^ s.gap) & (slots - 1));
            while (tag[i] == stamp) {
                const S& t = v[where[i]];
                if (s.y == t.y && s.off == t.off && s.i == t.i && s.gap == t.gap) return true;
                i = (i + 1) & (slots - 1);
            }
            tag[i] = stamp;
            where[i] = z;
            return false;
        };
        const int La = (int)sa.size();
        const double c1 = std::log((double)std::max(1, R.tip ? La : La - (K - 1))) / std::log(4.0) + EDIT;
        const double limit = (double)(R.tip ? La : std::max(1, La + cf.D - K)) + PRIOR;
        auto base = [&](u32 y, int off) {
            const u32 u = y >> 1;
            const int idx = K - 1 + off;
            if (y & 1) return AL[3 - G.S.base(G.S.off[u + 1] - 1 - (u64)idx)];
            return AL[G.S.base(G.S.off[u] + (u64)idx)];
        };
        auto push = [&](u32 y, int off, int i, int len, int par, double c, int gap, int ed, Lane lane) {
            if (c > limit || c > (double)i + PRIOR + c1 || std::abs(len - i) >= cf.D) return;
            v.push_back({y, off, i, len, par, (float)c, (u8)gap, (u8)std::min(ed, 255)});
            queue(lane);
        };
        if (!R.tip) {
            std::unordered_map<u32, int> d;
            vector<u32> q{o};
            d[o] = 0;
            bool hit = false;
            for (size_t z = 0; z < q.size() && !hit; ++z) {
                if (q.size() > 2000) return false;
                const int l = d[q[z]];
                R.through = std::max(R.through, l);
                for (u32 y : G.nx[q[z]]) {
                    if (y == x && std::abs(l - La) < cf.D && !(q[z] == o && y == b)) { hit = true; break; }
                    if (y == b || y == x || (y >> 1) == (b >> 1)) continue;
                    const int m = l + G.nk(y);
                    if (m >= La + cf.D) continue;
                    auto it = d.find(y);
                    if (it == d.end()) { d[y] = m; q.push_back(y); }
                }
            }
            if (!hit) return false;
        }
        push(o, G.nk(o), 0, 0, -1, 0.0, 0, 0, Same);
        int pops = 0, goal = -1;
        for (;;) {
            const int z = pop();
            if (z < 0) break;
            if (visited((u32)z)) continue;
            if (++pops > max_pops) return false;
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
                for (u32 y : G.nx[s.y])
                    if (y != b && (y >> 1) != (b >> 1) && (R.tip || y != x)) {
                        v.push_back({y, 0, s.i, s.len, z, s.c, s.gap, s.ed});
                        queue(Same);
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

}  // namespace wpe
