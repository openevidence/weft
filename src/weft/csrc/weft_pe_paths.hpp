// WEFT Paired-End De Novo Engine — Evidence calibration, external disk transpose, Trie, Components, and Solver.
// Unifies unstranded double-cover and native directed strandedness cleanly via EVEN/ODD dual vertices.
#pragma once
#include "weft_pe_processing.hpp"

namespace wpe {

static inline double lgamma_safe(double z) {
    // 9-term Lanczos approximation (g=7): full IEEE-754 double precision for z > 0,
    // completely thread-safe with zero global state (no signgam, no platform _REENTRANT macros).
    static constexpr double c[9] = {
        0.99999999999980993227684700473478,
        676.520368121885098567009190444019,
       -1259.13921672240287047156078755283,
        771.3234287776530788486528258894,
       -176.61502916214059906584551354,
        12.507343278686904814458936853,
       -0.13857109526572011689554707,
        9.984369578019570859563e-6,
        1.50563273514931155834e-7,
    };
    if (z < 0.5) {
        return std::log(3.14159265358979323846 / std::sin(3.14159265358979323846 * z)) - lgamma_safe(1.0 - z);
    }
    z -= 1.0;
    double x = c[0];
    for (int i = 1; i < 9; ++i) x += c[i] / (z + (double)i);
    const double t = z + 7.5;
    return 0.91893853320467274178032973640562 + (z + 0.5) * std::log(t) - t + std::log(x);
}

struct EndModel {
    double p = 0.05, pi = 0.01;
    double odds(double a, double b) const {
        const double n = a + b;
        double li = lgamma_safe(a + 1.0) + lgamma_safe(b + 1.0) - lgamma_safe(n + 2.0);
        if (n <= 300.0) {
            double s = 0.0;
            for (double j = a + 1.0; j <= n + 1.0; ++j)
                s += std::exp(lgamma_safe(n + 2.0) - lgamma_safe(j + 1.0) - lgamma_safe(n + 2.0 - j) -
                              (n + 1.0) * std::log(2.0));
            if (s > 0.0) li += std::log(s);
        }
        const double pc = std::clamp(p, 1e-9, 1.0 - 1e-9);
        return std::log(pi / (1.0 - pi)) + std::log(2.0) + li - b * std::log(pc) - a * std::log(1.0 - pc);
    }
    bool ends(double a, double b) const { return b >= a && odds(a, b) > 0.0; }
    using Histogram = std::map<pair<double, double>, double>;
    void fit(const Histogram& h, double chance) {
        p = std::clamp(chance, 1e-6, 0.5);
        double n = 0.0;
        for (const auto& x : h) n += x.second;
        if (n < 1.0) return;
        for (int it = 0; it < 100; ++it) {
            double s = 0.0;
            for (const auto& x : h)
                if (x.first.second >= x.first.first) {
                    const double od = odds(x.first.first, x.first.second);
                    const double sig = od >= 0.0 ? (1.0 / (1.0 + std::exp(-od))) : (std::exp(od) / (1.0 + std::exp(od)));
                    s += x.second * sig;
                }
            const double q = std::clamp(s / n, 1e-6, 0.5);
            const bool ok = std::abs(q - pi) < 1e-7;
            pi = q;
            if (ok) break;
        }
    }
};

struct Trie {
    const Graph& G;
    const vector<PathRecord>& paths;
    vector<u32> at, id;
    vector<double> cw;
    const int end;
    u32 longest = 1;

    Trie(const Graph& g, const PathBook& p) : G(g), paths(p.rows), end((int)(2 * g.n())) {}
    static bool stops(const PathRecord& p, bool rev) { return (p.flags() & (rev ? 1u : 2u)) != 0; }
    bool less(u32 a, u32 b) const {
        const auto& x = paths[a >> 1];
        const auto& y = paths[b >> 1];
        u32 n = std::min(x.n, y.n) - 1;
        auto p = x.data((a & 1) != 0), q = y.data((b & 1) != 0);
        int cmp = std::memcmp(p, q, n / 4);
        if (cmp) return cmp < 0;
        if (n & 3) {
            int shift = 8 - 2 * (int)(n & 3);
            int i = p[n / 4] >> shift, j = q[n / 4] >> shift;
            if (i != j) return i < j;
        }
        bool ex = stops(x, (a & 1) != 0), ey = stops(y, (b & 1) != 0);
        if (x.n != y.n) return x.n < y.n ? !ex : ey;
        return ex < ey;
    }
    void build(int th) {
        at.assign((size_t)end + 1, 0);
        for (const auto& p : paths) {
            ++at[p.first + 1];
            ++at[(p.last ^ 1) + 1];
            longest = std::max(longest, p.n);
        }
        std::partial_sum(at.begin(), at.end(), at.begin());
        id.resize(at.back());
        for (u32 j = 0; j < id.size(); ++j) id[at[paths[j >> 1].start((j & 1) != 0)]++] = j;
        std::move_backward(at.begin(), at.end() - 1, at.end());
        at[0] = 0;
        vector<std::exception_ptr> errs(th);
#pragma omp parallel for schedule(dynamic, 1024) num_threads(th)
        for (int u = 0; u < end; ++u) {
            const int tid = wpe_tid();
            if (errs[tid]) continue;
            try {
                std::sort(id.begin() + at[(size_t)u], id.begin() + at[(size_t)(u + 1)],
                          [&](u32 a, u32 b) { return less(a, b); });
            } catch (...) { errs[tid] = std::current_exception(); }
        }
        for (auto& er : errs) if (er) std::rethrow_exception(er);
        cw.resize(id.size() + 1);
        cw[0] = 0.0;
        for (size_t j = 0; j < id.size(); ++j) cw[j + 1] = cw[j] + paths[id[j] >> 1].w;
    }
    int letter(u32 i, int d) const {
        u32 f = id[i];
        const auto& p = paths[f >> 1];
        if ((u32)d >= p.n) return ((u32)d == p.n && stops(p, (f & 1) != 0)) ? 4 : -1;
        return (int)PackedWalk::step(p.data((f & 1) != 0), (size_t)(d - 1));
    }
    u32 after(u32 lo, u32 hi, int d, int y) const {
        while (lo < hi) {
            u32 m = lo + (hi - lo) / 2;
            if (letter(m, d) <= y) lo = m + 1;
            else hi = m;
        }
        return lo;
    }
    int val(u32 i, int d, int u) const {
        u32 f = id[i];
        const auto& p = paths[f >> 1];
        if ((u32)d >= p.n) return ((u32)d == p.n && stops(p, (f & 1) != 0)) ? end : -1;
        return (int)G.nx[(size_t)u][PackedWalk::step(p.data((f & 1) != 0), (size_t)(d - 1))];
    }
    u32 upper(u32 lo, u32 hi, int d, int u, int x) const {
        while (lo < hi) {
            u32 m = lo + (hi - lo) / 2;
            if (val(m, d, u) <= x) lo = m + 1;
            else hi = m;
        }
        return lo;
    }
    pair<double, double> single(int u) const {
        double w = 0.0, ext = 0.0;
        auto one = [&](u32 i) {
            const auto& p = paths[id[i] >> 1];
            if (p.n > 1) return false;
            w += p.w;
            ext += p.ext;
            return true;
        };
        u32 a = at[(size_t)u], b = at[(size_t)(u + 1)];
        while (a < b && one(a)) ++a;
        while (a < b && one(b - 1)) --b;
        return {w, ext};
    }
};

struct Posting { u32 path, step; };
struct Transpose {
    struct Move { u32 slot; Posting value; };
    static constexpr size_t batch = 1024, tile = 1 << 21;
    struct Page { u64 pos; size_t n; };
    struct Bin { vector<Move> buf; vector<Page> pages; };
    Scratch tmp;
    vector<Bin> bins;
    u64 tail = 0;
    Transpose(u64 n, const string& tmp_dir) : tmp(tmp_dir), bins((size_t)((n + tile - 1) / tile)) {}
    void drain(Bin& b) {
        if (b.buf.empty()) return;
        b.pages.push_back({tail, b.buf.size()});
        tmp.put(b.buf.data(), b.buf.size());
        tail += b.buf.size() * sizeof(Move);
        b.buf.clear();
    }
    void push(u64 pos, Posting value) {
        auto& b = bins[(size_t)(pos / tile)];
        b.buf.push_back({(u32)(pos % tile), value});
        if (b.buf.size() == batch) drain(b);
    }
    void finish(Scratch& dst, u64 n) {
        for (auto& b : bins) drain(b);
        tmp.flush();
        if (n * sizeof(Move) != tail) throw std::logic_error("inconsistent inverse index length");
        vector<Posting> data((size_t)std::min<u64>(tile, n));
        vector<Move> buf(batch);
        for (auto& b : bins) {
            for (auto& page : b.pages) {
                tmp.read_at(page.pos, buf.data(), page.n);
                for (size_t i = 0; i < page.n; ++i) data[buf[i].slot] = buf[i].value;
            }
            u64 count = std::min<u64>(tile, n);
            dst.put(data.data(), (size_t)count);
            n -= count;
        }
        dst.flush();
    }
};

struct Evidence {
    const Graph& G;
    const vector<PathRecord>& paths;
    struct E { int u, v; double n; };
    vector<E> ed;
    vector<int> base, mirror;
    vector<u64> offset;
    vector<u8> degree;
    vector<double> sum;
    Scratch file;
    Law W;
    EndModel em;
    Trie trie;

    Evidence(const Graph& g, const PathBook& book, const string& tmp_dir)
        : G(g), paths(book.rows), file(tmp_dir), trie(g, book) {
        if (2 * g.n() >= (size_t)INT_MAX) throw std::overflow_error("too many directed vertices");
        for (const auto& p : paths)
            if (p.n > (u32)INT_MAX) throw std::overflow_error("walk too long for signed position");
    }
    int edge(int u, int v) const {
        for (int i = base[(size_t)u]; i < base[(size_t)(u + 1)]; ++i)
            if (ed[(size_t)i].v == v) return i;
        throw std::logic_error("walk traversed an absent step");
    }
    void layout() {
        u64 n = 0;
        for (const auto& x : G.nx) n += x.size();
        if (n >= (u64)INT_MAX) throw std::overflow_error("too many directed edges");
        base.reserve(G.nx.size() + 1);
        ed.reserve((size_t)n);
        for (int x = 0; x < trie.end; ++x) {
            base.push_back((int)ed.size());
            for (u32 v : G.nx[(size_t)x]) ed.push_back({x, (int)v, 0.0});
        }
        base.push_back((int)n);
        mirror.reserve((size_t)n);
        for (const auto& e : ed) mirror.push_back(edge(e.v ^ 1, e.u ^ 1));
        offset.assign((size_t)n + 1, 0);
        degree.assign((size_t)trie.end, 0);
        sum.assign((size_t)trie.end, 0.0);
    }
    template <class F>
    void walk(F&& fn) const {
        for (u32 i = 0; i < paths.size(); ++i) {
            const auto& p = paths[i];
            int u = (int)p.first;
            for (u32 j = 0; j + 1 < p.n; ++j) {
                int e = base[(size_t)u] + (int)PackedWalk::step(p.code, j);
                fn(i, j, e);
                u = ed[(size_t)e].v;
            }
        }
    }
    void calibrate(const Cfg& cf) {
        vector<double> visits(ed.size(), 0.0), depth(G.n(), 0.0), stop(G.nx.size(), 0.0);
        {
            vector<u32> last(ed.size(), UINT32_MAX);
            walk([&](u32 i, u32, int e) {
                ++offset[(size_t)std::min(e, mirror[(size_t)e])];
                const double w = paths[i].w;
                visits[(size_t)e] += w;
                depth[(size_t)(ed[(size_t)e].u >> 1)] += w;
                if (last[(size_t)e] != i) ed[(size_t)e].n += w;
                last[(size_t)e] = i;
            });
        }
        for (const auto& p : paths) {
            depth[(size_t)(p.last >> 1)] += p.w;
            if (p.flags() & 2u) stop[p.last] += p.w;
            if (p.flags() & 1u) stop[p.first ^ 1] += p.w;
        }
        for (size_t e = 0; e < ed.size(); ++e) {
            size_t f = (size_t)mirror[e];
            if (e > f) continue;
            double v = visits[e] + visits[f], m = ed[e].n + ed[f].n;
            visits[e] = visits[f] = v;
            ed[e].n = ed[f].n = m;
        }
        LawTable gt;
        for (size_t u = 0; u < G.n(); ++u)
            if (depth[u] > 1.0) gt.expose(depth[u], 2.0 * (double)(G.S.len(u) - K + 1));
        EndModel::Histogram counts;
        for (int u = 0; u < trie.end; ++u) {
            int top = -1;
            double s = 0.0;
            for (int e = base[(size_t)u]; e < base[(size_t)(u + 1)]; ++e) {
                if (ed[(size_t)e].n <= 0.0) continue;
                s += visits[(size_t)e];
                sum[(size_t)u] += ed[(size_t)e].n;
                ++degree[(size_t)u];
                if (top < 0 || visits[(size_t)e] > visits[(size_t)top]) top = e;
            }
            if (top < 0) continue;
            ++counts[{s, stop[(size_t)u]}];
            for (int e = base[(size_t)u]; e < base[(size_t)(u + 1)]; ++e)
                if (e != top && visits[(size_t)e] > 0.0) {
                    if (visits[(size_t)e] > (double)INT_MAX) throw std::overflow_error("branch count exceeds signed range");
                    gt.event((int)visits[(size_t)e], s);
                }
        }
        W = gt.fit(cf.per);
        em.fit(counts, std::min(0.5, (double)cf.D / std::max(1.0, cf.reach)));
    }
    void transpose(const string& tmp_dir) {
        u64 total = 0;
        for (u64& x : offset) { u64 n = x; x = total; total += n; }
        Transpose writer(total, tmp_dir);
        walk([&](u32 i, u32 j, int e) {
            int r = mirror[(size_t)e];
            writer.push(offset[(size_t)std::min(e, r)]++, {i, 2 * j + (u32)(e > r)});
        });
        std::move_backward(offset.begin(), offset.end() - 1, offset.end());
        offset[0] = 0;
        writer.finish(file, total);
    }
    template <class F>
    void hits(int e, F&& visit) const {
        const int rev = mirror[(size_t)e], a = std::min(e, rev);
        u64 at = offset[(size_t)a], end_at = offset[(size_t)(a + 1)];
        Posting block[512];
        u32 id = UINT32_MAX, first = UINT32_MAX, last = UINT32_MAX;
        auto emit = [&]() {
            if (first != UINT32_MAX && !visit(2 * id, first)) return false;
            if (last != UINT32_MAX && !visit(2 * id + 1, paths[id].n - 2 - last)) return false;
            return true;
        };
        while (at < end_at) {
            size_t n = (size_t)std::min<u64>(512, end_at - at);
            file.read_at(at * sizeof(Posting), block, n);
            at += n;
            for (size_t j = 0; j < n; ++j) {
                auto p = block[j];
                if (p.path != id) {
                    if (id != UINT32_MAX && !emit()) return;
                    id = p.path;
                    first = last = UINT32_MAX;
                }
                bool direct = ((p.step & 1u) != 0) == (e > rev);
                if (direct && first == UINT32_MAX) first = p.step >> 1;
                if (!direct || e == rev) last = p.step >> 1;
            }
        }
        if (id != UINT32_MAX) emit();
    }
    void build(const Cfg& cf) {
        layout();
        calibrate(cf);
        transpose(cf.tmp_dir);
        trie.build(cf.th);
    }
};

struct Components {
    struct Group { int root; u32 paths, at, n; bool dual; };
    vector<Group> groups;
    vector<int> labels;
    explicit Components(const Evidence& A) {
        const int n = A.trie.end;
        vector<int> up((size_t)n);
        std::iota(up.begin(), up.end(), 0);
        auto find = [&](int x) {
            while (up[(size_t)x] != x) {
                up[(size_t)x] = up[(size_t)up[(size_t)x]];
                x = up[(size_t)x];
            }
            return x;
        };
        for (const auto& e : A.ed)
            if (e.n > 0.0) {
                int a = find(e.u), b = find(e.v);
                if (a != b) up[(size_t)std::max(a, b)] = std::min(a, b);
            }
        for (int x = 0; x < n; ++x) up[(size_t)x] = find(x);
        vector<u32> count((size_t)n, 0);
        for (const auto& p : A.paths) {
            ++count[(size_t)up[p.first]];
            ++count[(size_t)up[p.last ^ 1]];
        }
        for (int x = 0; x < n; ++x) {
            if (!count[(size_t)x] || x > up[(size_t)(x ^ 1)]) continue;
            // In native stranded mode, EVEN vertices are forward sense and ODD vertices are reverse mirrors.
            // Because even < odd, every real component has an EVEN root and dual == false!
            groups.push_back({x, count[(size_t)x], 0, 0, x == up[(size_t)(x ^ 1)]});
        }
        std::sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) {
            return a.paths != b.paths ? a.paths > b.paths : a.root < b.root;
        });
        std::fill(count.begin(), count.end(), UINT32_MAX);
        for (u32 c = 0; c < groups.size(); ++c) count[(size_t)groups[c].root] = c;
        for (int x = 0; x < n; ++x)
            if (count[(size_t)up[(size_t)x]] != UINT32_MAX) ++groups[count[(size_t)up[(size_t)x]]].n;
        size_t total = 0;
        for (auto& g : groups) { g.at = (u32)total; total += g.n; g.n = 0; }
        labels.resize(total);
        for (int x = 0; x < n; ++x) {
            u32 c = count[(size_t)up[(size_t)x]];
            if (c == UINT32_MAX) continue;
            auto& g = groups[c];
            labels[g.at + g.n++] = x;
        }
    }
};

struct Selections {
    struct Call { double w, own, lp; int comp, n, el, er; };
    Scratch store;
    u64 seen = 0, n = 0, deep = 0, bases = 0, deep_bases = 0;
    explicit Selections(const string& tmp_dir = "") : store(tmp_dir) {}
    void add(const Graph& G, const Cfg& cf, std::span<const int> q, int comp,
             double w, double own, double lp = 0.0, int el = 0, int er = 0) {
        ++seen;
        int64_t length = K - 1;
        for (size_t i = 0; i < q.size(); ++i) {
            length += G.nk((u32)q[i]);
            if (i) length += G.hop((u32)q[i - 1], (u32)q[i]);
        }
        if (length < cf.minlen) return;
        ++n;
        bases += (u64)length;
        if (own >= cf.deepc) { ++deep; deep_bases += (u64)length; }
        Call t{w, own, lp, comp, (int)q.size(), el, er};
        store.put(&t, 1);
        store.put(q.data(), q.size());
    }
    template <class Fn>
    void read(Fn&& fn) {
        store.start();
        vector<int> q;
        vector<u32> p;
        for (u64 i = 0; i < n; ++i) {
            Call t;
            store.get(&t, 1);
            q.resize((size_t)t.n);
            store.get(q.data(), q.size());
            p.assign(q.begin(), q.end());
            fn(t, p);
        }
    }
};

struct Marks {
    struct Head { u32 at = UINT32_MAX, n = 0; };
    vector<Head> by;
    vector<u8> done, covered;
    explicit Marks(const Evidence& A) : by(A.G.n()), done(A.ed.size(), 0), covered(A.G.n(), 0) {}
};

struct Work {
    vector<u64> seen;
    vector<int> used;
    void clear() { for (int i : used) seen[(size_t)i] = 0; used.clear(); }
    bool mark(int x) {
        int i = (x >> 1) / 64;
        if (!seen[(size_t)i]) used.push_back(i);
        u64 bit = u64(1) << ((x >> 1) % 64);
        bool old = (seen[(size_t)i] & bit) != 0;
        seen[(size_t)i] |= bit;
        return old;
    }
};

struct Solver {
    const Graph& G;
    const Cfg& cf;
    const Evidence& A;
    const Law& W;
    const EndModel& em;
    const vector<Evidence::E>& ed;
    Marks& marks;
    bool dual;
    int twin(int x) const { return dual ? (x ^ 1) : -1; }

    Solver(const Evidence& a, const Cfg& cfg, Marks& m, bool both)
        : G(a.G), cf(cfg), A(a), W(a.W), em(a.em), ed(a.ed), marks(m), dual(both) {}

    struct Link { u32 next, id; };
    std::deque<Link> links;
    vector<vector<int>> acc;
    vector<int64_t> score;

    // Empirical-law credibility check with calibrated error-rate fallback when W.v is empty
    // (single-depth inputs such as pure high-depth repeats where multi-depth isotonic binning has < 2 bins).
    bool edge_credible(double n, double N) const {
        if (QUARTER * n > N) return true;
        const double mu = N * cf.eps_est;
        if (mu >= 2.0 && n <= mu + 1.5 * std::sqrt(mu)) return false;
        if (!W.v.empty()) return W.preal(n, N) >= 0.5;
        return true;
    }

    void remember(const vector<int>& q) {
        if (acc.size() >= (size_t)INT_MAX / 2) throw std::overflow_error("too many paths in component");
        const u32 id = (u32)acc.size() * 2;
        for (int x : q) {
            auto& h = marks.by[(size_t)(x >> 1)];
            if (h.n > 256) continue;
            if (links.size() >= UINT32_MAX) throw std::overflow_error("too many path occurrences");
            links.push_back({h.at, id | (u32)(x & 1)});
            h.at = (u32)links.size() - 1;
            ++h.n;
        }
        acc.push_back(q);
        score.resize(acc.size() * 2, 0);
    }

    string bases(const vector<int>& p, int a, int b) const {
        string s;
        for (int i = a; i < b; ++i) {
            string t = G.seq((u32)p[(size_t)i]);
            s.append(t, K - 1, string::npos);
        }
        return s;
    }

    bool same_transcript(const vector<int>& q, int id) const {
        const auto& path = acc[(size_t)(id >> 1)];
        vector<int> flipped;
        if (id & 1) {
            flipped.assign(path.rbegin(), path.rend());
            for (auto& x : flipped) x ^= 1;
        }
        const auto& p = (id & 1) ? flipped : path;
        vector<pair<int, int>> m;
        auto cursor = p.begin();
        for (int i = 0; i < (int)q.size(); ++i) {
            auto pos = std::find(cursor, p.end(), q[(size_t)i]);
            if (pos == p.end()) continue;
            m.push_back({i, (int)(pos - p.begin())});
            cursor = pos + 1;
        }
        if (m.empty()) return false;
        auto alike = [&](const string& a, const string& b, bool open) {
            const int na = (int)a.size(), nb = (int)b.size();
            if (na == 0 && (open || nb < cf.D)) return true;
            if (!open && std::abs(na - nb) >= cf.D) return false;
            if (open && nb < na - cf.D + 1) return false;
            const int e = edit_banded(a.data(), na, b.data(), open ? std::min(nb, na + cf.D) : nb, cf.D, open);
            return spelled_as_edits(e, std::max(1, std::max(na, open ? 0 : nb)));
        };
        for (size_t z = 0; z + 1 < m.size(); ++z) {
            const int a = m[z].first, b = m[z + 1].first, c = m[z].second, d = m[z + 1].second;
            if (b == a + 1 && d == c + 1) continue;
            if (!alike(bases(q, a + 1, b + 1), bases(p, c + 1, d + 1), false)) return false;
        }
        {
            const int a = m.back().first, c = m.back().second;
            if (a + 1 < (int)q.size() && !alike(bases(q, a + 1, (int)q.size()), bases(p, c + 1, (int)p.size()), true))
                return false;
        }
        {
            const int a = m[0].first, c = m[0].second;
            if (a > 0) {
                auto head = [&](const vector<int>& v, int e) {
                    string s;
                    for (int i = e - 1; i >= 0; --i) {
                        string t = G.seq((u32)(v[(size_t)i] ^ 1));
                        s.append(t, K - 1, string::npos);
                    }
                    return s;
                };
                if (!alike(head(q, a), head(p, c), true)) return false;
            }
        }
        return true;
    }

    bool told(const vector<int>& q) {
        vector<u32> touched;
        for (int x : q) {
            const auto& h = marks.by[(size_t)(x >> 1)];
            if (h.n > 256) continue;
            for (u32 i = h.at; i != UINT32_MAX; i = links[i].next) {
                u32 id = links[i].id ^ (u32)(x & 1);
                if (!score[id]) touched.push_back(id);
                score[id] += G.nk((u32)x);
            }
        }
        auto last = touched.begin() + (ptrdiff_t)std::min<size_t>(touched.size(), 8);
        std::partial_sort(touched.begin(), last, touched.end(), [&](u32 a, u32 b) {
            return score[a] != score[b] ? score[a] > score[b] : a < b;
        });
        for (auto id : touched) score[id] = 0;
        for (auto it = touched.begin(); it != last; ++it) if (same_transcript(q, (int)*it)) return true;
        return false;
    }

    bool fits(const vector<int>& q, u32 at, u32 id, u32 off) const {
        const auto& p = A.paths[id >> 1];
        const u8* front = p.data((id & 1) != 0);
        const u8* back = p.data((id & 1) == 0);
        const u32 left = std::min(at, off);
        const u32 right = std::min((u32)q.size() - at, p.n - off);
        for (u32 j = 0; j < left; ++j) {
            u32 c = PackedWalk::step(back, p.n - 1 - off + j);
            if ((G.nx[(size_t)(q[(size_t)(at - j)] ^ 1)][c] ^ 1) != (u32)q[(size_t)(at - j - 1)]) return false;
        }
        for (u32 j = 1; j < right; ++j) {
            u32 c = PackedWalk::step(front, off + j - 1);
            if (G.nx[(size_t)q[(size_t)(at + j - 1)]][c] != (u32)q[(size_t)(at + j)]) return false;
        }
        return true;
    }

    double agree(int edge_id, const vector<int>& q, int z, double enough) const {
        double s = 0.0;
        A.hits(edge_id, [&](u32 id, u32 pos) {
            if (fits(q, (u32)z, id, pos)) s += A.paths[id >> 1].w;
            return s < enough;
        });
        return s;
    }

    double depth(const vector<int>& q) const {
        double k = 0.0, L = 0.0;
        std::unordered_map<int, int> seen;
        for (int x : q) ++seen[x];
        vector<double> bases_v(q.size() + 1, 0.0);
        for (size_t i = 0; i < q.size(); ++i) {
            if (seen[q[i]] == 1) k += A.trie.single(q[i]).second;
            bases_v[i + 1] = bases_v[i] + G.nk((u32)q[i]);
            L += G.nk((u32)q[i]);
            if (i + 1 < q.size()) L += G.hop((u32)q[i], (u32)q[i + 1]);
        }
        struct Fit { u32 f; double k; };
        vector<Fit> fit;
        for (u32 i = 0; i + 1 < q.size(); ++i) {
            auto add = [&](u32 id, u32 pos) {
                const auto& p = A.paths[id >> 1];
                if (p.n > 1 && fits(q, i, id, pos)) {
                    const double in = bases_v[std::min(q.size(), (size_t)i + p.n - pos)] - bases_v[i];
                    fit.push_back({id, p.ext * in / (double)std::max(1u, p.total)});
                }
                return true;
            };
            if (i == 0) A.hits(A.edge(q[0], q[1]), add);
            else {
                int u = q[i];
                for (u32 j = A.trie.at[(size_t)u]; j < A.trie.at[(size_t)(u + 1)]; ++j) add(A.trie.id[j], 0);
            }
        }
        std::sort(fit.begin(), fit.end(), [](const Fit& a, const Fit& b) { return a.f < b.f; });
        for (size_t a = 0; a < fit.size();) {
            size_t b = a;
            while (b < fit.size() && fit[b].f == fit[a].f) ++b;
            if (b == a + 1) k += fit[a].k;
            a = b;
        }
        return k / std::max(1.0, L);
    }

    int passed(const vector<int>& q) const {
        const int n = (int)q.size(), y = q.back(), t = twin(y);
        int best = 0;
        for (int i = 0; i < n; ++i) {
            if (q[(size_t)i] == y && i + 1 < n) {
                int l = 1;
                while (l <= i && q[(size_t)(i - l)] == q[(size_t)(n - 1 - l)]) ++l;
                best = std::max(best, l);
            }
            if (t >= 0 && q[(size_t)i] == t) {
                int l = 1;
                while (i + l < n && l < n && q[(size_t)(i + l)] == twin(q[(size_t)(n - 1 - l)])) ++l;
                best = std::max(best, l);
            }
        }
        return best;
    }

    int weakest_turn(const vector<int>& q, int dir) const {
        const int n = (int)q.size(), y = q.back(), t = twin(y);
        int best = 0, lo = 0, hi = 0;
        for (int i = 0; i + 1 < n; ++i) {
            if (q[(size_t)i] == y) {
                int l = 1;
                while (l <= i && n - 1 - l > i && q[(size_t)(i - l)] == q[(size_t)(n - 1 - l)]) ++l;
                if (l > best) { best = l; lo = i - l + 1; hi = n - l; }
            }
            if (t >= 0 && q[(size_t)i] == t) {
                int l = 1;
                while (i + l < n - 1 - l && q[(size_t)(i + l)] == twin(q[(size_t)(n - 1 - l)])) ++l;
                if (l > best) { best = l; lo = i + l - 1; hi = n - l; }
            }
        }
        int z = -1;
        double m = 0.0;
        for (int i = lo; i < hi; ++i) {
            const int a = dir > 0 ? q[(size_t)i] : q[(size_t)(i + 1)];
            const int b = dir > 0 ? q[(size_t)(i + 1)] : q[(size_t)i];
            double s = ed[(size_t)A.edge(a, b)].n;
            if (z < 0 || s <= m) { z = i; m = s; }
        }
        return z;
    }

    int extend(vector<int>& q, int dir, Work& k, double& lp) const {
        struct Active { u32 lo, hi; int d, z; };
        struct Split { Active x; int slot; };
        vector<Active> act;
        vector<Split> vote;
        const auto& T = A.trie;
        const int flip = dir < 0 ? 1 : 0;
        int m = 0;
        bool again = true;
        size_t begin = q.size() - std::min<size_t>(q.size(), T.longest);
        for (size_t pos = begin;; ++pos) {
            const int u = q[pos] ^ flip;
            if (A.degree[(size_t)(u ^ 1)] >= 2) ++m;
            if (T.at[(size_t)u] != T.at[(size_t)(u + 1)]) act.push_back({T.at[(size_t)u], T.at[(size_t)(u + 1)], 1, m});
            if (pos + 1 < q.size()) {
                int y = q[pos + 1] ^ flip;
                size_t n = 0;
                for (auto x : act) {
                    u32 a = x.lo, b = x.hi;
                    if (b == a + 1) {
                        if (T.val(a, x.d, u) != y) continue;
                    } else {
                        a = T.upper(a, b, x.d, u, y - 1);
                        b = T.upper(a, b, x.d, u, y);
                        if (a == b) continue;
                    }
                    act[n++] = {a, b, x.d + 1, x.z};
                }
                act.resize(n);
                continue;
            }
            const int old = again ? passed(q) : 0;
            double on = 0.0, stop = 0.0;
            bool any = false;
            array<double, 4> ct{};
            array<int, 4> start{};
            vote.clear();
            for (auto& x : act) {
                u32 a = x.lo;
                int y = T.letter(a, x.d);
                const int last = x.hi == a + 1 ? y : T.letter(x.hi - 1, x.d);
                if (last < 0) continue;
                any = true;
                for (;;) {
                    u32 b = y == last ? x.hi : T.after(a, x.hi, x.d, y);
                    if (y >= 0) {
                        if (y < 4) vote.push_back({{a, b, x.d, x.z}, y});
                        if (x.d > old) {
                            const double s = T.cw[b] - T.cw[a];
                            if (y == 4) stop += s;
                            else { on += s; ct[(size_t)y] += s; start[(size_t)y] = x.z; }
                        }
                    }
                    if (b == x.hi) break;
                    a = b;
                    y = T.letter(a, x.d);
                }
            }
            if (on == 0.0) return stop > 0.0 ? 3 : any ? 2 : 0;
            if (stop >= on && em.ends(on, stop)) return 3;
            auto dest = [&](int y) { return (int)G.nx[(size_t)u][(size_t)y] ^ flip; };
            array<int, 4> order{};
            int ways = 0;
            for (int y = 0; y < 4; ++y) {
                if (ct[(size_t)y] <= 0.0) continue;
                int j = ways++;
                while (j && (start[(size_t)y] > start[(size_t)order[(size_t)(j - 1)]] ||
                             (start[(size_t)y] == start[(size_t)order[(size_t)(j - 1)]] &&
                              dest(y) < dest(order[(size_t)(j - 1)])))) {
                    order[(size_t)j] = order[(size_t)(j - 1)];
                    --j;
                }
                order[(size_t)j] = y;
            }
            int winner = order[0];
            // Two-molecule link rule: require >= cf.enough (2) supporting read pairs on non-hole edges
            // (cuts excess chimeras and 10%-diverged repeats cleanly while preserving mate-bridged coverage holes).
            const u32 win_v = G.nx[(size_t)u][(size_t)winner];
            if (on < cf.enough && !G.is_hole_edge((u32)u, win_v)) return stop > 0.0 ? 3 : 0;
            if (ways > 1) {
                array<double, 4> pr{};
                pr.fill(1.0 / (double)ways);
                const double al = diversity(on, ways);
                size_t b = vote.size();
                while (b && vote[b - 1].x.d <= old) --b;
                while (b) {
                    double C = 0.0;
                    for (int j = 0; j < ways; ++j) C += ct[(size_t)order[(size_t)j]];
                    for (int j = 0; j < ways; ++j) {
                        const int y = order[(size_t)j];
                        pr[(size_t)y] = (ct[(size_t)y] + al * pr[(size_t)y]) / (C + al);
                    }
                    int z = vote[b - 1].x.z;
                    do {
                        const auto& r = vote[--b];
                        ct[(size_t)r.slot] -= T.cw[r.x.hi] - T.cw[r.x.lo];
                    } while (b && vote[b - 1].x.z == z);
                }
                double bs = -1.0;
                for (int j = 0; j < ways; ++j) {
                    const int y = order[(size_t)j];
                    bool better = pr[(size_t)y] > bs + 1e-9;
                    if (!better && pr[(size_t)y] > bs - 1e-9) {
                        const int a = dest(y) >> 1, bn = dest(winner) >> 1;
                        better = G.cov[(size_t)a] != G.cov[(size_t)bn] ? G.cov[(size_t)a] > G.cov[(size_t)bn] : a < bn;
                    }
                    if (better) { bs = pr[(size_t)y]; winner = y; }
                }
                if (bs < 0.5 - 1e-9) return 1;
                lp -= std::log(std::min(1.0, bs));
            }
            const int bv = dest(winner);
            again = k.mark(bv);
            q.push_back(bv);
            if (q.size() > 200000) return 2;
            act.clear();
            for (auto& r : vote)
                if (r.slot == winner) act.push_back({r.x.lo, r.x.hi, r.x.d + 1, r.x.z});
        }
    }

    bool grow(vector<int>& q, Work& k, array<int, 2>& why, double& lp) const {
        why[1] = extend(q, 1, k, lp);
        if (why[1] == 2) {
            const int z = weakest_turn(q, 1);
            if (z == 0) return false;
            if (z > 0) { q.resize((size_t)(z + 1)); why[1] = 5; }
        }
        std::reverse(q.begin(), q.end());
        int s = (int)q.size() - 2;
        while (true) {
            k.clear();
            for (int x : q) k.mark(x);
            why[0] = extend(q, -1, k, lp);
            if (why[0] != 2) break;
            const int z = weakest_turn(q, -1);
            if (z < 0) break;
            if (z == s) { std::reverse(q.begin(), q.end()); return false; }
            if (z > s) { q.resize((size_t)(z + 1)); why[0] = 5; break; }
            q.erase(q.begin(), q.begin() + (ptrdiff_t)(z + 1));
            s -= z + 1;
            why[1] = 5;
        }
        std::reverse(q.begin(), q.end());
        return true;
    }

    void solve(Selections& O, std::span<const int> vertices, int comp, int th, Work* wk) {
        auto& done = marks.done;
        auto& cov = marks.covered;
        vector<int> ord;
        for (int x : vertices)
            for (int e = A.base[(size_t)x]; e < A.base[(size_t)(x + 1)]; ++e)
                if (ed[(size_t)e].n >= cf.enough) ord.push_back(e);
        auto key = [&](int e) {
            u32 a = (u32)ed[(size_t)e].u, b = (u32)ed[(size_t)e].v;
            pair<u32, u32> x{a, b}, y{b ^ 1, a ^ 1};
            return G.stranded ? x : std::min(x, y);
        };
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            if (ed[(size_t)a].n != ed[(size_t)b].n) return ed[(size_t)a].n > ed[(size_t)b].n;
            auto x = key(a), y = key(b);
            if (x != y) return x < y;
            return a < b;
        });
        vector<int> batch;
        vector<vector<int>> res;
        vector<array<int, 2>> why;
        vector<double> lps;
        vector<u8> weak;
        size_t at = 0, bsize = 1;
        while (at < ord.size()) {
            batch.clear();
            for (; at < ord.size() && batch.size() < bsize; ++at) {
                const int e = ord[at];
                if (done[(size_t)e] ||
                    !edge_credible(ed[(size_t)e].n, A.sum[(size_t)ed[(size_t)e].u]) ||
                    !edge_credible(ed[(size_t)e].n, A.sum[(size_t)(ed[(size_t)e].v ^ 1)]))
                    continue;
                batch.push_back(e);
            }
            res.assign(batch.size(), {});
            why.assign(batch.size(), {0, 0});
            lps.assign(batch.size(), 0.0);
            weak.assign(batch.size(), 0);
            vector<std::exception_ptr> errors(batch.size());
            auto evaluate = [&](size_t b) {
                try {
                    Work& k = wk[th > 1 ? wpe_tid() : 0];
                    const auto& e = ed[(size_t)batch[b]];
                    k.clear();
                    vector<int> q{e.u, e.v};
                    k.mark(e.u);
                    k.mark(e.v);
                    if (e.u != e.v && !grow(q, k, why[b], lps[b])) { weak[b] = 1; return; }
                    size_t z = 0;
                    while (z + 1 < q.size() && !(q[z] == e.u && q[z + 1] == e.v)) ++z;
                    double N = 0.0, d = 0.0;
                    for (size_t y = z + 1; y-- > 0 && d <= cf.reach;) {
                        N = std::max(N, (double)G.cov[(size_t)(q[y] >> 1)]);
                        d += G.nk((u32)q[y]);
                    }
                    d = 0.0;
                    for (size_t y = z + 1; y < q.size() && d <= cf.reach; ++y) {
                        N = std::max(N, (double)G.cov[(size_t)(q[y] >> 1)]);
                        d += G.nk((u32)q[y]);
                    }
                    double enough = cf.enough;
                    while (enough < e.n && !edge_credible(enough, N)) enough = std::ceil(enough * 1.1);
                    if (z + 1 >= q.size()) throw std::logic_error("lost seed during path growth");
                    if (!edge_credible(e.n, N) || agree(batch[b], q, (int)z, enough) < enough) weak[b] = 1;
                    res[b] = std::move(q);
                } catch (...) { errors[b] = std::current_exception(); }
            };
            vector<size_t> work_idx;
            for (size_t b = 0; b < batch.size(); ++b) {
                work_idx.push_back(b);
                if (b + 1 < batch.size() && A.mirror[(size_t)batch[b]] == batch[b + 1]) ++b;
            }
#pragma omp parallel for schedule(dynamic, 1) num_threads(th) if (th > 1)
            for (size_t j = 0; j < work_idx.size(); ++j) {
                const size_t b = work_idx[j];
                evaluate(b);
                if (weak[b] && b + 1 < batch.size() && A.mirror[(size_t)batch[b]] == batch[b + 1]) evaluate(b + 1);
            }
            for (auto& err : errors) if (err) std::rethrow_exception(err);
            for (size_t b = 0; b < batch.size(); ++b) {
                const int e = batch[b];
                if (done[(size_t)e]) continue;
                done[(size_t)e] = 1;
                if (weak[b]) continue;
                auto& q = res[b];
                for (size_t i = 0; i + 1 < q.size(); ++i) {
                    int a = A.edge(q[i], q[i + 1]);
                    done[(size_t)a] = done[(size_t)A.mirror[(size_t)a]] = 1;
                }
                for (int x : q) cov[(size_t)(x >> 1)] = 1;
                if (told(q)) continue;
                O.add(G, cf, q, comp, ed[(size_t)e].n, depth(q), lps[b], why[b][0], why[b][1]);
                remember(q);
            }
            bsize = std::min<size_t>(1024, bsize * 2);
        }
        for (int x : vertices) {
            if (cov[(size_t)(x >> 1)]) continue;
            cov[(size_t)(x >> 1)] = 1;
            auto [w, inner] = A.trie.single(x);
            O.add(G, cf, {&x, 1}, comp, w, inner / (double)std::max(1, G.nk((u32)x)));
        }
    }
};

static size_t solve_all(const Graph& G, const Cfg& cf, const PathBook& book, vector<std::unique_ptr<Selections>>& output) {
    Evidence A(G, book, cf.tmp_dir);
    A.build(cf);
    Components C(A);
    Marks marks(A);
    // Projected evidence may have lost a flank when an RNA boundary was
    // found. Reconstruct its complete junctions before seeding alternatives.
    // The original observations still participate in extension and phasing.
    auto count = [&](u32 u, u32 v) { return A.ed[A.edge((int)u, (int)v)].n; };
    processing::assign_branches(G, count, [&](const vector<u32>& arm) {
        for (size_t i = 1; i < arm.size(); ++i) {
            const int e = A.edge((int)arm[i - 1], (int)arm[i]);
            marks.done[e] = marks.done[A.mirror[e]] = 1;
            if (i + 1 < arm.size()) marks.covered[arm[i] >> 1] = 1;
        }
    });
    vector<Work> work((size_t)cf.th);
    for (auto& x : work) x.seen.resize((G.n() + 63) / 64, 0);
    auto run = [&](int c, int th, int worker) {
        const auto& g = C.groups[(size_t)c];
        Solver solver(A, cf, marks, g.dual);
        solver.solve(*output[(size_t)worker], {C.labels.data() + g.at, g.n}, c, th, &work[(size_t)worker]);
    };
    size_t big = 0;
    while (big < C.groups.size() && C.groups[big].paths > 20000) run((int)big++, cf.th, 0);
    vector<std::exception_ptr> errors((size_t)cf.th);
#pragma omp parallel for schedule(dynamic, 16) num_threads(cf.th)
    for (size_t c = big; c < C.groups.size(); ++c) {
        int t = wpe_tid();
        if (errors[(size_t)t]) continue;
        try { run((int)c, 1, t); }
        catch (...) { errors[(size_t)t] = std::current_exception(); }
    }
    for (auto& err : errors) if (err) std::rethrow_exception(err);
    return C.groups.size();
}

}  // namespace wpe
