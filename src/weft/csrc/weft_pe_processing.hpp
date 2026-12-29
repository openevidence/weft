// Infer support for unprocessed RNA from paired spellings of the same junction.
#pragma once
#include "weft_pe_graph.hpp"

namespace wpe::processing {

// A word consists of the two bases at either end of the extra interval.
// Use the same key for the reverse complement. A one-base interval has
// that one observation at all four positions, not four observations.
constexpr unsigned pairs = 4 * 4;
constexpr unsigned words = pairs * pairs;
constexpr unsigned signatures = pairs + (words - pairs) / 2;

static inline unsigned signature(unsigned a, unsigned b, unsigned c, unsigned d) {
    const auto pack = [](unsigned i, unsigned j) { return 4 * i + j; };
    const unsigned f = pairs * pack(a, b) + pack(c, d);
    const unsigned r = pairs * pack(3 - d, 3 - c) + pack(3 - b, 3 - a);
    return std::min(f, r);
}

struct Junction {
    vector<u32> path;                   // less abundant alternative
    vector<pair<unsigned, size_t>> keys; // signature and number of alignments
    bool skipped;                       // does this alternative lack the tract?
    long double fraction;
};

// An edge belongs to the principal spelling only if it wins uniquely at
// both its ends. This gives disjoint directed paths and cycles. Indexing
// in word coordinates lets many short skips cross a long gene without
// repeatedly spelling the gene, even when the skips are nested.
struct Trails {
    struct Point {
        u32 next = UINT32_MAX, root = UINT32_MAX;
        u64 offset = 0;
    };
    const Graph& g;
    vector<Point> site;
    vector<u32> degree;
    std::unordered_map<u32, u64> cycle;

    template <class Weight>
    Trails(const Graph& graph, Weight weight) : g(graph), site(g.nx.size()), degree(g.nx.size()) {
        for (u32 u = 0; u < site.size(); ++u) {
            double best = 0;
            for (u32 v : g.nx[u]) {
                const double w = weight(u, v);
                if (!w) continue;
                ++degree[u];
                if (w > best) { best = w; site[u].next = v; }
                else if (w == best) site[u].next = UINT32_MAX;
            }
        }
        for (u32 u = 0; u < site.size(); ++u) {
            const u32 v = site[u].next;
            if (v != UINT32_MAX && (site[v ^ 1].next != (u ^ 1) || g.hop(u, v)))
                site[u].next = UINT32_MAX;
        }
        auto walk = [&](u32 start) {
            u64 dist = 0;
            u32 u = start;
            while (u != UINT32_MAX && site[u].root == UINT32_MAX) {
                site[u].root = start;
                site[u].offset = dist;
                dist += g.nk(u);
                u = site[u].next;
            }
            if (u == start) cycle.emplace(u, dist);
        };
        for (u32 u = 0; u < site.size(); ++u)
            if (site[u ^ 1].next == UINT32_MAX) walk(u);
        for (u32 u = 0; u < site.size(); ++u)
            if (site[u].root == UINT32_MAX) walk(u);
    }

    void append(vector<u8>& s, u32 u, int start, size_t stop) const {
        const u64 a = g.S.off[u >> 1], b = g.S.off[(u >> 1) + 1];
        for (u64 i = start; i < b - a && s.size() < stop; ++i)
            s.push_back((u & 1) ? 3 - g.S.base(b - i - 1) : g.S.base(a + i));
    }
    vector<u8> prefix(u32 u, size_t stop) const {
        vector<u8> s;
        append(s, u, g.nk(u), stop);
        while (s.size() < stop) {
            u = site[u].next;
            if (u == UINT32_MAX) throw std::logic_error("short principal spelling");
            append(s, u, K - 1, stop);
        }
        return s;
    }

    // Include the shared K-1 letters at each port. A single excision must
    // explain the entire difference. Only need the shorter spelling and
    // up to one dinucleotide beyond its length from either end of the other.
    bool locate(Junction& z) const {
        const auto& path = z.path;
        const u32 u = path.front(), v = path.back();
        if (u == v || site[u].root != site[v].root) return false;
        const u64 begin = site[u].offset + g.nk(u);
        u64 end = site[v].offset;
        if (end < begin) {
            const auto it = cycle.find(site[u].root);
            if (it == cycle.end()) return false;
            end += it->second;
        }
        vector<u8> weak;
        append(weak, u, g.nk(u), SIZE_MAX);
        for (size_t i = 1; i + 1 < path.size(); ++i) append(weak, path[i], K - 1, SIZE_MAX);
        const size_t m = end - begin + (K - 1), w = weak.size();
        if (w == m) return false;
        z.skipped = w < m;
        const size_t n = std::min(w, m), d = std::max(w, m) - n;
        const auto l = prefix(u, std::min(m, n + 2));
        const auto r = prefix(v ^ 1, std::min(m, n + 2));
        size_t first = n, last = 0;
        while (last < n && weak[last] == l[last]) ++last;
        while (first && weak[w - 1 - (n - first)] == 3 - r[n - first]) --first;
        if (first > last) return false;
        array<size_t, words> count{};
        const size_t delta = d > 1;
        for (size_t j = first; j <= last; ++j) {
            const auto k = z.skipped ? signature(l[j], l[j + delta], 3 - r[n - j + delta], 3 - r[n - j])
                                     : signature(weak[j], weak[j + delta], weak[j + d - 1 - delta], weak[j + d - 1]);
            ++count[k];
        }
        for (unsigned k = 0; k < words; ++k)
            if (count[k]) z.keys.emplace_back(k, count[k]);
        return true;
    }

    template <class Weight>
    vector<Junction> junctions(Weight weight) const {
        vector<Junction> found;
        for (u32 u = 0; u < site.size(); ++u) {
            if (site[u].next == UINT32_MAX || degree[u] < 2) continue;
            for (u32 v : g.nx[u]) {
                if (v == site[u].next || !weight(u, v) || g.hop(u, v)) continue;
                Junction z;
                auto& path = z.path;
                path.push_back(u);
                u32 h = v;
                while (h != u && degree[h] == 1 && degree[h ^ 1] == 1) {
                    path.push_back(h);
                    u32 next = UINT32_MAX;
                    for (u32 x : g.nx[h]) if (weight(h, x)) next = x;
                    if (g.hop(h, next)) { h = u; break; }
                    h = next;
                }
                const u32 p = path.back() ^ 1, q = h ^ 1;
                if (h == u || site[q].next == UINT32_MAX || site[q].next == p) continue;
                // Both orientations have the same physical flanks. Take one.
                if (std::make_pair(u, v) > std::make_pair(q, p)) continue;
                path.push_back(h);
                if (!locate(z)) continue;
                const auto a = std::min(weight(u, v), weight(q, p));
                const auto b = std::min(weight(u, site[u].next), weight(q, site[q].next));
                z.fraction = (long double)a / (a + b);
                found.push_back(std::move(z));
            }
        }
        return found;
    }
};

// Latent excision positions have equal prior weight. Alternate fractional
// counts and a Dirichlet-half predictive update until their joint objective
// no longer increases. The denominator is constant after the first pass:
// every event contributes one unit irrespective of its number of placements.
struct Register {
    using Table = array<array<long double, words>, 2>;
    Table previous{}, counts{};

    static long double mass(const Table& a, const Junction& z) {
        long double s = 0;
        for (auto [k, n] : z.keys) s += n * (a[z.skipped][k] + 0.5L);
        return s;
    }
    explicit Register(const vector<Junction>& events) {
        long double best = -std::numeric_limits<long double>::infinity();
        for (;;) {
            Table next{};
            for (const auto& z : events) {
                const auto s = mass(counts, z);
                for (auto [k, n] : z.keys)
                    next[z.skipped][k] += n * (counts[z.skipped][k] + 0.5L) / s;
            }
            long double score = 0;
            for (const auto& row : next) for (auto x : row) score += 0.5L * std::log(x + 0.5L);
            for (const auto& z : events) score += std::log(mass(next, z));
            if (score <= best) break;
            previous = counts;
            counts = next;
            best = score;
        }
    }

    // Background alternatives are exchangeable in direction. Compare the
    // fair coin with a Jeffreys mixture for each distinct boundary word.
    // Prior: one asymmetric word in expectation among the reverse-complement
    // orbits (16 fixed words and 120 two-word orbits). Only the excess of
    // low-current retentions, not the symmetric background, is processing.
    long double excess(const Junction& z) const {
        const auto s = mass(previous, z);
        long double signal = 0, total = 0;
        for (auto [k, n] : z.keys) {
            const auto self = n * (previous[0][k] + 0.5L) / s;
            const auto a = (counts[0][k] - self) + 0.5L;
            const auto b = counts[1][k] + 0.5L;
            const auto gain = std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b)
                            - std::log(std::acos(-1.L)) + (a + b - 1) * std::log(2.L);
            signal += n * std::max(0.L, a - b) / (1 + (signatures - 1) * std::exp(-gain));
            total += n * a;
        }
        return signal / total;
    }
};

// Estimate the mean retention fraction per junction, not per supporting
// read. This is the prior supply for the contact problem, fitted before
// any decisions about the ends of a molecule.
template <class Weight>
static inline long double supply(const Graph& g, Weight weight) {
    const auto events = Trails(g, weight).junctions(weight);
    const Register model(events);
    long double rate = 0;
    size_t n = 0;
    for (const auto& z : events) {
        if (z.skipped) continue;
        rate += model.excess(z) * z.fraction;
        ++n;
    }
    return n ? rate / n : 0;
}

// The observations at a fork are ordered Bernoulli outcomes: x on the
// weaker spelling out of n. The prior chance of processing alone is p.
// In that case all n observations have retention probability t. Otherwise
// a fraction f are supplied by an independent RNA. Give f a Jeffreys prior,
// conditioned on at least one independent observation, and let the remaining
// molecules retain their tract at the same rate t.
//
// Each other junction contributes one fractional Bernoulli trial for t,
// weighted by its inferred processing probability. This prevents deep loci
// from deciding a library's prior and, importantly, propagates uncertainty
// when even the expected number of precursor events is small. The beta
// posterior for t has shape (total+1/2, expected-total+1/2).
static inline long double expression(u64 x, u64 n, long double total,
                                     long double expected, long double p) {
    if (!x || x >= n || !(expected >= total && total >= 0) || !(p >= 0 && p <= 1))
        throw std::logic_error("invalid branch evidence");
    if (!p) return 1;
    if (p == 1) return 0;
    const auto a = total + 0.5L, sum = expected + 1;
    // Divide out B(a+x,b+n-x)/B(a,b), the integrated processing likelihood.
    // k independent copies have choose(x,k) assignments and an integrated
    // prevalence factor B(1/2+k,1/2+n-k)/B(1/2,1/2). Recur by their ratio
    // and rescale both hypotheses together. Remove k=0 by conditioning.
    const auto zero = std::exp(std::lgamma(n + 0.5L) - std::lgamma(n + 1.L)
                               - 0.5L * std::log(std::acos(-1.L)));
    long double unit = 1, step = zero, present = 0;
    for (u64 k = 1; k <= x; ++k) {
        step *= (x - k + 1.L) / k * ((k - 0.5L) / (n - k + 0.5L))
              * ((sum + (n - k)) / (a + (x - k)));
        if (step > 1) { unit /= step; present /= step; step = 1; }
        present += step;
    }
    const auto independent = (1 - p) * present;
    return independent / (independent + p * (1 - zero) * unit);
}

// Re-estimate on the graph after partitioning; a boundary can remove a
// flank. Exact insertion alternatives use the measured boundary word. A
// shorter alternative is not a retention. For other corridors (including
// terminal branches), marginalize the missing word under the frequency
// among all minority ports. Do not alter the evidence used for phasing.
template <class Weight, class Assign>
static inline void assign_branches(const Graph& g, Weight weight, Assign assign) {
    const Trails trails(g, weight);
    const auto events = trails.junctions(weight);
    const Register model(events);
    struct Weights { long double n = 0, sum = 0; } suffix;
    vector<Weights> prefix(events.size());
    vector<long double> prior(events.size());
    long double expected = 0, total = 0, occupied = 0;
    auto key = [](u32 i, u32 j) { return ((u64)i << 32) | j; };
    vector<u64> named;
    for (size_t i = 0; i < events.size(); ++i) {
        const auto& z = events[i];
        const auto& a = z.path;
        const auto out = key(a.front(), a[1]), back = key(a.back() ^ 1, a[a.size() - 2] ^ 1);
        named.push_back(out);
        if (back != out) named.push_back(back);
        prefix[i] = {expected, total};
        if (z.skipped) continue;
        prior[i] = model.excess(z);
        expected += prior[i];
        total += prior[i] * z.fraction;
        occupied += prior[i] * (1 + (out != back));
    }
    auto allocate = [&](const vector<u32>& path, u64 x, u64 y, Weights rate, long double p) {
        const auto q = expression(x, x + y, rate.sum, rate.n, p);
        if (q < 1 - q) assign(path);
    };
    std::sort(named.begin(), named.end());
    for (size_t i = events.size(); i--;) {
        const auto& z = events[i];
        if (z.skipped) continue;
        const auto& a = z.path;
        const auto u = a.front(), v = a.back() ^ 1;
        const auto x = std::min(weight(u, a[1]), weight(v, a[a.size() - 2] ^ 1));
        const auto y = std::min(weight(u, trails.site[u].next), weight(v, trails.site[v].next));
        // Leave this junction's observed fraction out of its contribution.
        const auto p = prior[i];
        const Weights rate{prefix[i].n + suffix.n, prefix[i].sum + suffix.sum};
        suffix.n += p;
        suffix.sum += p * z.fraction;
        allocate(a, (u64)x, (u64)y, rate, p);
    }
    vector<double> peak(g.nx.size());
    size_t ports = 0;
    for (u32 u = 0; u < g.nx.size(); ++u) {
        if (trails.degree[u] < 2) continue;
        for (u32 v : g.nx[u]) peak[u] = std::max(peak[u], weight(u, v));
        for (u32 v : g.nx[u]) {
            const auto w = weight(u, v);
            if (w > 0 && w < peak[u]) ++ports;
        }
    }
    if (!occupied || !ports) return;
    const auto prior_port = occupied / ports;
    for (u32 u = 0; u < g.nx.size(); ++u) {
        if (!peak[u]) continue;
        for (u32 v : g.nx[u]) {
            const auto w = weight(u, v);
            if (!w || w >= peak[u]) continue;
            if (std::binary_search(named.begin(), named.end(), key(u, v))) continue;
            vector<u32> path{u, v};
            u32 h = v;
            while (h != u && trails.degree[h] == 1 && trails.degree[h ^ 1] == 1) {
                for (u32 a : g.nx[h]) if (weight(h, a)) { h = a; break; }
                path.push_back(h);
            }
            const auto a = h ^ 1, b = path[path.size() - 2] ^ 1;
            const auto back = weight(a, b);
            const bool dual = back < peak[a];
            if (dual && std::make_pair(a, b) < std::make_pair(u, v)) continue;
            allocate(path, (u64)(dual ? std::min(w, back) : w),
                     (u64)(dual ? std::min(peak[u], peak[a]) : peak[u]), {expected, total}, prior_port);
        }
    }
}

} // namespace wpe::processing
