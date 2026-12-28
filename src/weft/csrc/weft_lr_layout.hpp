
// De novo assembly of long transcript reads on locus pseudo-genomes: every read is laid out on one linear sequence per locus,
// shared exons are polished by all molecules that carry them, and transcripts are the paths that credible molecules take. All
// error, length and noise scales are measured on the sample.
#pragma once
#include "weft_lr_aligner.hpp"
#include "weft_lr_consensus.hpp"
#include "weft_lr_sync.hpp"
#include <type_traits>
#include <unordered_set>
namespace wl {

struct Cfg {
    int threads = 16;
    double eps = 0.0;
    int D = 0;
    int k = 0, w = 0;
    int verbose = 0;
    string dbg;
    int mlcap = 40;
    int mlround = 20;
    int chim = 1;
    int rounds = 4;
    bool stranded = false;
};

struct Edge {
    uint32_t i, j;
    uint8_t flip;
};
struct Iso {
    int locus;
    string seq;
    int n_own = 0, n_abs = 0;
    int64_t vt = 0, vo = 0;
    bool sharp_5p = false, sharp_3p = false;
};

// colinear chain of seed hits between two reads with gap costs; returns covered bases on q and t
struct ChainStep {
    double score, upper;
    int prev;
};
template<bool Ordered = false>
static bool pair_chain(vector<pair<int, int>>& h, int k, int& nsup, int& cq, int& ct, int& nisl, int& nbase, int* qlo = nullptr,
                       int* qhi = nullptr, int* tlo = nullptr, int* thi = nullptr, vector<ChainStep>* scratch = nullptr) {
    if constexpr (!Ordered) {
        std::sort(h.begin(), h.end());
        h.erase(std::unique(h.begin(), h.end()), h.end());
    }
    int n = (int)h.size();
    if (n < 3) return false;
    vector<ChainStep> local;
    auto& f = scratch ? *scratch : local;
    f.resize(n);
    int b = 0;
    for (int i = 0; i < n; ++i) {
        double best = k;
        int prev = -1;
        for (int j = i - 1; j >= 0 && j >= i - 150; --j) {
            // Earlier transitions have nonnegative cost and gain at most k.
            if (f[j].upper + k <= best) break;
            int dq = h[i].first - h[j].first, dt = h[i].second - h[j].second;
            if (dq <= 0 || dt <= 0) continue;
            double s = f[j].score + std::min(k, std::min(dq, dt)) - gapcost(std::abs(dq - dt));
            if (s > best) { best = s; prev = j; }
        }
        if (!i || best > f[b].score) b = i;
        f[i] = {best, b == i ? best : f[b].score, prev};
    }
    nsup = nisl = 1;
    cq = nbase = k;
    int first = b;
    // Span and support are integer sums. Accumulate them on traceback,
    // without materializing or reversing a chain for every candidate.
    for (int j = f[first].prev; j >= 0; j = f[first].prev) {
        int dq = h[first].first - h[j].first, dt = h[first].second - h[j].second;
        int g = std::abs(dq - dt), mn = std::min(dq, dt);
        ++nsup;
        if (g || mn > k) ++nisl;
        nbase += std::min(k, mn);
        cq += mn <= 250 && g <= 20 + mn / 5 ? mn : std::min(k, mn);
        first = j;
    }
    ct = cq;
    if (qlo) {
        *qlo = h[first].first;
        *qhi = h[b].first + k;
        *tlo = h[first].second;
        *thi = h[b].second + k;
    }
    return true;
}

struct Locus {
    vector<uint32_t> rid;
    vector<uint8_t> flip;
};

struct Itv {
    int lo, hi;
    uint8_t p_end_l;  // partner starts near its own 5' end (valid right-arm chimera partner)
    uint8_t p_end_r;  // partner ends near its own 3' end (valid left-arm chimera partner)
};
// The chimera test uses only within-read counts, not the order of partners.
// Keep outgoing overlaps grouped by query. Count and scatter their other
// halves once, instead of sorting the entire two-sided overlap graph.
// A split changes sample size, rank and eligibility but not the geometry
// of an unchanged pair. Cache chain statistics, never the decision itself.
// Endpoints, support and covered span are bounded by molecule length.
template<class Pos>
struct Overlaps {
    struct Span {
        uint32_t a, b;
        static Span pack(int lo, int hi, uint8_t left, uint8_t right) {
            return {((uint32_t)lo << 1) | left, ((uint32_t)hi << 1) | right};
        }
        Itv unpack() const { return {int(a >> 1), int(b >> 1), uint8_t(a & 1), uint8_t(b & 1)}; }
    };
    struct Link {
        uint32_t j;
        Pos qlo, qhi, tlo, thi, islands, bases, covered;
        uint8_t flip, ends;
        Itv here() const { return {int(qlo), int(qhi), uint8_t(ends & 1), uint8_t((ends >> 1) & 1)}; }
        Span there() const { return Span::pack(tlo, thi, (ends >> 2) & 1, (ends >> 3) & 1); }
    };
    struct Arena {
        vector<std::unique_ptr<Link[]>> pages;
        Link* ptr = nullptr;
        size_t room = 0;
        Link* reserve(size_t n) {
            if (room < n) {
                // Allocation grain only; no limit on the total number of links.
                room = std::max(n, (1UL << 20) / sizeof(Link));
                pages.emplace_back(new Link[room]);
                ptr = pages.back().get();
            }
            return ptr;
        }
        void advance(size_t n) { ptr += n; room -= n; }
    };
    struct Row {
        Link* links = nullptr;
        unsigned short count = 0, saved = 0, capacity = 0;
        void save(vector<Link>& batch, unsigned n, Arena& arena) {
            saved = (unsigned short)batch.size();
            count = (unsigned short)n;
            if (saved > capacity) {
                links = arena.reserve(saved);
                arena.advance(saved);
                capacity = saved;
            }
            if (saved) std::copy(batch.begin(), batch.end(), links);
        }
    };
    vector<Arena> pool;
    vector<Row> rows;
    vector<size_t> offset;
    vector<Span> incoming;
    Overlaps(size_t n, int nt) : pool(nt), rows(n) {}
    // Map only identities that survived intact. The children have fresh
    // source indices and must generate all their chains from scratch.
    void reorder(const vector<Read>& R) {
        vector<Row> dst(R.size());
        vector<uint32_t> map(rows.size(), UINT32_MAX);
        for (size_t i = 0; i < R.size(); ++i) {
            size_t x = R[i].source;
            if (x >= map.size()) continue;
            dst[i] = rows[x];
            map[x] = (uint32_t)i;
        }
        rows.swap(dst);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < R.size(); ++i) {
            Row& row = rows[i];
            unsigned n = 0;
            for (unsigned z = 0; z < row.saved; ++z) {
                Link v = row.links[z];
                v.j = map[v.j];
                if (v.j != UINT32_MAX) row.links[n++] = v;
            }
            row.count = 0;
            row.saved = (unsigned short)n;
        }
    }
    void scatter() {
        offset.assign(rows.size() + 1, 0);
        for (auto& r : rows)
            for (unsigned k = 0; k < r.count; ++k) ++offset[r.links[k].j + 1];
        std::partial_sum(offset.begin(), offset.end(), offset.begin());
        incoming.resize(offset.back());
        for (auto& r : rows)
            for (unsigned k = 0; k < r.count; ++k) {
                const Link& e = r.links[k];
                incoming[--offset[e.j + 1]] = e.there();
            }
        for (size_t i = 0; i < rows.size(); ++i) offset[i] = offset[i + 1];
        offset.back() = incoming.size();
    }
    size_t degree(size_t i) const { return rows[i].count + offset[i + 1] - offset[i]; }
    template<class Visit> void visit(size_t i, Visit fn) const {
        const Row& r = rows[i];
        for (unsigned k = 0; k < r.count; ++k) fn(r.links[k].here());
        for (size_t j = offset[i]; j < offset[i + 1]; ++j) fn(incoming[j].unpack());
    }
};
// a molecule is a chimera when many overlaps end and many begin at one point and (almost) none runs across it
struct ChimSplit {
    uint32_t r;
    int l_end, r_beg;
};
template<class Pos>
static vector<ChimSplit> find_chimeras(const vector<Read>& R, const Overlaps<Pos>& ov, int margin) {
    // Empirically calibrate the non-chimeric interior spanning fraction.
    vector<double> mid_span_fracs(R.size(), -1);
#pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < R.size(); ++i) {
        const int n = (int)ov.degree(i), L = (int)R[i].size();
        if (n >= 4 && L >= 240) {
            int mid = L / 2, nsp = 0;
            ov.visit(i, [&](Itv x) { nsp += x.lo < mid - margin && x.hi > mid + margin; });
            mid_span_fracs[i] = (double)nsp / (double)n;
        }
    }
    mid_span_fracs.erase(std::remove(mid_span_fracs.begin(), mid_span_fracs.end(), -1.0), mid_span_fracs.end());
    double s0 = 0.50;
    if (mid_span_fracs.size() >= 10) {
        std::nth_element(mid_span_fracs.begin(), mid_span_fracs.begin() + mid_span_fracs.size() / 2,
                         mid_span_fracs.end());
        s0 = std::max(0.25, std::min(0.80, mid_span_fracs[mid_span_fracs.size() / 2]));
    }
    const double c0 = 0.02, prior = std::log(10.0);
    const double a = std::log(s0 / c0), b = std::log((1.0 - s0) / (1.0 - c0));
    vector<ChimSplit> split(R.size());
#pragma omp parallel
    {
        vector<Itv> iv;
        vector<int> lo, hi;
#pragma omp for schedule(dynamic, 64)
        for (size_t i = 0; i < R.size(); ++i) {
            const int n = (int)ov.degree(i);
            if (n < 6) continue;
            iv.clear(); lo.clear(); hi.clear();
            iv.reserve(n); lo.reserve(n); hi.reserve(n);
            ov.visit(i, [&](Itv z) { iv.push_back(z); lo.push_back(z.lo); hi.push_back(z.hi); });
            std::sort(lo.begin(), lo.end());
            std::sort(hi.begin(), hi.end());
            double best = 1e18;
            int bp = -1;
            const int L = (int)R[i].size();
            int last = -1000;
            for (int p0 : hi) {
                if (p0 - last < 10) continue;
                last = p0;
                int p = p0 + margin / 2;
                if (p < 100 || p > L - 100) continue;  // left: hi<=p+margin ; right: lo>=p-margin
                int nl = (int)(std::upper_bound(hi.begin(), hi.end(), p + margin) - hi.begin()),
                    nr = (int)(lo.end() - std::lower_bound(lo.begin(), lo.end(), p - margin));
                int sp = n - nl - nr;
                if (sp < 0) sp = 0;
                // Each arm count is bounded above by its full flank count.
                const int possible = std::min(nl, nr);
                if (possible < 3 || sp >= possible || (sp >= 4 && sp * 10 >= possible)) continue;
                // Require genuinely disjoint arm-spanning overlap support on BOTH sides of the breakpoint
                // (prevents unrelated reads sharing a diverged internal repeat from splitting inside the repeat!).
                const int l_reach = p / 2;
                const int r_reach = p + (L - p) / 2;
                const int min_l_span = std::min(150, std::max(80, p / 2));
                const int min_r_span = std::min(150, std::max(80, (L - p) / 2));
                int nl_arm = 0, nr_arm = 0;
                for (const Itv& z : iv) {
                    const int zlo = z.lo, zhi = z.hi, zlen = zhi - zlo;
                    if (zhi <= p + margin && zlo <= l_reach && zlen >= min_l_span && z.p_end_r) ++nl_arm;
                    if (zlo >= p - margin && zhi >= r_reach && zlen >= min_r_span && z.p_end_l) ++nr_arm;
                }
                int m = std::min(nl_arm, nr_arm);
                if (m < 3 || sp >= m || (sp >= 4 && sp * 10 >= m)) continue;
                double llr = sp * a + m * b + prior;
                if (llr < best) {
                    best = llr;
                    bp = p;
                }
            }
            if (best < 0) {
                // Trim unanchored junction / internal poly(A) linker cleanly between anchored left end and right start.
                int max_l = 0, min_r = L;
                for (const Itv& z : iv) {
                    if (z.hi <= bp + margin && z.hi > max_l) max_l = z.hi;
                    if (z.lo >= bp - margin && z.lo < min_r) min_r = z.lo;
                }
                int l_end = (max_l >= 100 && max_l <= bp + margin) ? std::min(bp, max_l) : bp;
                int r_beg = (min_r <= L - 100 && min_r >= bp - margin) ? std::max(bp, min_r) : bp;
                if (l_end > r_beg) { int mid_b = (l_end + r_beg) / 2; l_end = mid_b; r_beg = mid_b; }
                split[i] = {(uint32_t)i, l_end, r_beg};
            }
        }
    }
    split.erase(std::remove_if(split.begin(), split.end(), [](const ChimSplit& z) { return !z.l_end; }), split.end());
    return split;
}
template<class Slot, class Pos>
static vector<Locus> cluster_reads(const vector<Read>& R, const Cfg& cf, int k, int w,
                                   const SeedTable<Slot, Pos>& index, Overlaps<Pos>& ov,
                                   vector<ChimSplit>* chim = nullptr) {
    const size_t N = R.size();
    Timer tm;
    const int HUB = 64, TOP = chim ? 24 : 10;
    const int cmin = 3;  // candidate pre-filter only; the decision is the expected number of chance chains below
    vector<std::array<float, 4>> comp(N);
    vector<float> hrun_p(N, 0.25f);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        std::array<float, 4> c{0, 0, 0, 0};
        const string seq = R[i].seq();
        const int len = (int)seq.size();
        for (char a : seq) {
            int b = b2i(a);
            if (b >= 0) ++c[b];
        }
        float t = c[0] + c[1] + c[2] + c[3];
        for (int b = 0; b < 4; ++b) c[b] /= std::max(1.f, t);
        comp[i] = c;
        // Period 1..6 autocorrelation: homopolymer and short-tandem-repeat reads have elevated chance-match rates.
        float p_same = 0.25f;
        for (int lag = 1; lag <= 6; ++lag) {
            int same = 0, total = len - lag;
            if (!R[i].plain) {
                for (int p = lag; p < len; ++p) same += seq[p] == seq[p-lag];
            } else {
                total = 0;
                for (int p = lag; p < len; ++p) {
                    if (seq[p] == 'N' || seq[p-lag] == 'N') continue;
                    ++total;
                    same += seq[p] == seq[p-lag];
                }
            }
            if (total > 0) p_same = std::max(p_same, (float)same / (float)total);
        }
        hrun_p[i] = p_same;
    }
    const double lpair = 2 * std::log((double)N) - std::log(2.0) - std::log(0.01);
    // Expected chance colinear islands given base composition AND Markov-1 homopolymer correlation; accept below 0.01
    auto pair_ok = [&](size_t i, size_t j, int m, int B) {
        double p = 0, q = 0;
        for (int b = 0; b < 4; ++b) {
            p += (double)comp[i][b] * comp[j][b];
            q += (double)comp[i][b] * comp[j][3 - b];
        }
        double p_run = std::min(0.95, std::sqrt((double)hrun_p[i] * (double)hrun_p[j]));
        double peff = std::max(std::max(p, q), p_run);
        return lpair + m * std::log(std::max(1.0, (double)index.rows[i].count * index.rows[j].count * w)) - 2 * std::lgamma(m + 1.0) +
                   B * std::log(std::min(0.99, peff)) <
               0;
    };
    vector<vector<Edge>> TE(cf.threads);
    using Link = typename Overlaps<Pos>::Link;
    const double survival = std::pow(1 - cf.eps, 2.0 * k);
    const double island = std::pow(0.9, 0.5 * k);
#pragma omp parallel num_threads(cf.threads)
    {
        int tid = omp_get_thread_num();
        // At most one vote per occurrence and partner. The two counts
        // each fit in a read coordinate; incrementing one cannot affect
        // the other, even when the word appears in both orientations.
        using Counts = std::conditional_t<sizeof(Pos) == 2, uint32_t, uint64_t>;
        constexpr unsigned bits = std::numeric_limits<Pos>::digits;
        vector<Counts> votes(N, 0);
        typename SeedTable<Slot, Pos>::Ordered ordered;
        vector<ChainStep> chain;
        vector<uint32_t> touched;
        auto& out = TE[tid];
        auto& arena = ov.pool[tid];
        vector<Link> batch;
        vector<uint64_t> cd;
        vector<pair<int, int>> h;
#pragma omp for schedule(dynamic, 64)
        for (size_t i = 0; i < N; ++i) {
            size_t n_touched = 0;
            // In the main clustering pass (!chim), R is sorted longest first, so any j with
            // R[j].size() * 3 > R[i].size() * 5 cannot satisfy ct >= 0.60 * Lj (since ct <= Li).
            // Skip length-ineligible partners before counting toward HUB so deep longer isoforms never starve shorter ones.
            uint32_t rmin = 0;
            if (!chim) {
                size_t lo_b = 0, hi_b = i;
                const size_t lim5 = R[i].size() * 5;
                while (lo_b < hi_b) {
                    size_t mid = lo_b + (hi_b - lo_b) / 2;
                    if (R[mid].size() * 3 > lim5) lo_b = mid + 1;
                    else hi_b = mid;
                }
                rmin = static_cast<uint32_t>(lo_b);
            }
            const auto& ri = index.rows[i];
            // One scratch word after the largest possible list lets a
            // duplicate write the next free slot without committing it.
            size_t space = std::min(i, (size_t)ri.shared * HUB) + 1;
            if (space > touched.size()) touched.resize(space);
            for (size_t x = ri.start; x < ri.start + ri.shared; ++x) {
                Slot key = index.hits.key[x];
                const auto lo = index.post.begin() + (key >> 1);
                const auto end = index.post.begin() + index.limit(key >> 1);
                auto it = rmin ? std::lower_bound(lo, end, (Slot)rmin << 1) : lo;
                int c = 0;
                Slot prev = SeedTable<Slot, Pos>::absent;
                for (; it != end && c < HUB; ++it) {
                    Slot j = *it >> 1;
                    if (j >= i) break;
                    if (j == prev) continue;
                    prev = j;
                    ++c;
                    bool rev = (*it ^ key) & 1;
                    if (cf.stranded && rev) continue;
                    Counts count = votes[j];
                    touched[n_touched] = (uint32_t)j;
                    n_touched += count == 0;
                    votes[j] = count + (Counts(1) << (rev * bits));
                }
            }
            cd.clear();
            for (size_t z = 0; z < n_touched; ++z) {
                uint32_t j = touched[z];
                uint32_t a = (Pos)votes[j], b = (Pos)(votes[j] >> bits);
                uint32_t m = std::max(a, b);
                if ((int)m >= cmin) {
                    uint8_t fl = (uint8_t)(b > a);
                    // In unstranded mode, never link reads whose detected poly(A)/poly(T) tail orientations disagree!
                    bool tail_ok = cf.stranded || R[i].tail == 0 || R[j].tail == 0 ||
                                   ((fl ? -R[i].tail : R[i].tail) == R[j].tail);
                    // Read lengths are int-bounded: use the high 31 bits
                    // for descending votes, followed by rank and strand.
                    if (tail_ok) cd.push_back((uint64_t(INT32_MAX - m) << 33) | (uint64_t(j) << 1) | fl);
                }
                votes[j] = 0;
            }
            if (cd.empty()) {
                if (chim) ov.rows[i].count = ov.rows[i].saved = 0;
                continue;
            }
            if ((int)cd.size() > TOP) {
                std::nth_element(cd.begin(), cd.begin() + TOP, cd.end());
                std::sort(cd.begin(), cd.begin() + TOP);
                if (chim) cd.resize(TOP);
            } else {
                std::sort(cd.begin(), cd.end());
            }
            int linked = 0;
            bool saw_divergent_fork = false;
            const int Li = (int)R[i].size();
            const auto& row = ov.rows[i];
            batch.clear();
            unsigned passed = 0;
            for (size_t ci = 0; ci < cd.size(); ++ci) {
                if ((int)ci == TOP) {
                    if (linked || !saw_divergent_fork) break;
                    // Keep up to TOP additional nearest-length candidates after the top-vote TOP:
                    // only inspected if all top-vote candidates fail the 60% mutual-overlap check (e.g. a deep
                    // alternative-first-exon isoform whose shared tail votes go to a longer parent).
                    // All earlier reads are at least as long as this one.
                    auto cmp_len = [&](uint64_t a, uint64_t b) {
                        size_t da = R[(uint32_t)(a >> 1)].size(), db = R[(uint32_t)(b >> 1)].size();
                        return da != db ? da < db : a < b;
                    };
                    const int extra = std::min<int>((int)cd.size() - TOP, TOP);
                    if ((int)cd.size() > TOP + extra) {
                        std::nth_element(cd.begin() + TOP, cd.begin() + TOP + extra, cd.end(), cmp_len);
                        cd.resize(TOP + extra);
                    }
                    std::sort(cd.begin() + TOP, cd.end(), cmp_len);
                }
                uint32_t j = (uint32_t)(cd[ci] >> 1);
                uint8_t fl = cd[ci] & 1;
                const int Lj = (int)R[j].size();
                Link z{};
                unsigned r = 0;
                while (r < row.saved && (row.links[r].j != j || row.links[r].flip != fl)) ++r;
                if (r < row.saved) z = row.links[r];
                else {
                    z.j = j;
                    z.flip = fl;
                    index.anchors(i, j, fl, Li, ordered);
                    ordered.take(h);
                    int ns = 0, cq = 0, ct = 0, mi = 0, mb = 0;
                    int qlo = 0, qhi = 0, tlo = 0, thi = 0;
                    if (pair_chain<true>(h, k, ns, cq, ct, mi, mb, &qlo, &qhi, &tlo, &thi, &chain) &&
                        ns >= cmin && !(ns < cq / (double)w * survival * island)) {
                        const int term_tol = std::max(120, 2 * (int)(20 + 200 * cf.eps));
                        bool i_starts = qlo <= term_tol, i_ends = Li - qhi <= term_tol;
                        bool j_starts = tlo <= term_tol, j_ends = Lj - thi <= term_tol;
                        z.qlo = fl ? Li - qhi : qlo;
                        z.qhi = fl ? Li - qlo : qhi;
                        z.tlo = tlo;
                        z.thi = thi;
                        z.ends = (fl ? j_ends : j_starts) | ((fl ? j_starts : j_ends) << 1) |
                                 (i_starts << 2) | (i_ends << 3);
                        z.islands = mi;
                        z.bases = mb;
                        z.covered = cq;  // pair_chain adds the same lengths on both sides
                    }
                }
                bool valid = z.islands && pair_ok(i, j, z.islands, z.bases);
                if (chim) {
                    batch.push_back(z);
                    if (valid) std::swap(batch[passed++], batch.back());
                    continue;
                }
                if (!valid) continue;
                int qlo = fl ? Li - z.qhi : z.qlo, qhi = fl ? Li - z.qlo : z.qhi;
                int tlo = z.tlo, thi = z.thi, mb = z.bases, cq = z.covered, ct = z.covered;
                // Anti-chimera bridging theorem: for any two-gene chimera C = A + B, min(ov(A,C), ov(B,C)) <= 0.5*|C|.
                // Requiring mutual overlap >= 60% of both reads (ct >= 0.60*Lj, cq >= 0.60*Li) blocks any single unsplit
                // two-molecule chimera from bridging two genes while chaining truncated reads via intermediate neighbors.
                const bool left_fork  = (std::min(qlo, tlo) > 120);
                const bool right_fork = (std::min(Li - qhi, Lj - thi) > 120);
                // Trigger the nearest-length fallback only when read i shares a genuine alignment with a longer
                // isoform j that diverges at an exon boundary (left_fork || right_fork), not for noisy fragments.
                const int fork_len = std::max(std::min(qlo, tlo), std::min(Li - qhi, Lj - thi));
                if (cq * 5 >= Li * 3 && ct * 5 < Lj * 3 && fork_len >= 180) saw_divergent_fork = true;
                if (cq * 5 < Li * 3 || ct * 5 < Lj * 3) continue;
                const int min_span_i = std::min(180, (Li * 3) / 4);
                const int min_span_j = std::min(180, (Lj * 3) / 4);
                if (cq < min_span_i || ct < min_span_j) continue;
                if (left_fork && right_fork && mb * 20 < 9 * std::min(Li, Lj)) continue;
                if ((left_fork || right_fork) && cq < 250) continue;
                out.push_back({(uint32_t)i, j, fl});
                ++linked;
                if (linked >= 3) break;
            }
            if (chim) ov.rows[i].save(batch, passed, arena);
        }
    }
    if (chim) {
        ov.scatter();
        *chim = find_chimeras(R, ov, (int)(20 + 200 * cf.eps));
        if (cf.verbose)
            fprintf(stderr, "[layout] overlaps=%zu chimeric molecules=%zu %.1fs\n", ov.incoming.size(), chim->size(), tm.s());
        vector<typename Overlaps<Pos>::Span>().swap(ov.incoming);
        return {};
    }
    vector<Edge> ed;
    for (auto& v : TE) ed.insert(ed.end(), v.begin(), v.end());
    std::sort(ed.begin(), ed.end(), [](const Edge& a, const Edge& b) {
        if (a.i != b.i) return a.i < b.i;
        return a.j < b.j;
    });
    vector<uint32_t> up(N), sz(N, 1);
    vector<uint8_t> uf(N, 0);
    std::iota(up.begin(), up.end(), 0u);
    auto find = [&](uint32_t x) -> pair<uint32_t, uint8_t> {
        uint32_t r = x;
        uint8_t f = 0;
        while (up[r] != r) {
            f ^= uf[r];
            r = up[r];
        }
        uint32_t y = x;
        uint8_t fy = f;
        while (up[y] != r && y != r) {
            uint32_t nx = up[y];
            uint8_t o = uf[y];
            up[y] = r;
            uf[y] = fy;
            fy ^= o;
            y = nx;
        }
        return {r, f};
    };
    size_t conf = 0;
    for (auto& e : ed) {
        auto a = find(e.i), b = find(e.j);
        if (a.first == b.first) {
            if ((a.second ^ b.second) != e.flip) ++conf;
            continue;
        }
        uint32_t ra = a.first, rb = b.first;
        if (ra > rb) std::swap(ra, rb);
        up[rb] = ra;
        uf[rb] = a.second ^ b.second ^ e.flip;
        sz[ra] += sz[rb];
    }
    // Roots are the minimum read indices. Encountering them in ascending
    // order preserves ties while avoiding a tree allocation per singleton.
    vector<Locus> L;
    vector<size_t> component(N);
    size_t single = 0;
    for (uint32_t i = 0; i < N; ++i) {
        auto [root, flip] = find(i);
        if (sz[root] == 1) { ++single; continue; }
        if (i == root) {
            component[root] = L.size();
            L.emplace_back();
            L.back().rid.reserve(sz[root]);
            L.back().flip.reserve(sz[root]);
        }
        auto& l = L[component[root]];
        l.rid.push_back(i);
        l.flip.push_back(flip);
    }
    std::stable_sort(L.begin(), L.end(), [](const Locus& a, const Locus& b) { return a.rid.size() > b.rid.size(); });
    if (cf.verbose)
        fprintf(stderr, "[layout] cmin=%d edges=%zu parity conflicts=%zu loci>=2: %zu singletons=%zu largest=%zu %.1fs\n", cmin,
                ed.size(), conf, L.size(), single, L.empty() ? 0 : L[0].rid.size(), tm.s());
    return L;
}

struct RP {
    uint32_t id;
    vector<pair<int, int>> x;
    int nm, ncol;
    int ql;
    int q0, q1;
    int8_t vt = 0, vo = 0;
};  // x: aligned blocks on the pseudo-genome
struct Pile {
    vector<std::array<float, 5>> c;
    vector<float> span;
    std::unordered_map<int, vector<pair<string, float>>> ins;
    void init(int n) {
        c.assign(n, {0, 0, 0, 0, 0});
        span.assign(n + 1, 0);
        ins.clear();
    }
    void add(const string& q, const Aln& a) {
        int qi = a.q0, ti = a.t0;
        bool prev = false;  // prev: previous column of S was aligned contiguously
        string pend;
        for (auto& o : a.c) {
            if (o.op == OM) {
                for (int z = 0; z < o.len; ++z) {
                    int b = b2i(q[qi + z]);
                    if (prev) {
                        span[ti + z] += 1;
                        if (!pend.empty()) { ins[ti + z].push_back({pend, 1.f}); }
                    }
                    pend.clear();
                    if (b >= 0) c[ti + z][b] += 1;
                    prev = true;
                }
                qi += o.len;
                ti += o.len;
            } else if (o.op == OD) {
                for (int z = 0; z < o.len; ++z) {
                    if (prev) {
                        span[ti + z] += 1;
                        if (!pend.empty()) ins[ti + z].push_back({pend, 1.f});
                    }
                    pend.clear();
                    c[ti + z][4] += 1;
                    prev = true;
                }
                ti += o.len;
            } else if (o.op == OI) {
                if (prev) pend += q.substr(qi, o.len);
                qi += o.len;
            } else if (o.op == ON) {
                ti += o.len;
                prev = false;
                pend.clear();
            } else {
                qi += o.len;
                prev = false;
                pend.clear();
            }
        }
    }
    // MAP consensus under sub/ins/del error rates
    string call(const string& S, double es, double ei, double ed, vector<int>* mp = nullptr) const {
        if (mp) mp->assign(S.size() + 1, 0);
        const double lb = std::log((1 - es - ed) / std::max(ei * 0.5, 1e-6)), ld = std::log((1 - ei) / std::max(ed, 1e-6));
        string o;
        o.reserve(S.size() + S.size() / 20);
        for (int p = 0; p < (int)S.size(); ++p) {
            auto it = ins.find(p);
            if (it != ins.end()) {
                float ni = 0;
                std::map<int, float> bl;
                for (auto& x : it->second) {
                    ni += x.second;
                    bl[(int)x.first.size()] += x.second;
                }
                float none = span[p] - ni;
                if (ni * lb > none * ld) {
                    int L = 0;
                    float w = -1;
                    for (auto& x : bl)
                        if (x.second > w) {
                            w = x.second;
                            L = x.first;
                        }
                    string z;
                    for (int y = 0; y < L; ++y) {
                        float cb[4] = {0, 0, 0, 0};
                        for (auto& x : it->second)
                            if ((int)x.first.size() == L) {
                                int b = b2i(x.first[y]);
                                if (b >= 0) cb[b] += x.second;
                            }
                        int bb = 0;
                        for (int b = 1; b < 4; ++b)
                            if (cb[b] > cb[bb]) bb = b;
                        z.push_back(I2B[bb]);
                    }
                    o += z;
                }
            }
            if (mp) (*mp)[p] = (int)o.size();
            const auto& x = c[p];
            int bb = 0;
            for (int b = 1; b < 4; ++b)
                if (x[b] > x[bb]) bb = b;
            float nb = x[0] + x[1] + x[2] + x[3];
            if (nb + x[4] <= 0) {
                o.push_back(S[p]);
                continue;
            }
            if (nb * lb >= x[4] * ld) {
                int sb = b2i(S[p]);
                if (sb >= 0 && x[sb] >= x[bb]) bb = sb;
                o.push_back(I2B[bb]);
            }
        }
        if (mp) (*mp)[S.size()] = (int)o.size();
        return o;
    }
};

struct LState {
    string S;
    vector<RP> P;
    int64_t vt = 0, vo = 0;
    int li = 0;
};
// ---- error-calibrated Poisson floor for structural events (blocks, skips, open ends, paths) ----
// Strictly non-decreasing in event support n and non-increasing in locus depth N by elementary algebra:
// single-read events (n < 2) are never credible in multi-read loci, and deep noisy loci require support
// above the 4-sigma Poisson upper tail of sequencing-error noise (p_art = clamp(0.25 * eps^2, 0.002, 0.02)).
struct Growth {
    double eps_err = 0.05;
    double error_floor_n(double N) const {
        const double p_art = std::min(0.02, std::max(0.002, 0.25 * eps_err * eps_err));
        const double mu = std::max(0.0, N) * p_art;
        return (N < 10.0) ? 2.0 : std::max(3.0, mu + 4.0 * std::sqrt(mu) + 1.0);
    }
    double preal(double n, double N) const {
        if (n < 2.0) return (N < 2.0) ? 1.0 : 0.0;
        return (n >= error_floor_n(N)) ? 1.0 : 0.0;
    }
};

static void coverage(const LState& L, vector<int>& cov) {
    cov.assign(L.S.size() + 1, 0);
    for (auto& p : L.P)
        for (auto& x : p.x) {
            ++cov[x.first];
            --cov[x.second];
        }
    for (size_t i = 1; i < cov.size(); ++i) cov[i] += cov[i - 1];
}
struct Run {
    int a, b, n;
    double N;
};
static void delete_runs(LState& L, const vector<pair<int, int>>& del, int Dj, vector<int>* kept) {
    if (del.empty()) return;
    const int SL = (int)L.S.size();
    vector<char> kill(SL + 1, 0);
    for (auto& d : del)
        for (int p = d.first; p < d.second; ++p) kill[p] = 1;
    vector<int> mp(SL + 1);
    string S;
    S.reserve(SL);
    if (kept) kept->reserve(SL);
    for (int p = 0; p < SL; ++p) {
        mp[p] = (int)S.size();
        if (!kill[p]) {
            S.push_back(L.S[p]);
            if (kept) kept->push_back(p);
        }
    }
    mp[SL] = (int)S.size();
    vector<RP> P2;
    for (auto& p : L.P) {
        vector<pair<int, int>> x;
        for (auto& g : p.x) {
            int a = mp[g.first], b = mp[g.second];
            if (b <= a) continue;
            if (!x.empty() && a - x.back().second < Dj) x.back().second = b;
            else x.push_back({a, b});
        }
        p.x.swap(x);
        if (!p.x.empty()) P2.push_back(std::move(p));
    }
    L.P.swap(P2);
    L.S.swap(S);
}
struct JMap {
    std::unordered_map<int, int> md, ma;
};
static JMap jcenters(const LState& L, int tol) {
    JMap J;  // density-peak clustering of skip ends: every end climbs to the local mode of a triangular-kernel density
    for (int w = 0; w < 2; ++w) {
        std::map<int, int> c;
        for (auto& p : L.P)
            for (size_t i = 0; i + 1 < p.x.size(); ++i) ++c[w ? p.x[i + 1].first : p.x[i].second];
        vector<pair<int, int>> v(c.begin(), c.end());
        const int m = (int)v.size();
        vector<double> f(m, 0);
        for (int i = 0; i < m; ++i) {
            for (int j = i; j >= 0 && v[i].first - v[j].first <= tol; --j)
                f[i] += v[j].second * (1.0 - (double)(v[i].first - v[j].first) / (tol + 1));
            for (int j = i + 1; j < m && v[j].first - v[i].first <= tol; ++j)
                f[i] += v[j].second * (1.0 - (double)(v[j].first - v[i].first) / (tol + 1));
        }
        vector<int> up(m);
        for (int i = 0; i < m; ++i) {
            int b = i;
            for (int j = i - 1; j >= 0 && v[i].first - v[j].first <= tol; --j)
                if (f[j] > f[b]) b = j;
            for (int j = i + 1; j < m && v[j].first - v[i].first <= tol; ++j)
                if (f[j] > f[b]) b = j;
            up[i] = b;
        }
        auto& M = w ? J.ma : J.md;
        for (int i = 0; i < m; ++i) {
            int r = i;
            while (up[r] != r) r = up[r];
            M[v[i].first] = v[r].first;
        }
    }
    return J;
}
struct Atom {
    int a, b, inc, skp;
};  // interval of S between consecutive skip boundaries; reads that contain / jump over it
struct SkipEv {
    int d, a, n, thr;
};  // skip event; reads that take it / run straight through it
struct Struct {
    JMap J;
    vector<Atom> at;
    vector<SkipEv> ev;
};
static void structure(const LState& L, int tol, Struct& Z) {
    Z = Struct();
    Z.J = jcenters(L, tol);
    const int SL = (int)L.S.size();
    std::map<pair<int, int>, int> c;
    std::set<int> B;
    B.insert(0);
    B.insert(SL);
    for (auto& p : L.P)
        for (size_t i = 0; i + 1 < p.x.size(); ++i) {
            int d = Z.J.md[p.x[i].second], a = Z.J.ma[p.x[i + 1].first];
            if (a > d) {
                ++c[{d, a}];
                B.insert(d);
                B.insert(a);
            }
        }
    if (c.empty()) return;
    vector<int> bv(B.begin(), B.end());
    for (size_t i = 0; i + 1 < bv.size(); ++i) Z.at.push_back({bv[i], bv[i + 1], 0, 0});
    for (auto& x : c) Z.ev.push_back({x.first.first, x.first.second, x.second, 0});
    for (auto& p : L.P) {
        const int s = p.x.front().first, e = p.x.back().second;
        size_t k = (size_t)(std::upper_bound(bv.begin(), bv.end(), s) - bv.begin());
        if (k) --k;
        size_t g = 0;
        for (; k < Z.at.size() && Z.at[k].a < e; ++k) {
            Atom& t = Z.at[k];
            const int lo = std::max(s, t.a), hi = std::min(e, t.b);
            if ((hi - lo) * 2 < t.b - t.a) continue;
            while (g < p.x.size() && p.x[g].second <= t.a) ++g;
            int cv = 0;
            for (size_t h = g; h < p.x.size() && p.x[h].first < t.b; ++h)
                cv += std::min(t.b, p.x[h].second) - std::max(t.a, p.x[h].first);
            if (cv * 2 >= hi - lo) ++t.inc;
            else ++t.skp;
        }
        for (auto& x : p.x) {
            auto it = std::lower_bound(Z.ev.begin(), Z.ev.end(), x.first, [](const SkipEv& v, int q) { return v.d < q; });
            for (; it != Z.ev.end() && it->d < x.second; ++it)
                if (it->a <= x.second && it->d >= x.first) ++it->thr;
        }
    }
}
// weakly covered stretches at the outer ends of the pseudo-genome or next to nothing (private read ends)
static void end_runs(const LState& L, vector<Run>& out) {
    vector<int> cov;
    coverage(L, cov);
    const int SL = (int)L.S.size();
    vector<int> st(SL + 1, 0);
    out.clear();
    std::set<int> lb, rb;
    for (auto& p : L.P) {
        lb.insert(p.x.front().first);
        rb.insert(p.x.back().second);
    }
    // a run of constant low coverage that begins where a read starts, or ends where a read stops
    int p = 0;
    while (p < SL) {
        int c = cov[p], q = p;
        while (q < SL && cov[q] == c) ++q;
        if (c > 0) {
            double N = std::max(p ? cov[p - 1] : 0, q < SL ? cov[q] : 0);
            bool e = lb.count(p) || rb.count(q);
            if (e && N >= 2 * c) out.push_back({p, q, c, N});
        }
        p = q;
    }
}

struct Calib {
    QModel qm;
    Growth blk, skp, end;
    double es = 0, ei = 0, ed = 0;
    double t = 0.5;
};  // everything the sample teaches about its own noise
static inline bool credible(const Growth& r, int n, double N, double t) { return n > 0 && r.preal(n, N) >= t; }

// remove unsupported blocks, close unsupported skips, snap jittered skips to the credible event they belong to. returns number of
// changes
struct PruneStat {
    size_t blocks = 0, skips = 0, ends = 0;
};
static PruneStat prune(LState& L, const Cfg&, int D, const Calib& cal, vector<int>* kept = nullptr) {
    const Growth &ri = cal.blk, &rs = cal.skp, &re = cal.end;
    PruneStat ps;
    const int tol = std::max(2, D / 3);
    Struct Z;
    structure(L, tol, Z);
    vector<Run> rn;
    end_runs(L, rn);
    vector<pair<int, int>> del, keep;
    std::set<pair<int, int>> close;
    for (auto& t : Z.at)
        if (t.skp > 0 && t.inc < t.skp && !credible(ri, t.inc, t.inc + t.skp, cal.t)) {
            del.push_back({t.a, t.b});
            ++ps.blocks;
        }
    for (auto& v : Z.ev) {
        if (v.thr >= v.n && !credible(rs, v.n, v.n + v.thr, cal.t)) {
            close.insert({v.d, v.a});
            ++ps.skips;
        } else keep.push_back({v.d, v.a});
    }
    if (!Z.ev.empty())
        for (auto& p : L.P) {
            vector<pair<int, int>> x;
            for (auto& g : p.x) {
                if (x.empty()) {
                    x.push_back(g);
                    continue;
                }
                int d0 = x.back().second, a0 = g.first;
                pair<int, int> c{Z.J.md[d0], Z.J.ma[a0]};
                int bd = 1 << 30;
                pair<int, int> bk{-1, -1};
                auto it = std::lower_bound(keep.begin(), keep.end(), std::make_pair(d0 - D, 0));
                for (; it != keep.end() && it->first <= d0 + D; ++it) {
                    if (std::abs(it->second - a0) > D) continue;
                    int q = std::abs(it->first - d0) + std::abs(it->second - a0);
                    if (*it == c) q = -1;
                    if (q < bd) {
                        bd = q;
                        bk = *it;
                    }
                }
                if (bk.first < 0) {
                    if (close.count(c)) x.back().second = g.second;
                    else x.push_back(g);
                } else {
                    int nd = std::max(x.back().first + 1, bk.first), na = std::min(g.second - 1, bk.second);
                    if (na <= nd) {
                        x.back().second = g.second;
                        continue;
                    }
                    x.back().second = nd;
                    x.push_back({na, g.second});
                }
            }
            p.x.swap(x);
        }
    for (auto& r : rn)
        if (r.b - r.a >= D && !credible(re, r.n, r.N, cal.t)) {
            del.push_back({r.a, r.b});
            ++ps.ends;
        }
    delete_runs(L, del, D, kept);
    return ps;
}

struct Builder {
    const vector<Read>& R;
    const Locus& L;
    const int li;
    const Cfg& cf;
    const double eps;
    const int D, DE;
    const Calib& cal;
    LState& O;
    std::array<double, 8>& st;
    int n;
    vector<string> rs, qs;
    vector<int> ord;
    vector<char> placed;
    PG pg;
    Ctx cx;
    // A read, its orientation, D and th are immutable within a Builder.
    // Cache both failed and successful alignments, keyed by the template revision.
    // Parallel batches visit distinct reads. Reindexing never invalidates pointers
    // to placements already accepted in a progressive batch.
    vector<Aln> alignment;
    vector<size_t> aligned_at;
    size_t revision = 0;
    const Aln& align(int i, Ctx& scratch) {
        if (aligned_at[i] != revision) {
            align_read(rs[i], pg, D, th, scratch, alignment[i]);
            aligned_at[i] = revision;
        }
        return alignment[i];
    }
    double th;
    Builder(const vector<Read>& R_, const Locus& L_, int li_, const Cfg& cf_, double eps_, int D_, const Calib& c, LState& O_,
            std::array<double, 8>& st_)
        : R(R_), L(L_), li(li_), cf(cf_), eps(eps_), D(D_), DE(D_ + D_ / 2), cal(c), O(O_), st(st_) {
        n = (int)L.rid.size();
        rs.resize(n);
        qs.resize(n);
        for (int i = 0; i < n; ++i) {
            rs[i] = R[L.rid[i]].seq();
            if (L.flip[i]) rs[i] = revcomp(rs[i]);
            qs[i] = R[L.rid[i]].qual();
            if (L.flip[i]) std::reverse(qs[i].begin(), qs[i].end());
        }
        th = 0.25 +
             eps;  // half-way between two reads of one sequence (2 eps) and unrelated sequence under banded alignment (one half)
        placed.assign(n, 0);
        alignment.resize(n);
        aligned_at.resize(n);
        ord.resize(n);
        std::iota(ord.begin(), ord.end(), 0);
        // centrality order: reads whose k-mers recur most in the locus first
        // Each 13-mer takes 26 bits, leaving six for its saturated count.
        // Linear probing compares the full word, not just a hash. Convert
        // occurrences to table positions, preserving the order of log sums.
        constexpr int K = 13, W = 3, cap = 50, shift = 32 - 2 * K;
        constexpr unsigned mask = (1u << shift) - 1;
        static_assert(cap <= mask);
        static const auto logs = []() {
            std::array<double, cap + 1> a{};
            for (int j = 1; j <= cap; ++j) a[j] = std::log((double)j);
            return a;
        }();
        vector<size_t> off(n + 1);
        vector<uint32_t> ids;
        for (int i = 0; i < n; ++i) {
            syncmers(rs[i], K, W, [&](uint64_t word, uint32_t, uint8_t) { ids.push_back((uint32_t)word); });
            off[i+1] = ids.size();
        }
        // At most 4^K different keys; at most half the slots occupied.
        size_t slots = std::bit_ceil(2 * std::min(ids.size(), size_t(1) << (2 * K)));
        vector<uint32_t> kc(slots, 0);
        for (uint32_t& id : ids) {
            size_t x = (id * 0x9e3779b9u) & (slots - 1);
            while (kc[x] && (kc[x] >> shift) != id) x = (x + 1) & (slots - 1);
            if (!kc[x]) kc[x] = (id << shift) | 1u;
            else if ((kc[x] & mask) < cap) ++kc[x];
            id = (uint32_t)x;
        }
        vector<double> cen(n, 0);
        for (int i = 0; i < n; ++i)
            for (size_t t = off[i]; t < off[i+1]; ++t) cen[i] += logs[kc[ids[t]] & mask];
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return cen[a] > cen[b]; });
    }
    int kfor(double sl) const {
        int k = (int)std::ceil(std::log(100.0 * std::max(sl, 1000.0)) / std::log(4.0 * (1.0 - eps)));
        return std::max(9, std::min(15, k));
    }
    void reindex() {
        ++revision;
        pg.k = kfor((double)pg.S.size());
        pg.index();
    }
    struct Nov {
        int t;
        int kind;
        string s;
        int n;
    };  // kind: -1 left end, 0 internal, +1 right end
    bool similar(const string& a, const string& b) {
        const string& lo = a.size() >= b.size() ? a : b;
        const string& sh = a.size() >= b.size() ? b : a;
        PG q;
        q.S = lo;
        q.k = kfor((double)lo.size());
        q.index();
        Aln x;
        align_read(sh, q, D, th, cx, x);
        if (!x.ok) return false;
        int al = 0;
        for (auto& o : x.c)
            if (o.op == OM) al += o.len;
        return al * 5 >= (int)sh.size() * 3;
    }
    template <class F>
    void batch(int lo, int hi, F&& f) {
        stripes(hi - lo, [&](int lane, int step) {
            Ctx local;
            Ctx& scratch = lane ? local : cx;
            for (int64_t x = lo + lane; x < hi; x += step) f((int)x, scratch);
        });
    }
    // Align read i; append novel segments only for a successful placement.
    const Aln* place(int i, vector<Nov>& nov, Ctx& scratch) {
        const string& q = rs[i];
        const Aln& a = align(i, scratch);
        placed[i] = 0;
        if (!a.ok) return nullptr;
        int al = 0;
        for (auto& o : a.c)
            if (o.op == OM) al += o.len;
        if (al * 2 < (int)q.size() && al < 200) return nullptr;
        placed[i] = 1;
        if (a.q0 >= DE) nov.push_back({a.t0, -1, q.substr(0, (size_t)a.q0), 1});
        int qi = a.q0, ti = a.t0;
        for (auto& o : a.c) {
            if (o.op == OV) nov.push_back({ti, 0, q.substr((size_t)qi, (size_t)o.len), 1});
            if (o.op == OM) {
                qi += o.len;
                ti += o.len;
            } else if (o.op == OI || o.op == OV) qi += o.len;
            else ti += o.len;
        }
        if ((int)q.size() - a.q1 >= DE) nov.push_back({a.t1, 1, q.substr((size_t)a.q1), 1});
        return &a;
    }
    void add_cov(const Aln& a, vector<int>& df) const {
        int ti = a.t0, sg = ti;
        for (auto& o : a.c) {
            if (o.op == ON) {
                ++df[sg];
                --df[ti];
                ti += o.len;
                sg = ti;
            } else if (o.op == OM || o.op == OD) ti += o.len;
        }
        ++df[sg];
        --df[ti];
    }
    // insert segments (sorted by position); pending positions are shifted along
    void insert(vector<Nov>& ins, vector<Nov>& pend) {
        if (ins.empty()) return;
        std::stable_sort(ins.begin(), ins.end(), [](const Nov& a, const Nov& b) { return a.t < b.t; });
        string T;
        int c = 0;
        vector<pair<int, int>> sh;
        int acc = 0;
        for (auto& x : ins) {
            T.append(pg.S, (size_t)c, (size_t)(x.t - c));
            T += x.s;
            c = x.t;
            acc += (int)x.s.size();
            sh.push_back({x.t, acc});
        }
        T.append(pg.S, (size_t)c, string::npos);
        for (auto& p : pend) {
            int a = 0;
            for (auto& z : sh)
                if (z.first <= p.t) a = z.second;
            p.t += a;
        }
        pg.S.swap(T);
        reindex();
    }
    // majority consensus of the first `upto` reads (depth capped)
    void consensus(int upto, vector<Nov>* pend = nullptr) {
        Pile pl;
        pl.init((int)pg.S.size());
        vector<int> used(pg.S.size() + 1, 0);
        const int cap = cf.mlcap;
        batch(0, upto, [&](int x, Ctx& c) {
            int i = ord[x];
            if (placed[i] || !x) align(i, c);
        });
        for (int x = 0; x < upto; ++x) {
            int i = ord[x];
            const Aln& a = alignment[i];
            if ((!placed[i] && x) || !a.ok) continue;
            int ti = a.t0;
            double u = 0, l = 0;
            for (auto& o : a.c) {
                if (o.op == OM || o.op == OD) {
                    for (int z = 0; z < o.len; z += 8) {
                        u += used[ti + z];
                        l += 1;
                    }
                    ti += o.len;
                } else if (o.op == ON) ti += o.len;
            }
            if (l > 0 && u / l > cap) continue;
            ti = a.t0;
            for (auto& o : a.c) {
                if (o.op == OM || o.op == OD) {
                    for (int z = 0; z < o.len; ++z) ++used[ti + z];
                    ti += o.len;
                } else if (o.op == ON) ti += o.len;
            }
            pl.add(rs[i], a);
        }
        vector<int> mp;
        string next = pl.call(pg.S, cal.es, cal.ei, cal.ed, &mp);
        if (pend)
            for (auto& z : *pend) z.t = mp[z.t];
        if (next != pg.S) {
            pg.S.swap(next);
            reindex();
        }
    }
    MLPolish mp;
    void polish(QModel::Counts* qc) {
        mp = MLPolish();
        mp.em = &cal.qm;
        mp.w = D;  // every gap shorter than a structural one fits the band
        vector<int> used(pg.S.size() + 1, 0);
        batch(0, n, [&](int x, Ctx& c) {
            int i = ord[x];
            if (placed[i]) align(i, c);
        });
        for (int x = 0; x < n; ++x) {
            int i = ord[x];
            const Aln& a = alignment[i];
            if (!placed[i] || !a.ok) continue;
            int qi = a.q0, ti = a.t0, q00 = qi;
            MLSeg sg;
            auto open = [&]() {
                sg = MLSeg();
                sg.t0 = ti;
                q00 = qi;
                sg.q = rs[i].data() + qi;
                sg.qual = qs[i].empty() ? nullptr : qs[i].data() + qi;
                sg.ctr.assign(1, 0);
            };
            open();
            auto close = [&]() {
                sg.n = ti - sg.t0;
                sg.m = qi - q00;
                if (sg.n >= 20) {
                    double u = 0;
                    for (int p = sg.t0; p < ti; ++p) u += used[p];
                    if (u / sg.n < cf.mlcap) {
                        for (int p = sg.t0; p < ti; ++p) ++used[p];
                        sg.ctr[0] = 0;
                        sg.ctr.back() = sg.m;
                        mp.sg.push_back(std::move(sg));
                    }
                }
            };
            for (auto& o : a.c) {
                if (o.op == OM) {
                    for (int z = 0; z < o.len; ++z) {
                        ++qi;
                        ++ti;
                        sg.ctr.push_back(qi - q00);
                    }
                } else if (o.op == OI) {
                    qi += o.len;
                    sg.ctr.back() = qi - q00 - o.len / 2;
                } else if (o.op == OD) {
                    for (int z = 0; z < o.len; ++z) {
                        ++ti;
                        sg.ctr.push_back(qi - q00);
                    }
                } else {
                    close();
                    if (o.op == ON) ti += o.len;
                    else qi += o.len;
                    open();
                }
            }
            close();
        }
        const string before = pg.S;
        mp.run(pg.S, cf.mlround);
        st[6] += mp.nedit;
        st[7] += mp.nround;
        if (qc) {
            // This temporary calibration locus contributes counts only.
            mp.count(pg.S, 8, *qc);
            return;
        }
        if (before != pg.S) reindex();
    }
    void align_final() {
        O.P.clear();
        int64_t nm = 0, nc = 0;
        batch(0, n, [&](int i, Ctx& c) { align(i, c); });
        for (int i = 0; i < n; ++i) {
            const Aln& a = alignment[i];
            placed[i] = 0;
            if (!a.ok) continue;
            RP p;
            p.id = L.rid[i];
            int sgn = L.flip[i] ? -1 : 1;
            p.vt = static_cast<int8_t>(sgn * R[L.rid[i]].tail);
            p.vo = static_cast<int8_t>(sgn * (R[L.rid[i]].flip ? -1 : 1));
            p.nm = a.nm;
            p.ncol = a.ncol;
            p.ql = (int)rs[i].size();
            p.q0 = a.q0;
            p.q1 = a.q1;
            int ti = a.t0, seg = ti, al = 0;
            for (auto& o : a.c) {
                if (o.op == ON) {
                    if (ti > seg) p.x.push_back({seg, ti});
                    ti += o.len;
                    seg = ti;
                } else if (o.op == OM || o.op == OD) {
                    ti += o.len;
                    al += o.len;
                }
            }
            if (ti > seg) p.x.push_back({seg, ti});
            nm += a.nm;
            nc += a.ncol;
            if (al * 2 < p.ql || p.x.empty()) continue;
            placed[i] = 1;
            O.P.push_back(std::move(p));
        }
        O.S = pg.S;
        nmT = nm;
        ncT = nc;
    }
    int64_t nmT = 0, ncT = 0;
    // P(m | same sequence, mu expected consensus errors) against P(m | copies diverged by an unknown 0..25%)
    static bool same_sequence(int m, double mu, int col) {
        mu = std::max(mu, 0.01);
        const double l0 = m * std::log(mu) - mu - std::lgamma(m + 1.0);
        const double Y = 0.25 * col;
        double s = 0;
        const int G = 200;
        for (int g = 0; g < G; ++g) {
            double y = mu + (g + 0.5) / G * Y;
            s += std::exp(m * std::log(y) - y - std::lgamma(m + 1.0));
        }
        return l0 >= std::log(s / G + 1e-300);
    }
    // two near-identical stretches of S that no molecule carries together are one exon laid out twice: keep the better covered
    // copy
    int dedup(const string& polished, const vector<int>& kept) {
        const string& S = pg.S;
        const int SL = (int)S.size();
        if (SL < 2 * DE) return 0;
        vector<int> cov;
        coverage(O, cov);
        const int k = std::max(11, pg.k);
        PG q;
        q.S = S;
        q.k = k;
        q.index();
        vector<pair<int, int>> hit;
        uint64_t mk = (1ULL << (2 * k)) - 1, f = 0;
        int v = 0;
        for (int i = 0; i < SL; ++i) {
            int b = b2i(S[i]);
            if (b < 0) {
                v = 0;
                f = 0;
                continue;
            }
            f = ((f << 2) | b) & mk;
            if (++v < k) continue;
            int p = i - k + 1;
            int t = q.nxt[p], c = 0;
            while (t >= 0 && c < 8) {
                hit.push_back({t - p, p});
                t = q.nxt[t];
                ++c;
            }
        }
        if (hit.empty()) return 0;
        std::sort(hit.begin(), hit.end());
        struct Seg {
            int a, b, la;
            int n;
        };
        vector<Seg> sg;  // group hits on nearly equal diagonals
        vector<char> used(hit.size(), 0);
        const int dw = std::max(3, D / 3);
        for (size_t i = 0; i < hit.size(); ++i) {
            if (used[i]) continue;
            int lo = hit[i].second, hi = lo + k, dg = hit[i].first, cnt = 1, dl = dg;
            used[i] = 1;
            bool grow = true;
            while (grow) {
                grow = false;
                for (size_t j = i + 1; j < hit.size() && hit[j].first <= dg + dw; ++j) {
                    if (used[j]) continue;
                    int p = hit[j].second;
                    if (p >= lo - 60 && p <= hi + 60) {
                        used[j] = 1;
                        lo = std::min(lo, p);
                        hi = std::max(hi, p + k);
                        ++cnt;
                        dl = hit[j].first;
                        grow = true;
                    }
                }
            }
            (void)dl;
            if (hi - lo >= DE && dg >= (hi - lo) / 2) sg.push_back({lo, lo + dg, hi - lo, cnt});
        }
        if (sg.empty()) return 0;
        std::sort(sg.begin(), sg.end(), [](const Seg& x, const Seg& y) {
            if (x.la != y.la) return x.la > y.la;
            if (x.a != y.a) return x.a < y.a;
            return x.b < y.b;
        });
        vector<pair<int, int>> del;
        vector<char> dead(SL, 0);
        int nd = 0;
        for (auto& g : sg) {
            int lb = std::min(g.la, SL - g.b);
            if (lb < DE) continue;
            bool sk = false;
            for (int p = g.a; p < g.a + g.la && !sk; p += 5)
                if (dead[p]) sk = true;
            for (int p = g.b; p < g.b + lb && !sk; p += 5)
                if (dead[p]) sk = true;
            if (sk) continue;
            int band = std::max(12, lb / 10);
            cx.d1.ext(S.data(), g.a, g.la, S.data(), g.b, std::min(SL - g.b, g.la + band), 1, band, 80);
            int bi = 0, bs = 0;
            for (int r = 1; r < cx.d1.rows; ++r)
                if (cx.d1.ri[r] > bs) {
                    bs = cx.d1.ri[r];
                    bi = r;
                }
            if (bi < DE) continue;
            int bj = cx.d1.rj[bi];
            cx.r1.clear();
            cx.d1.tb(bi, bj, cx.r1);
            int mt = 0, col = 0;
            {
                int i = bi, j = bj;
                for (auto& o : cx.r1) {
                    if (o.op == OM) {
                        for (int z = 0; z < o.len; ++z) {
                            --i;
                            --j;
                            mt += S[g.a + i] == S[g.b + j];
                        }
                        col += o.len;
                    } else {
                        col += o.len;
                        if (o.op == OI) i -= o.len;
                        else j -= o.len;
                    }
                }
            }
            double id = (double)mt / std::max(1, col);
            double ca = 0, cb = 0;
            for (int p = g.a; p < g.a + bi; ++p) ca += cov[p];
            for (int p = g.b; p < g.b + bj; ++p) cb += cov[p];
            ca /= bi;
            cb /= bj;
            double mu = 0;
            auto error = [&](int p) { return mp.posterior(polished, kept.empty() ? p : kept[p]); };
            for (int p = g.a; p < g.a + bi; ++p) mu += error(p);
            for (int p = g.b; p < g.b + bj; ++p) mu += error(p);
            if (!same_sequence(col - mt, mu, col) ||
                2 * std::log((double)SL) - std::log(2.0) - mt * std::log(4.0) > std::log(0.01))
                continue;
            (void)id;
            int both = 0, na = 0, nb = 0;
            for (auto& p : O.P) {
                int ia = 0, ib = 0;
                for (auto& x : p.x) {
                    ia += std::max(0, std::min(x.second, g.a + bi) - std::max(x.first, g.a));
                    ib += std::max(0, std::min(x.second, g.b + bj) - std::max(x.first, g.b));
                }
                bool A = ia * 2 >= bi, B = ib * 2 >= bj;
                both += A && B;
                na += A;
                nb += B;
            }
            if (both >= 3 && 8 * both >= std::max(na, nb)) continue;
            // dropping a copy must leave every molecule that used it colinear with the other one: it may not use anything laid
            // out between the two
            const int ma_ = g.a + bi / 2, mb_ = g.b + bj / 2;
            auto blocked = [&](bool dropb) {
                for (auto& p : O.P) {
                    int u = 0;
                    const int lo = dropb ? g.b : g.a, hi = dropb ? g.b + bj : g.a + bi;
                    for (auto& x : p.x) u += std::max(0, std::min(x.second, hi) - std::max(x.first, lo));
                    if (u * 2 < hi - lo) continue;
                    int w = 0;
                    for (auto& x : p.x) w += std::max(0, std::min(x.second, g.b) - std::max(x.first, g.a + bi));
                    if (w >= D) return true;
                }
                return false;
            };
            (void)ma_;
            (void)mb_;
            bool dropb = ca >= cb;
            if (blocked(dropb)) {
                dropb = !dropb;
                if (blocked(dropb)) continue;
            }
            pair<int, int> z = dropb ? std::make_pair(g.b, g.b + bj) : std::make_pair(g.a, g.a + bi);
            for (int p = z.first; p < z.second; ++p) dead[p] = 1;
            ++nd;
        }
        if (!nd) return 0;
        string T;
        for (int p = 0; p < SL; ++p)
            if (!dead[p]) T.push_back(S[p]);
        pg.S.swap(T);
        reindex();
        return nd;
    }
    void run(QModel::Counts* qc) {
        pg.S = rs[ord[0]];
        reindex();
        placed[ord[0]] = 1;
        int a1 = 0, a2 = 0;
        vector<Nov> pend;
        vector<int> df(pg.S.size() + 1, 0);
        // progressive doubling: a segment enters the pseudo-genome once two molecules agree on it; a molecule that fits nowhere
        // founds a new component at the end
        for (int m = 1; m < n;) {
            int e = std::min(n, m * 2);
            vector<Nov> nov;
            vector<int> cv;
            vector<int> todo;
            for (int x = m; x < e; ++x) todo.push_back(x);
            vector<vector<Nov>> nv(e - m);
            vector<const Aln*> al(e - m);
            while (!todo.empty()) {
                batch(0, (int)todo.size(), [&](int z, Ctx& c) {
                    int x = todo[z];
                    nv[x - m].clear();
                    al[x - m] = place(ord[x], nv[x - m], c);
                });
                vector<int> left;
                for (int x : todo)
                    if (!al[x - m]) left.push_back(x);
                if (left.empty()) break;
                // Batch unplaced components once > 12 components form (prevents O(M^2) reindex blowup on giant repeat blobs!)
                int take = (ncomp >= 12) ? std::min<int>((int)left.size(), std::max(4, (int)left.size() / 4)) : 1;
                for (int ti = 0; ti < take; ++ti) {
                    int x0 = left[ti];
                    pg.S += rs[ord[x0]];
                    placed[ord[x0]] = 1;
                    ++ncomp;
                }
                reindex();
                left.erase(left.begin(), left.begin() + take);
                todo.swap(left);
            }
            cv.assign(pg.S.size() + 1, 0);
            for (int x = 0; x < e - m; ++x) {
                if (al[x]) add_cov(*al[x], cv);
                for (auto& z : nv[x]) nov.push_back(std::move(z));
            }
            for (size_t p = 1; p < cv.size(); ++p) cv[p] += cv[p - 1];
            {
                const int bsz = std::max(1, D);
                std::unordered_map<uint64_t, vector<int>> pidx;
                std::unordered_map<uint64_t, vector<int>> pshort;
                auto sketch8 = [](const string& s, vector<uint32_t>& out) {
                    out.clear();
                    const int sl = (int)s.size();
                    if (sl < 8) return;
                    const int npos = sl - 7;
                    const int step = std::max(1, npos / 16);
                    for (int pos = 0; pos < npos && (int)out.size() < 16; pos += step) {
                        uint32_t km = 0;
                        bool ok = true;
                        for (int j = 0; j < 8; ++j) {
                            int b = b2i(s[pos + j]);
                            if (b < 0) { ok = false; break; }
                            km = (km << 2) | (uint32_t)b;
                        }
                        if (ok) out.push_back(km);
                    }
                };
                vector<uint32_t> sk;
                sk.reserve(16);
                auto index_pend = [&](int pi) {
                    const auto& p = pend[pi];
                    uint64_t bk = ((uint64_t)(p.kind & 3) << 40) | ((uint64_t)(uint32_t)(p.t / bsz) << 16);
                    if (p.s.size() < 20) {
                        auto& v = pshort[bk];
                        if (v.size() < 32) v.push_back(pi);
                    } else {
                        sketch8(p.s, sk);
                        for (uint32_t km : sk) {
                            auto& v = pidx[bk | (uint64_t)km];
                            if (v.size() < 32) v.push_back(pi);
                        }
                    }
                };
                for (int pi = 0; pi < (int)pend.size(); ++pi) index_pend(pi);
                vector<pair<int, int>> cands;
                std::unordered_map<int, int> chits;
                for (auto& z : nov) {
                    bool hit = false;
                    int b0 = z.t / bsz;
                    chits.clear();
                    if (z.s.size() < 20) {
                        for (int db = -1; db <= 1; ++db) {
                            uint64_t bk = ((uint64_t)(z.kind & 3) << 40) | ((uint64_t)(uint32_t)(b0 + db) << 16);
                            auto it = pshort.find(bk);
                            if (it != pshort.end()) {
                                for (int pi : it->second) ++chits[pi];
                            }
                        }
                    } else {
                        sketch8(z.s, sk);
                        for (int db = -1; db <= 1; ++db) {
                            uint64_t bk = ((uint64_t)(z.kind & 3) << 40) | ((uint64_t)(uint32_t)(b0 + db) << 16);
                            for (uint32_t km : sk) {
                                auto it = pidx.find(bk | (uint64_t)km);
                                if (it != pidx.end()) {
                                    for (int pi : it->second) ++chits[pi];
                                }
                            }
                        }
                    }
                    cands.clear();
                    cands.reserve(chits.size());
                    for (auto& kv : chits) cands.push_back({kv.second, kv.first});
                    std::sort(cands.begin(), cands.end(), [](const pair<int, int>& a, const pair<int, int>& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    });
                    const int max_chk = std::min<int>((int)cands.size(), 8);
                    for (int ci = 0; ci < max_chk; ++ci) {
                        auto& p = pend[cands[ci].second];
                        if (p.kind == z.kind && std::abs(p.t - z.t) <= D && similar(p.s, z.s)) {
                            if (z.s.size() > p.s.size()) {
                                p.s = z.s;
                                p.t = z.t;
                                index_pend(cands[ci].second);
                            }
                            ++p.n;
                            hit = true;
                            break;
                        }
                    }
                    if (!hit) {
                        int ni = (int)pend.size();
                        pend.push_back(z);
                        index_pend(ni);
                    }
                }
            }
            vector<Nov> ins, rest;
            for (auto& p : pend) {
                double N =
                    std::max(p.t > 0 ? cv[p.t - 1] : 0, p.t < (int)cv.size() ? cv[p.t] : 0) * (double)e / std::max(1, e - m);
                if (p.n >= 2 && credible(cal.blk, p.n, N, cal.t)) ins.push_back(p);
                else rest.push_back(p);
            }
            pend.swap(rest);
            a1 += (int)ins.size();
            insert(ins, pend);
            consensus(e, &pend);
            m = e;
        }
        // one-off segments are judged last, against the finished consensus
        {
            vector<int> cv(pg.S.size() + 1, 0);
            vector<char> has(n, 0);
            {
                vector<const Aln*> al(n);
                batch(0, n, [&](int x, Ctx& c) {
                    vector<Nov> z;
                    al[x] = place(ord[x], z, c);
                    has[x] = !z.empty() || !al[x];
                });
                for (int x = 0; x < n; ++x)
                    if (al[x]) add_cov(*al[x], cv);
            }
            for (size_t p = 1; p < cv.size(); ++p) cv[p] += cv[p - 1];
            vector<int> cvm = cv;
            for (int x = 0; x < n; ++x) {
                if (!has[x]) continue;
                vector<Nov> nov, none;
                if (!place(ord[x], nov, cx) || nov.empty()) continue;
                vector<Nov> ins;
                for (auto& z : nov) {
                    double N = std::max(z.t > 0 ? cvm[z.t - 1] : 0, z.t < (int)cvm.size() ? cvm[z.t] : 0);
                    if (credible(cal.blk, 1, std::max(1.0, N), cal.t)) ins.push_back(z);
                }
                if (ins.empty()) continue;
                a2 += (int)ins.size();
                std::stable_sort(ins.begin(), ins.end(), [](const Nov& p, const Nov& q) { return p.t < q.t; });
                vector<int> c2;
                int c = 0;
                for (auto& z : ins) {
                    c2.insert(c2.end(), cvm.begin() + c, cvm.begin() + z.t);
                    c2.insert(c2.end(), z.s.size(), 1);
                    c = z.t;
                }
                c2.insert(c2.end(), cvm.begin() + c, cvm.end());
                insert(ins, none);
                cvm.swap(c2);
            }
        }
        for (int z = 0; z < 3; ++z) {
            string s0 = pg.S;
            consensus(n);
            if (pg.S == s0) break;
        }
        polish(qc);
        if (qc) return;
        for (int r = 0; r < cf.rounds; ++r) {
            align_final();
            vector<int> kept;
            PruneStat ps = prune(O, cf, D, cal, &kept);
            string polished = std::move(pg.S);
            pg.S = O.S;
            bool ch = pg.S.size() != polished.size();
            if (ch) {
                reindex();
                align_final();
            }
            int nd = dedup(polished, kept);
            ndup += nd;
            if (!ch && !nd) break;
            polish(nullptr);
            (void)ps;
        }
        align_final();
        int un = 0;
        for (int i = 0; i < n; ++i)
            if (!placed[i]) ++un;
        st[0] += a1;
        st[1] += a2;
        st[2] += un;
        st[3] += pg.S.size();
        st[4] += nmT;
        st[5] += ncT;
        for (int i = 0; i < n; ++i) {
            int sgn = L.flip[i] ? -1 : 1;
            O.vt += sgn * R[L.rid[i]].tail;
            O.vo += sgn * (R[L.rid[i]].flip ? -1 : 1);
        }
    }
    int ndup = 0, ncomp = 0;
};

// ---- molecules with the same chain of long skips form a path; fragments of a longer path are absorbed by it
struct Path {
    vector<pair<int, int>> k;
    int s = 0, e = 0;
    vector<int> r;
    int nabs = 0;
    int into = -1;
    int nobs = 0;
    bool merged_into_r = false;
};
static void group_paths(const LState& L, int D, const Calib& cal, vector<Path>& g) {
    const int tol = std::max(2, D / 3), DE = D + D / 2;
    auto& P = L.P;
    const int n = (int)P.size();
    g.clear();
    if (!n) return;
    JMap J = jcenters(L, tol);
    auto& md = J.md;
    auto& ma = J.ma;
    std::map<vector<pair<int, int>>, vector<int>> gm;
    for (int i = 0; i < n; ++i) {
        vector<pair<int, int>> k;
        for (size_t z = 0; z + 1 < P[i].x.size(); ++z) k.push_back({md[P[i].x[z].second], ma[P[i].x[z + 1].first]});
        gm[k].push_back(i);
    }
    auto Ps = [&](int i) { return P[i].x.front().first; };
    auto Pe = [&](int i) { return P[i].x.back().second; };
    const int end_tol = std::max(80, 5 * D);
    for (auto& x : gm) {
        // Cluster reads within EVERY splice-chain class (both unspliced and spliced) by compatible (5', 3') endpoints
        // so overlapping convergent/readthrough transcripts and sharp contained alt-TSS/alt-polyA isoforms remain distinct
        // until tested against smooth flanking degradation below.
        auto v = x.second;
        std::sort(v.begin(), v.end(), [&](int a, int b) {
            int la = Pe(a) - Ps(a), lb = Pe(b) - Ps(b);
            if (la != lb) return la > lb;
            if (Ps(a) != Ps(b)) return Ps(a) < Ps(b);
            return a < b;
        });
        vector<pair<int, int>> rep;
        vector<Path> loc_u;
        for (int i : v) {
            int s_i = Ps(i), e_i = Pe(i);
            int hit = -1;
            int bdist = 1 << 30;
            for (size_t u = 0; u < loc_u.size(); ++u) {
                int ds = std::abs(s_i - rep[u].first), de = std::abs(e_i - rep[u].second);
                if (ds <= end_tol && de <= end_tol && ds + de < bdist) {
                    bdist = ds + de;
                    hit = (int)u;
                }
            }
            if (hit >= 0) {
                loc_u[hit].s = std::min(loc_u[hit].s, s_i);
                loc_u[hit].e = std::max(loc_u[hit].e, e_i);
                loc_u[hit].r.push_back(i);
            } else {
                Path z;
                z.k = x.first;
                z.s = s_i;
                z.e = e_i;
                z.r = {i};
                loc_u.push_back(std::move(z));
                rep.push_back({s_i, e_i});
            }
        }
        for (auto& z : loc_u) g.push_back(std::move(z));
    }
    const int ng = (int)g.size();
    vector<int> go(ng);
    std::iota(go.begin(), go.end(), 0);
    auto plen = [&](const Path& x) {
        int l = x.e - x.s;
        for (auto& j : x.k) l -= j.second - j.first;
        return l;
    };
    vector<int> gl(ng);
    for (int i = 0; i < ng; ++i) gl[i] = plen(g[i]);
    std::sort(go.begin(), go.end(), [&](int a, int b) {
        if (g[a].k.size() != g[b].k.size()) return g[a].k.size() < g[b].k.size();
        if (gl[a] != gl[b]) return gl[a] < gl[b];
        return a < b;
    });
    std::map<pair<int, int>, vector<pair<int, int>>> byj;
    for (int i = 0; i < ng; ++i)
        for (size_t x = 0; x < g[i].k.size(); ++x) byj[g[i].k[x]].push_back({i, (int)x});
    const int sl = DE;
    auto size = [&](int i) { return (int)g[i].r.size() + g[i].nabs; };
    vector<int> med_s(ng, 0), med_e(ng, 0);
    std::map<vector<pair<int, int>>, vector<pair<int, int>>> chain_ends;
    std::map<vector<pair<int, int>>, vector<int>> same_chain_idx;
    for (int i = 0; i < ng; ++i) {
        same_chain_idx[g[i].k].push_back(i);
        auto& ce = chain_ends[g[i].k];
        if (!g[i].r.empty()) {
            vector<int> vs, ve;
            vs.reserve(g[i].r.size());
            ve.reserve(g[i].r.size());
            for (int ri : g[i].r) {
                vs.push_back(Ps(ri));
                ve.push_back(Pe(ri));
                ce.push_back({Ps(ri), Pe(ri)});
            }
            std::nth_element(vs.begin(), vs.begin() + vs.size() / 2, vs.end());
            std::nth_element(ve.begin(), ve.begin() + ve.size() / 2, ve.end());
            med_s[i] = vs[vs.size() / 2];
            med_e[i] = ve[ve.size() / 2];
        } else {
            med_s[i] = g[i].s;
            med_e[i] = g[i].e;
        }
    }
    const int delta_pk = std::max(25, 2 * D);
    auto binom_g2_upper = [](int k, int n_tot, double p0) -> double {
        if (k <= 0 || n_tot <= 0 || p0 <= 0.0 || p0 >= 1.0) return 0.0;
        double ph = (double)k / (double)n_tot;
        if (ph <= p0) return 0.0;
        double llr = (double)k * std::log(ph / p0);
        if (k < n_tot) llr += (double)(n_tot - k) * std::log((1.0 - ph) / (1.0 - p0));
        return 2.0 * llr;
    };
    auto is_sharp_internal_bdy = [&](const vector<pair<int, int>>& pool_ends, int B, int dom_lo, int dom_hi, int gi_idx, bool is_5p, int z_lo, int z_hi, int n_tests) -> bool {
        if (B < dom_lo + 3 * delta_pk || B > dom_hi - 3 * delta_pk) return false;
        const int own_n = (int)g[gi_idx].r.size();
        if (own_n < 3) return false;
        int own_in = 0;
        for (int ri : g[gi_idx].r) {
            int pos = is_5p ? Ps(ri) : Pe(ri);
            if (std::abs(pos - B) <= delta_pk) ++own_in;
        }
        if (own_in * 10 < own_n * 7) return false;
        const int fl_lo = std::max(dom_lo + delta_pk, B - 5 * delta_pk);
        const int fl_hi = B - delta_pk;
        const int fr_lo = B + delta_pk;
        const int fr_hi = std::min(dom_hi - delta_pk, B + 5 * delta_pk);
        const int w_pk = 2 * delta_pk;
        const int w_l = std::max(0, fl_hi - fl_lo);
        const int w_r = std::max(0, fr_hi - fr_lo);
        if (w_l + w_r < 2 * delta_pk) return false;
        int kp = 0, kl = 0, kr = 0;
        for (const auto& ep : pool_ends) {
            if (ep.first < z_lo || ep.second > z_hi) continue;
            int pos = is_5p ? ep.first : ep.second;
            if (pos >= B - delta_pk && pos <= B + delta_pk) ++kp;
            else if (pos >= fl_lo && pos < fl_hi) ++kl;
            else if (pos > fr_lo && pos <= fr_hi) ++kr;
        }
        if (kp < 3) return false;
        const double p_all = (double)w_pk / (double)(w_pk + w_l + w_r);
        const double thr = 2.0 * (std::log((double)std::max(1, n_tests) / 0.01) + 3.0);
        if (binom_g2_upper(kp, kp + kl + kr, p_all) < thr) return false;
        const int k_up = is_5p ? kl : kr;
        const int w_up = is_5p ? w_l : w_r;
        if (w_up >= delta_pk) {
            const double p_up = (double)w_pk / (double)(w_pk + w_up);
            if (binom_g2_upper(kp, kp + k_up, p_up) < thr) return false;
        }
        return true;
    };
    for (int gi : go) {
        Path& x = g[gi];
        int best = -1;
        auto better = [&](int h) {
            if (best < 0) return true;
            if (size(h) != size(best)) return size(h) > size(best);
            return gl[h] > gl[best];
        };
        // Step 1: Test same-chain containment (works uniformly for both unspliced and spliced paths).
        // If x exhibits a statistically sharp internal 5'/3' boundary against any longer same-chain parent,
        // mark sharp_alt = true so neither that parent nor any unrelated spliced isoform in the gene absorbs x.
        const auto& sc_list = same_chain_idx[x.k];
        const auto& pool_ends = chain_ends[x.k];
        const int n_sc_bins = std::max(1, (int)sc_list.size());
        bool sharp_alt = false;
        for (int h : sc_list) {
            if (h == gi || g[h].into >= 0) continue;
            const Path& z = g[h];
            if (z.r.size() < 2 && x.r.size() >= 2) continue;
            const bool contained = ((z.e - z.s) > (x.e - x.s) && x.s >= z.s - end_tol && x.e <= z.e + end_tol);
            // Only contained paths may be absorbed; non-contained staggered isoforms stay distinct.
            if (!contained) continue;
            const bool int_5p = (med_s[gi] > med_s[h] + end_tol);
            const bool int_3p = (med_e[gi] < med_e[h] - end_tol);
            bool keep_distinct = false;
            if (int_5p || int_3p) {
                keep_distinct = (!int_5p || is_sharp_internal_bdy(pool_ends, med_s[gi], med_s[h], med_e[h], gi, true, z.s - end_tol, z.e + end_tol, n_sc_bins))
                             && (!int_3p || is_sharp_internal_bdy(pool_ends, med_e[gi], med_s[h], med_e[h], gi, false, z.s - end_tol, z.e + end_tol, n_sc_bins));
            }
            if (keep_distinct) {
                sharp_alt = true;
            } else {
                if (better(h)) best = h;
            }
        }
        if (sharp_alt) best = -1;
        // Step 2: Cross-chain absorption (only when x is NOT a proven sharp alternative start/end isoform).
        if (!sharp_alt) {
            if (!x.k.empty()) {
                auto it = byj.find(x.k[0]);
                for (auto& y : it->second) {
                    int h = y.first;
                    if (h == gi || g[h].into >= 0) continue;
                    Path& z = g[h];
                    if (z.k.size() <= x.k.size()) continue;
                    // Credible-join guard: a 1-read chimera/extension can NEVER absorb and erase a multi-read true isoform!
                    if (z.r.size() < 2 && x.r.size() >= 2) continue;
                    if (z.r.size() < x.r.size() && !credible(cal.skp, (int)z.r.size(), (double)(z.r.size() + x.r.size()), cal.t)) continue;
                    int p = y.second;
                    if (p + x.k.size() > z.k.size()) continue;
                    if (!std::equal(x.k.begin(), x.k.end(), z.k.begin() + p)) continue;
                    if (p > 0 && x.s < z.k[p - 1].second - sl) continue;
                    if (p + x.k.size() < z.k.size() && x.e > z.k[p + x.k.size()].first + sl) continue;
                    if (better(h)) best = h;
                }
            } else {
                for (int h = 0; h < ng; ++h) {
                    if (h == gi || g[h].into >= 0 || g[h].k.empty()) continue;
                    Path& z = g[h];
                    if (z.r.size() < 2 && x.r.size() >= 2) continue;
                    for (size_t p = 0; p <= z.k.size(); ++p) {
                        int es_ = p ? z.k[p - 1].second : z.s, ee = p < z.k.size() ? z.k[p].first : z.e;
                        int lo = p ? es_ - sl : -1000000000, hi = p < z.k.size() ? ee + sl : 1000000000;
                        if (x.s >= lo && x.e <= hi && std::min(x.e, ee) - std::max(x.s, es_) >= (x.e - x.s) / 2) {
                            if (better(h)) best = h;
                            break;
                        }
                    }
                }
            }
        }
        if (best >= 0) {
            Path& z = g[best];
            x.into = best;
            if (z.k == x.k && !x.k.empty()) {
                // Non-sharp contained same-chain spliced bins belong to the same isoform: merge reads into z.r so polishing keeps full depth.
                z.r.insert(z.r.end(), x.r.begin(), x.r.end());
                x.merged_into_r = true;
                z.nabs += x.nabs;
                z.s = std::min(z.s, x.s);
                z.e = std::max(z.e, x.e);
            } else if (z.k == x.k) {
                z.nabs += size(gi);
                z.s = std::min(z.s, x.s);
                z.e = std::max(z.e, x.e);
            } else {
                z.nabs += size(gi);
                if (!x.k.empty() ? x.k[0] == z.k[0] : x.e <= z.k[0].first + sl) z.s = std::min(z.s, x.s);
                if (!x.k.empty() ? x.k.back() == z.k.back() : x.s >= z.k.back().second - sl) z.e = std::max(z.e, x.e);
            }
        }
    }
    // molecules that run across the whole stretch in which the path makes its choices
    for (auto& x : g)
        if (x.into < 0) {
            int lo = x.k.empty() ? x.s + (x.e - x.s) / 4 : x.k.front().first,
                hi = x.k.empty() ? x.e - (x.e - x.s) / 4 : x.k.back().second;
            int nb = 0;
            for (int r = 0; r < n; ++r)
                if (Ps(r) <= lo && Pe(r) >= hi) ++nb;
            x.nobs = std::max(nb, (int)x.r.size());
        }
}
static void call_locus(LState& L, int D, const Calib& cal, vector<Iso>& out) {
    auto& P = L.P;
    const int n = (int)P.size();
    if (!n) return;
    const string& S = L.S;
    const int li = L.li;
    vector<Path> g;
    group_paths(L, D, cal, g);
    const int ng = (int)g.size();
    for (int i = 0; i < ng; ++i) {
        if (g[i].into >= 0) continue;
        Path& x = g[i];
        const int n_own_i = (int)x.r.size();
        const int n_sup_i = n_own_i + x.nabs;
        if (n_own_i < 2 || n_sup_i < 2) continue;
        const int n_ev_i = x.k.empty() ? n_sup_i : n_own_i;
        const int n_obs_i = std::max(x.nobs, n_sup_i);
        if (n_obs_i > 2 * n_ev_i) {
            const Growth& rg = x.k.empty() ? cal.blk : cal.skp;
            if (!credible(rg, n_ev_i, (double)n_obs_i, cal.t)) continue;
        }
        Iso o;
        o.locus = li;
        string s;
        int c = x.s;
        auto addseg = [&](int a, int b) {
            if (b > a) s.append(S, (size_t)a, (size_t)(b - a));
        };
        for (auto& j : x.k) {
            addseg(c, j.first);
            c = std::max(c, j.second);
        }
        addseg(c, x.e);
        if ((int)s.size() < 100) continue;
        o.seq = std::move(s);
        o.n_own = (int)x.r.size();
        o.n_abs = x.nabs;
        int64_t p_vt = 0, p_vo = 0;
        for (int ri : x.r) {
            p_vt += L.P[ri].vt;
            p_vo += L.P[ri].vo;
        }
        for (int j = 0; j < ng; ++j) {
            if (g[j].merged_into_r) continue;
            int rt = g[j].into;
            while (rt >= 0 && g[rt].into >= 0) rt = g[rt].into;
            if (rt == i) {
                for (int ri : g[j].r) {
                    p_vt += L.P[ri].vt;
                    p_vo += L.P[ri].vo;
                }
            }
        }
        o.vt = p_vt;
        o.vo = p_vo;
        {
            const int dpk = std::max(25, 2 * D);
            vector<int> vs, ve;
            vs.reserve(x.r.size());
            ve.reserve(x.r.size());
            for (int ri : x.r) {
                vs.push_back(P[ri].x.front().first);
                ve.push_back(P[ri].x.back().second);
            }
            if (!vs.empty()) {
                std::nth_element(vs.begin(), vs.begin() + vs.size() / 2, vs.end());
                std::nth_element(ve.begin(), ve.begin() + ve.size() / 2, ve.end());
                int ms = vs[vs.size() / 2], me = ve[ve.size() / 2];
                int hs = 0, he = 0;
                for (int ri : x.r) {
                    if (std::abs(P[ri].x.front().first - ms) <= dpk) ++hs;
                    if (std::abs(P[ri].x.back().second - me) <= dpk) ++he;
                }
                o.sharp_5p = (hs * 10 >= (int)x.r.size() * 7);
                o.sharp_3p = (he * 10 >= (int)x.r.size() * 7);
            }
        }
        out.push_back(std::move(o));
    }
    // Collapse within-locus near-identical jitter duplicates (length diff < D, >= 90% 11-mer containment)
    if (out.size() > 1) {
        std::stable_sort(out.begin(), out.end(), [](const Iso& a, const Iso& b) {
            int sa = a.n_own + a.n_abs, sb = b.n_own + b.n_abs;
            if (sa != sb) return sa > sb;
            if (a.seq.size() != b.seq.size()) return a.seq.size() > b.seq.size();
            return a.seq < b.seq;
        });
        const int dup_tol = std::max(1, D - 1);
        vector<Iso> kept;
        kept.reserve(out.size());
        for (auto& cand : out) {
            bool is_dup = false;
            const int cl = (int)cand.seq.size();
            for (auto& prev : kept) {
                const int pl = (int)prev.seq.size();
                if (std::abs(cl - pl) > dup_tol) continue;
                if (cl < 40 || pl < 40) continue;
                // Fast 11-mer Jaccard / containment check on the two polished sequences
                std::unordered_set<uint32_t> km;
                km.reserve((size_t)pl);
                uint32_t f = 0; int v = 0;
                const uint32_t mk = (1u << 22) - 1u;
                for (int p = 0; p < pl; ++p) {
                    int b = b2i(prev.seq[p]);
                    if (b < 0) { v = 0; f = 0; continue; }
                    f = ((f << 2) | (uint32_t)b) & mk;
                    if (++v >= 11) km.insert(f);
                }
                int hit = 0, tot = 0, cur_miss = 0, max_miss = 0;
                f = 0; v = 0;
                for (int p = 0; p < cl; ++p) {
                    int b = b2i(cand.seq[p]);
                    if (b < 0) { v = 0; f = 0; cur_miss = 0; continue; }
                    f = ((f << 2) | (uint32_t)b) & mk;
                    if (++v >= 11) {
                        ++tot;
                        if (km.count(f)) { ++hit; cur_miss = 0; }
                        else { if (++cur_miss > max_miss) max_miss = cur_miss; }
                    }
                }
                // Refuse collapsing two isoforms that differ by a contiguous unmatched internal exon bubble (>= max(35, D + 15) k-mers).
                if (tot > 0 && hit * 100 >= tot * 90 && max_miss < std::max(35, D + 15)) {
                    prev.n_abs += cand.n_own + cand.n_abs;
                    prev.vt += cand.vt;
                    prev.vo += cand.vo;
                    is_dup = true;
                    break;
                }
            }
            if (!is_dup) kept.push_back(std::move(cand));
        }
        out.swap(kept);
    }
}

// ---- pilot: the read error rate and the indel run-length tail are measured on overlapping read pairs of the sample itself
struct Pilot {
    double eps = 0.01;
    double run3 = 0, ext = 0.5;
    double meanL = 1000;
    int npairs = 0;
    int D = 12;
    int Dsub = 0, Dindel = 0;
};
static Pilot pilot_error(const vector<Read>& R, int threads, bool stranded = false) {
    (void)threads;
    Pilot P;
    const size_t N = R.size();
    if (N < 2) return P;
    double G = 0;
    for (auto& r : R) G += r.size();
    P.meanL = G / N;
    const size_t M = std::min<size_t>(N, 20000);
    vector<uint32_t> id(M);
    for (size_t i = 0; i < M; ++i) id[i] = (uint32_t)(i * N / M);
    double g = 0;
    for (auto i : id) g += R[i].size();
    const int k = std::min(31, std::max(9, ((int)std::ceil(std::log(std::max(16.0, 2 * g)) / std::log(4.0))) | 1));
    // The first six occurrences (not the first six distinct reads) vote in
    // original rank/position order. Work one query at a time so no global
    // read-pair count map survives pilot calibration.
    auto seq = [&](size_t i) { return R[id[i]].seq(); };
    SeedPlan plan(M, threads, k, 3, seq);
    vector<uint64_t> best(M, UINT64_MAX);
    auto choose = [&]<class Slot>() {
        SeedTable<Slot> table(std::move(plan), seq);
#pragma omp parallel num_threads(threads)
        {
            vector<int> cnt(2 * M, 0);
            vector<size_t> touched;
#pragma omp for schedule(dynamic, 64)
            for (size_t i = 0; i < M; ++i) {
                const auto& row = table.rows[i];
                touched.clear();
                size_t t = row.start, last = t + row.shared;
                while (t < last) {
                    Slot group = table.hits[t++].group;
                    while (t < last && table.hits[t].group == group) ++t;
                    size_t end = std::min(table.limit(group), (size_t)group + 6);
                    for (size_t b = (size_t)group + 1; b < end; ++b) {
                        Slot q = table.post[b];
                        if ((q >> 1) != i) continue;
                        for (size_t a = group; a < b; ++a) {
                            Slot x = table.post[a] ^ (q & 1);
                            if ((x >> 1) == i || (stranded && (x & 1))) continue;
                            if (!cnt[x]++) touched.push_back(x);
                        }
                    }
                }
                int top = 0;
                for (size_t key : touched) {
                    int v = cnt[key];
                    if (v >= 4 && (v > top || (v == top && key < best[i]))) {
                        best[i] = key;
                        top = v;
                    }
                    cnt[key] = 0;
                }
            }
        }
    };
    if (plan.narrow()) choose.template operator()<uint32_t>();
    else choose.template operator()<uint64_t>();
    vector<pair<uint32_t, uint64_t>> pr;
    for (size_t i = 0; i < M; ++i)
        if (best[i] != UINT64_MAX) pr.push_back({(uint32_t)i, ((uint64_t)i << 33) | best[i]});
    const size_t np = std::min<size_t>(pr.size(), 4000);
    vector<double> dv(np, -1);
    vector<std::array<int, 64>> rl(np);
    vector<double> cols(np, 0);
#pragma omp parallel num_threads(threads)
    {
        Ctx cx;
#pragma omp for schedule(dynamic, 16)
        for (size_t z = 0; z < np; ++z) {
            const uint64_t key = pr[z * pr.size() / np].second;
            const Read &q = R[id[(uint32_t)(key >> 33)]], &t = R[id[(uint32_t)((key >> 1) & 0xFFFFFFFFu)]];
            string qs = q.seq();
            if (key & 1) qs = revcomp(qs);
            PG pg;
            pg.S = t.seq();
            pg.k = 11;
            pg.index();
            Aln a;
            align_read(qs, pg, 64, 0.40, cx, a);
            rl[z].fill(0);
            if (!a.ok || a.ncol < 200) continue;
            int nm = 0, col = 0, qi = a.q0, ti = a.t0;
            for (size_t o = 0; o < a.c.size(); ++o) {
                auto& c = a.c[o];
                if (c.op == OM) {
                    for (int y = 0; y < c.len; ++y) nm += qs[qi + y] != pg.S[ti + y];
                    col += c.len;
                    qi += c.len;
                    ti += c.len;
                } else if (c.op == OI || c.op == OD) {
                    ++rl[z][std::min(63, c.len)];
                    nm += c.len;
                    col += c.len;
                    if (c.op == OI) qi += c.len;
                    else ti += c.len;
                } else if (c.op == ON) ti += c.len;
                else qi += c.len;
            }
            // Reject chance homopolymer / low-complexity alignments whose identity does not clearly exceed base-composition chance!
            int qc4[4] = {0, 0, 0, 0}, tc4[4] = {0, 0, 0, 0};
            for (char ch : qs) { int b = b2i(ch); if (b >= 0) ++qc4[b]; }
            for (char ch : pg.S) { int b = b2i(ch); if (b >= 0) ++tc4[b]; }
            double p_ch = 0.0, qtot = std::max(1.0, (double)qs.size()), ttot = std::max(1.0, (double)t.size());
            for (int b = 0; b < 4; ++b) p_ch += (qc4[b] / qtot) * (tc4[b] / ttot);
            double div_z = (double)nm / std::max(1, col);
            if (1.0 - div_z < p_ch + 0.18 || div_z > 0.30) continue;
            dv[z] = div_z;
            cols[z] = col;
        }
    }
    vector<double> d;
    for (double x : dv)
        if (x >= 0) d.push_back(x);
    P.npairs = (int)d.size();
    if (d.size() < 4) return P;
    std::sort(d.begin(), d.end());
    double med = d[d.size() / 2];
    const size_t keep = (size_t)std::ceil(d.size() * 0.9);
    double dd = std::min(0.45, med);
    P.eps = std::max(1e-4, 0.5 * (1 - std::sqrt(std::max(0.0, 1 - 2 * dd))));
    // geometric tail of indel run lengths (runs of 3..10 bases) within pairs of typical divergence
    double c3 = 0, s3 = 0, tot = 0;
    std::array<double, 64> H{};
    for (size_t z = 0; z < np; ++z)
        if (dv[z] >= 0 && dv[z] <= d[keep - 1]) {
            tot += cols[z];
            for (int l = 1; l < 64; ++l) H[l] += rl[z][l];
        }
    for (int l = 3; l <= 10; ++l) {
        c3 += H[l];
        s3 += H[l] * (l - 3);
    }
    double n3 = 0;
    for (int l = 3; l < 64; ++l) n3 += H[l];
    P.run3 = n3 / std::max(1.0, tot) / 2;  // per read
    double lo = 0.05, hi = 0.95;
    for (int it = 0; it < 60; ++it) {
        double e = (lo + hi) / 2, m = 0, z = 0;
        for (int j = 0; j < 8; ++j) {
            double p = std::pow(e, j);
            m += j * p;
            z += p;
        }
        if (m / z < s3 / std::max(1.0, c3)) lo = e;
        else hi = e;
    }
    P.ext = (lo + hi) / 2;
    P.D = (int)std::ceil(3 + std::max(0.0, std::log(std::max(1e-12, P.run3 * P.meanL / 0.01))) / (-std::log(P.ext)));
    {
        const double th = 0.25 + P.eps;
        int d = 4;
        for (; d < 200; ++d) {
            int need = (int)std::floor(th * d) + 1;
            double pt = 0;
            for (int j = need; j <= d; ++j)
                pt += std::exp(std::lgamma(d + 1.0) - std::lgamma(j + 1.0) - std::lgamma(d - j + 1.0) + j * std::log(P.eps) +
                               (d - j) * std::log1p(-P.eps));
            if (pt * P.meanL / d <= 0.01) break;
        }
        P.Dsub = d;
        P.Dindel = P.D;
        P.D = std::max(P.D, d);
    }

    return P;
}
// A shared vocabulary serves both greedy passes. Build ordered postings of
// *all* potential parents; eligibility is checked before a decision is made.
struct ContigIndex {
    static constexpr int k = 13, step = 4;
    static constexpr uint32_t mask = (1u << (2 * k)) - 1u;
    static constexpr unsigned cap = 64;  // first-pass occurrence cap
    using Row = std::array<vector<uint32_t>, 2>;
    vector<Row> keys;
    vector<vector<uint32_t>> queries;
    vector<size_t> offset;
    vector<uint32_t> posting;

    template<class Emit>
    static void words(const string& s, bool rev, Emit emit) {
        uint32_t f = 0;
        int valid = 0, n = (int)s.size();
        for (int i = 0; i < n; ++i) {
            int b = b2i(s[rev ? n - 1 - i : i]);
            if (b < 0) { f = valid = 0; continue; }
            f = ((f << 2) | (uint32_t)(rev ? 3-b : b)) & mask;
            if (++valid >= k) emit(f, i - k + 1);
        }
    }
    ContigIndex(const vector<Iso>& contigs, bool stranded) : keys(contigs.size()), queries(contigs.size()) {
        // A singleton cannot match any predecessor. Rank the shared words
        // with one bit each plus one 32-bit prefix per 64-bit block.
        vector<uint64_t> shared((mask >> 6) + 1), seen(shared.size()), indexed(shared.size());
        vector<uint32_t> rank(shared.size());
        for (auto& c : contigs)
            for (int rev = 0; rev <= int(!stranded); ++rev) {
                words(c.seq, rev, [&](uint32_t word, int p) {
                    // Query every forward position, but index only step-spaced
                    // positions on each strand, including the forward strand.
                    if (rev && p % step) return;
                    size_t x = word >> 6;
                    uint64_t bit = 1ULL << (word & 63);
                    if (!(p % step)) indexed[x] |= bit;
                    shared[x] |= seen[x] & bit;
                    seen[x] |= bit;
                });
            }
        uint32_t n = 0;
        for (size_t i = 0; i < shared.size(); ++i) {
            shared[i] &= indexed[i];
            rank[i] = n;
            n += std::popcount(shared[i]);
        }
        offset.resize((size_t)n + 1);
#pragma omp parallel for schedule(dynamic, 8)
        for (size_t i = 0; i < contigs.size(); ++i) {
            for (int rev = 0; rev <= int(!stranded); ++rev) {
                auto& row = keys[i][rev];
                words(contigs[i].seq, rev, [&](uint32_t word, int p) {
                    if (rev && p % step) return;
                    size_t x = word >> 6;
                    uint64_t bit = 1ULL << (word & 63);
                    if (!(shared[x] & bit)) return;
                    uint32_t id = rank[x] + std::popcount(shared[x] & (bit - 1));
                    if (!rev) queries[i].push_back(id);
                    if (!(p % step)) row.push_back(id);
                });
            }
        }
    }
    void order(const vector<uint32_t>& ids) {
        std::fill(offset.begin(), offset.end(), 0);
        for (uint32_t id : ids)
            for (auto& row : keys[id])
                for (auto x : row) ++offset[x + 1];
        std::partial_sum(offset.begin(), offset.end(), offset.begin());
        posting.resize(offset.back());
        // Descend so equal words are stable by rank and orientation.
        for (size_t i = ids.size(); i-- > 0;)
            for (int rev = 1; rev >= 0; --rev)
                for (auto x : keys[ids[i]][rev]) posting[--offset[x + 1]] = (uint32_t)(2*i + rev);
        for (size_t i = 0; i + 1 < offset.size(); ++i) offset[i] = offset[i+1];
        offset.back() = posting.size();
    }
};

// A target word contributes an anchor if it occurs exactly once, but a
// repeated occurrence still interrupts a missing-word run. Index the query
// once and stamp only matching words on each target scan. This is the exact
// transpose of building a full position hash for every candidate parent.
struct ContigQuery {
    static constexpr int k = ContigIndex::k;
    struct Match { uint32_t word = UINT32_MAX, stamp = 0; int pos = -1; };
    vector<Match> table;
    vector<size_t> slot;
    vector<pair<int, int>> hits;
    uint32_t epoch = 0;
    int shift = 0;
    size_t locate(uint32_t word) const {
        size_t t = (uint64_t(word) * 0x9e3779b97f4a7c15ULL) >> shift;
        while (table[t].word != UINT32_MAX && table[t].word != word) t = (t + 1) & (table.size() - 1);
        return t;
    }
    void prepare(const string& q) {
        size_t n = std::bit_ceil(std::max<size_t>(2 * q.size(), 2));
        table.assign(n, Match{});
        shift = 64 - std::countr_zero(n);
        slot.assign(q.size(), SIZE_MAX);
        ContigIndex::words(q, false, [&](uint32_t word, int p) {
            size_t t = locate(word);
            table[t].word = word;
            slot[p] = t;
        });
        epoch = 0;
    }
    bool chain(const string& target, bool rev, int& qlo, int& qhi, int& tlo, int& thi,
               int& qcov, int& mbase, int& max_indel_diff, int& max_miss_run) {
        ++epoch;
        ContigIndex::words(target, rev, [&](uint32_t word, int p) {
            auto& m = table[locate(word)];
            if (m.word != word) return;
            m.pos = m.stamp == epoch ? -1 : p;
            m.stamp = epoch;
        });
        hits.clear();
        for (size_t qp = 0; qp + k <= slot.size(); qp += 2) {
            if (slot[qp] == SIZE_MAX) continue;
            auto& m = table[slot[qp]];
            if (m.stamp == epoch && m.pos >= 0) hits.push_back({(int)qp, m.pos});
        }
        if (hits.size() < 5) return false;
        int ns = 0, cq = 0, ct = 0, mi = 0, mb = 0;
        if (!pair_chain(hits, k, ns, cq, ct, mi, mb, &qlo, &qhi, &tlo, &thi)) return false;
        qcov = cq;
        mbase = mb;
        max_indel_diff = std::abs((qhi - qlo) - (thi - tlo));
        int cur = 0;
        max_miss_run = 0;
        for (int p = qlo; p <= qhi - k; ++p) {
            if (slot[p] == SIZE_MAX || table[slot[p]].stamp == epoch) cur = 0;
            else max_miss_run = std::max(max_miss_run, ++cur);
        }
        return (ns >= 5 && cq >= 80);
    }
};

struct ContigEvidence {
    uint32_t tag;
    int qlo = 0, qhi = 0, tlo = 0, thi = 0, qcov = 0, mb = 0, idiff = 0, miss = 0;
};
struct ContigPrediction {
    vector<ContigEvidence> matches;
    bool capped = false;
};

// Compute the geometric work in parallel as if every prior contig survived.
// A rejection can only affect the top set if it removes one of the leaders
// or frees a slot in a capped posting. In either case re-rank against the
// exact surviving prefix. Support and orientation updates remain serial.
template<class Decide>
static void greedy_contigs(vector<Iso>& r, vector<uint32_t>& ids, ContigIndex& index,
                           bool distinct, int dup_tol, Decide&& discard) {
    using Evidence = ContigEvidence;
    index.order(ids);
    const size_t n = ids.size();
    vector<uint8_t> removed(n), changed(index.offset.size());
    struct Scratch {
        ContigQuery query;
        vector<int> votes;
        vector<uint32_t> touched;
        vector<pair<int, uint32_t>> best;
    };
    auto predict = [&](size_t i, Scratch& s, const vector<Evidence>* prior) {
        ContigPrediction out;
        s.votes.resize(2 * n);
        s.touched.clear();
        s.best.clear();
        for (auto word : index.queries[ids[i]]) {
            uint32_t prev = UINT32_MAX;
            unsigned used = 0;
            for (size_t p = index.offset[word]; p < index.offset[word + 1]; ++p) {
                uint32_t t = index.posting[p];
                if ((t >> 1) >= i) break;
                if (removed[t >> 1] || (distinct && t == prev)) continue;
                if (!distinct && used == ContigIndex::cap) { out.capped = true; break; }
                if (!s.votes[t]++) s.touched.push_back(t);
                prev = t;
                ++used;
            }
        }
        for (auto t : s.touched) {
            if (s.votes[t] >= 4) s.best.push_back({s.votes[t], t});
            s.votes[t] = 0;
        }
        // The ordered ID of a surviving parent is monotone in its original
        // position, so this tie break is unchanged by skipping removed IDs.
        size_t take = std::min<size_t>(16, s.best.size());
        std::partial_sort(s.best.begin(), s.best.begin() + take, s.best.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        const string& q = r[ids[i]].seq;
        bool prepared = false;
        out.matches.reserve(take);
        for (size_t j = 0; j < take; ++j) {
            uint32_t tag = s.best[j].second;
            if (prior) {
                auto x = std::find_if(prior->begin(), prior->end(), [tag](const Evidence& a) { return a.tag == tag; });
                if (x != prior->end()) { out.matches.push_back(*x); continue; }
            }
            Evidence e{tag};
            const string& t = r[ids[tag >> 1]].seq;
            if (!distinct || t.size() > q.size() + dup_tol) {
                if (!prepared) { s.query.prepare(q); prepared = true; }
                if (!s.query.chain(t, tag & 1, e.qlo, e.qhi, e.tlo, e.thi, e.qcov, e.mb, e.idiff, e.miss)) e.qcov = 0;
            }
            out.matches.push_back(e);
        }
        return out;
    };
    vector<ContigPrediction> predictions(n);
#pragma omp parallel
    {
        Scratch scratch;
#pragma omp for schedule(dynamic, 8)
        for (size_t i = 0; i < n; ++i) predictions[i] = predict(i, scratch, nullptr);
    }
    Scratch scratch;
    for (size_t i = 0; i < n; ++i) {
        auto& p = predictions[i];
        bool refresh = false;
        for (auto& e : p.matches) if (removed[e.tag >> 1]) { refresh = true; break; }
        if (p.capped && !refresh)
            for (auto w : index.queries[ids[i]]) if (changed[w]) { refresh = true; break; }
        if (refresh) p = predict(i, scratch, &p.matches);
        if (!discard(r[ids[i]], p.matches)) continue;
        removed[i] = 1;
        if (!distinct) {
            for (auto& strand : index.keys[ids[i]])
                for (auto w : strand)
                    if (index.offset[w+1] - index.offset[w] > ContigIndex::cap) changed[w] = 1;
        }
    }
    size_t keep = 0;
    for (size_t i = 0; i < n; ++i) if (!removed[i]) ids[keep++] = ids[i];
    ids.resize(keep);
}

static void consolidate(vector<Iso>& r, const Cfg& cf, int D) {
    // Cross-locus post-polish consolidation (exact 13-mer chaining over polished contigs):
    //   1) Collapse near-identical contigs split across loci by mutual-overlap bounds;
    //   2) Absorb unsharp truncated degradation cohorts into their full-length parent (preserving sharp alt-TSS/nested genes);
    //   3) Remove residual fused chimeric contigs whose disjoint left & right halves match two higher-support kept contigs.
    if (r.size() > 1) {
        vector<uint32_t> ids(r.size());
        std::iota(ids.begin(), ids.end(), 0u);
        std::stable_sort(ids.begin(), ids.end(), [&](uint32_t i, uint32_t j) {
            const Iso& a = r[i];
            const Iso& b = r[j];
            int sa = a.n_own + a.n_abs, sb = b.n_own + b.n_abs;
            if (sa != sb) return sa > sb;
            if (a.seq.size() != b.seq.size()) return a.seq.size() > b.seq.size();
            return a.seq < b.seq;
        });
        const int dup_tol = std::max(1, D - 1);
        ContigIndex index(r, cf.stranded);
        greedy_contigs(r, ids, index, false, dup_tol, [&](Iso& cand, const vector<ContigEvidence>& matches) {
            const int ql = (int)cand.seq.size();
            const int c_sup = cand.n_own + cand.n_abs;
            bool drop = false;
            struct Arm { int qlo, qhi, p_sup; uint32_t kid; };
            vector<Arm> arms;
            for (const auto& e : matches) {
                if (!e.qcov) continue;
                uint32_t kid = e.tag >> 1;
                bool rev = (e.tag & 1u) != 0;
                Iso& par = r[ids[kid]];
                const int pl = (int)par.seq.size();
                const int p_sup = par.n_own + par.n_abs;
                const int qlo = e.qlo, qhi = e.qhi, tlo = e.tlo, thi = e.thi;
                const int qcov = e.qcov, mb = e.mb, idiff = e.idiff, max_miss = e.miss;
                // Require contiguous ungapped match with no swapped-exon bubble before collapsing!
                const int qspan = std::max(1, qhi - qlo);
                const bool ungapped = (idiff <= dup_tol && mb * 100 >= qspan * 70 && max_miss < std::max(35, D + 15));
                // (a) Cross-locus near-identical duplicate collapse (length diff < D, ungapped >= 85% span)
                if (ungapped && std::abs(ql - pl) <= dup_tol && qcov * 100 >= ql * 85 && (thi - tlo) * 100 >= pl * 85) {
                    par.n_abs += c_sup;
                    par.vt += rev ? -cand.vt : cand.vt;
                    par.vo += rev ? -cand.vo : cand.vo;
                    drop = true;
                    break;
                }
                // Collect disjoint cross-gene arm alignments for low-frequency residual chimeric-contig detection
                // (< 10% of each parent gene preserves biological tandem repeats like UBB/UBC and convergent 3'-UTR readthroughs).
                if (ql >= 350 && qcov >= 120 && qcov * 100 < ql * 82 && p_sup >= 10 * c_sup) {
                    arms.push_back({qlo, qhi, p_sup, kid});
                }
            }
            if (!drop && arms.size() >= 2) {
                for (size_t a = 0; a < arms.size() && !drop; ++a) {
                    for (size_t b = a + 1; b < arms.size(); ++b) {
                        if (arms[a].kid == arms[b].kid) continue;
                        const Arm* L_arm = &arms[a];
                        const Arm* R_arm = &arms[b];
                        if (L_arm->qlo > R_arm->qlo) std::swap(L_arm, R_arm);
                        int ov = L_arm->qhi - R_arm->qlo;
                        int span_l = L_arm->qhi - L_arm->qlo;
                        int span_r = R_arm->qhi - R_arm->qlo;
                        int tot_cov = std::max(0, span_l + span_r - std::max(0, ov));
                        if (ov <= 200 && L_arm->qlo <= 150 && (ql - R_arm->qhi) <= 150 && tot_cov * 100 >= ql * 75) {
                            drop = true;
                            break;
                        }
                    }
                }
            }
            return drop;
        });
        // Pass 2 (length descending over surviving non-chimeric contigs): absorb ungapped contained fragments
        // into longer parents (preserving sharp-end alt-TSS >= 0.25x parent and sharp interior promoters).
        if (ids.size() > 1) {
            std::stable_sort(ids.begin(), ids.end(), [&](uint32_t i, uint32_t j) {
                const Iso& a = r[i];
                const Iso& b = r[j];
                if (a.seq.size() != b.seq.size()) return a.seq.size() > b.seq.size();
                int sa = a.n_own + a.n_abs, sb = b.n_own + b.n_abs;
                if (sa != sb) return sa > sb;
                return a.seq < b.seq;
            });
            greedy_contigs(r, ids, index, true, dup_tol, [&](Iso& cand, const vector<ContigEvidence>& matches) {
                const int ql = (int)cand.seq.size();
                const int c_sup = cand.n_own + cand.n_abs;
                bool drop = false;
                for (const auto& e : matches) {
                    if (!e.qcov) continue;
                    uint32_t kid = e.tag >> 1;
                    bool rev = (e.tag & 1u) != 0;
                    Iso& par = r[ids[kid]];
                    const int pl = (int)par.seq.size();
                    const int p_sup = par.n_own + par.n_abs;
                    const int qlo = e.qlo, qhi = e.qhi, tlo = e.tlo, thi = e.thi;
                    const int qcov = e.qcov, mb = e.mb, idiff = e.idiff, max_miss = e.miss;
                    const int qspan = std::max(1, qhi - qlo);
                    const bool ungapped = (idiff <= dup_tol && mb * 100 >= qspan * 70 && max_miss < std::max(35, D + 15));
                    if (ungapped && qcov * 100 >= ql * 85 && qlo <= 100 && (ql - qhi) <= 100) {
                        bool shares_end = (tlo <= 120 || (pl - thi) <= 120);
                        bool is_sharp_iso = (cand.sharp_5p && cand.sharp_3p);
                        if ((shares_end && (!is_sharp_iso || c_sup * 4 < p_sup)) ||
                            (!is_sharp_iso && c_sup * 4 < p_sup)) {
                            par.n_abs += c_sup;
                            par.vt += rev ? -cand.vt : cand.vt;
                            par.vo += rev ? -cand.vo : cand.vo;
                            drop = true;
                            break;
                        }
                    }
                }
                return drop;
            });
        }
        vector<Iso> kept;
        kept.reserve(ids.size());
        for (auto i : ids) kept.push_back(std::move(r[i]));
        r.swap(kept);
    }
}

static std::pair<int, int> choose_seed_kw(double eps, double G, const Cfg& cf) {
    // seeds: shortest length that is unique in the sample, longer while >= 74% of seeds
    // survive two reads' errors; density so that a 200-base overlap still shares ~8 seeds
    int k = cf.k ? cf.k
                 : (std::max((int)std::ceil(std::log(std::max(16.0, 2 * G)) / std::log(4.0)),
                             std::min(31, (int)(0.15 / std::max(eps, 1e-3)))) | 1);
    k = std::min(31, std::max(11, k | 1));
    int w_raw = cf.w ? cf.w : std::max(3, ((int)(25 * std::pow(1.0 - eps, 2.0 * k)) - 1) | 1);
    // Guarantee sm = k - w + 1 >= 6 ALWAYS (prevents negative-shift UB & sh[-2] underflow at eps in [0.009, 0.036] and on nulls!)
    int w_max = std::max(1, k - 5);
    if ((w_max & 1) == 0 && w_max > 1) --w_max;
    int w = std::min(w_raw, w_max);
    if (w > 1 && (w & 1) == 0) --w;
    return {k, w};
}

static vector<Iso> run_layout_pass(vector<Read>& R, Cfg cf, int k, int w, double eps, int D,
                                   vector<Read>* out_unclustered, Timer& tm) {
    auto order = [&]() {
        R.erase(std::remove_if(R.begin(), R.end(), [](const Read& r) { return r.size() < 100; }), R.end());
        std::sort(R.begin(), R.end(), Read::before);
    };
    order();
    if (R.empty()) return {};
    double G = 0;
    for (auto& r : R) G += r.size();
    cf.eps = eps;
    if (cf.verbose)
        fprintf(stderr, "[layout] reads=%zu bases=%.1fM k=%d w=%d eps=%.4f D=%d %.1fs\n", R.size(), G / 1e6, k, w, eps, D,
                tm.s());
    auto seq = [&](size_t i) { return R[i].seq(); };
    SeedPlan plan(R.size(), cf.threads, k, w, seq);
    auto group = [&]<class Slot, class Pos>() {
        SeedTable<Slot, Pos> index(std::move(plan), seq);
        if (cf.verbose) fprintf(stderr, "[layout] seeds k=%d w=%d n=%zu %.1fs\n", k, w, index.hits.size(), tm.s());
        for (size_t i = 0; i < R.size(); ++i) R[i].source = i;
        Overlaps<Pos> ov(R.size(), cf.threads);
        if (cf.chim)
            for (int it = 0; it < 2; ++it) {
                vector<ChimSplit> ch;
                cluster_reads(R, cf, k, w, index, ov, &ch);
                if (ch.empty()) break;
                const size_t old_n = R.size();
                for (auto& c : ch) {
                    Read& r = R[c.r];
                    Read b;
                    const size_t length = r.size();
                    string left = r.seq(), lq = r.qual();
                    string right = left.substr((size_t)c.r_beg), rq;
                    left.resize((size_t)c.l_end);
                    if (!lq.empty()) {
                        rq = lq.substr((size_t)c.r_beg);
                        lq.resize((size_t)c.l_end);
                    }
                    b.tail = r.tail > 0 ? r.tail : 0;
                    int original_flip = r.flip;
                    b.flip = r.flip;
                    r.tail = r.tail < 0 ? r.tail : 0;
                    // Trim newly exposed internal linkers at the cut ends only.
                    int ta_l = tail_len(left, 'A', true);
                    if (ta_l > 0 && ta_l + 50 <= (int)left.size()) {
                        left.resize(left.size() - ta_l);
                        if (!lq.empty()) lq.resize(left.size());
                    }
                    int tt_r = tail_len(right, 'T', false);
                    if (tt_r > 0 && tt_r + 50 <= (int)right.size()) {
                        right.erase(0, (size_t)tt_r);
                        if (!rq.empty()) rq.erase(0, (size_t)tt_r);
                    }
                    r.canonical(left, lq, cf.stranded);
                    b.canonical(right, rq, cf.stranded);
                    index.split(r, b, length - b.size(), original_flip);
                    R.push_back(std::move(b));
                }
                order();
                ov.reorder(R);
                index.reorder(R, old_n);
            }
        return cluster_reads(R, cf, k, w, index, ov);
    };
    auto sized = [&]<class Slot>() {
        return R.empty() || R.front().size() <= UINT16_MAX
            ? group.template operator()<Slot, uint16_t>() : group.template operator()<Slot, uint32_t>();
    };
    auto L = plan.narrow() ? sized.template operator()<uint32_t>() : sized.template operator()<uint64_t>();
    // Track reads that remained unclustered singletons at this (k, w) so a noisier
    // subpopulation in a bimodal/multimodal library can be re-calibrated on its own divergence.
    vector<uint8_t> clustered;
    if (out_unclustered) {
        clustered.assign(R.size(), 0);
        for (const auto& loc : L)
            for (uint32_t ri : loc.rid) clustered[ri] = 1;
    }
    vector<LState> S(L.size());
    std::array<double, 8> st{};
    Calib cal;
    cal.blk.eps_err = cal.skp.eps_err = cal.end.eps_err = cf.eps;
    cal.es = std::max(eps * 0.33, 1e-4);
    cal.ei = std::max(eps * 0.2, 1e-4);
    cal.ed = std::max(eps * 0.5, 1e-4);
    cal.qm.uniform(cal.es, cal.ei, cal.ed);
    {
        vector<size_t> pick;
        for (size_t i = 0; i < L.size(); ++i)
            if (L[i].rid.size() >= 2) pick.push_back(i);
        const size_t np = std::min<size_t>(pick.size(), 1200);
        QModel::Counts C;
#pragma omp parallel
        {
            QModel::Counts c;
            std::array<double, 8> s{};
#pragma omp for schedule(dynamic, 1)
            for (size_t z = 0; z < np; ++z) {
                size_t i = pick[(size_t)((double)(z)*z / ((double)np * np) * pick.size())];
                if (z && i == pick[(size_t)((double)(z - 1) * (z - 1) / ((double)np * np) * pick.size())]) continue;
                if (L[i].rid.size() <= 1000) {
                    LState tmp_cal;
                    Builder(R, L[i], (int)i, cf, eps, D, cal, tmp_cal, s).run(&c);
                } else {
                    Locus sub;
                    sub.rid.reserve(1000);
                    sub.flip.reserve(1000);
                    const size_t nr = L[i].rid.size();
                    for (size_t ksub = 0; ksub < 1000; ++ksub) {
                        size_t idx = (ksub * nr) / 1000;
                        sub.rid.push_back(L[i].rid[idx]);
                        sub.flip.push_back(L[i].flip[idx]);
                    }
                    LState tmp_cal;
                    Builder(R, sub, (int)i, cf, eps, D, cal, tmp_cal, s).run(&c);
                }
            }
#pragma omp critical
            C.add(c);
        }
        cal.qm.fit(C, cal.es, cal.ei, cal.ed);
        if (cf.verbose)
            fprintf(stderr, "[layout] calibrated on %zu loci: sub=%.4f ins=%.4f del=%.4f  %.1fs\n", np, cal.es, cal.ei, cal.ed,
                    tm.s());
    }
    long ndup = 0;
#pragma omp parallel reduction(+ : ndup)
    {
        std::array<double, 8> s{};
#pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < L.size(); ++i) {
            Builder b(R, L[i], (int)i, cf, eps, D, cal, S[i], s);
            S[i].li = (int)i;
            b.run(nullptr);
            ndup += b.ndup;
        }
#pragma omp critical
        for (int z = 0; z < 8; ++z) st[z] += s[z];
    }
    if (cf.verbose)
        fprintf(stderr,
                "[layout] segments %0.f recurrent + %.0f single, duplicates merged %ld, unplaced %.0f, pseudo-genome %.1f Mb, "
                "divergence %.4f, edits %.0f  %.1fs\n",
                st[0], st[1], ndup, st[2], st[3] / 1e6, st[4] / std::max(1.0, st[5]), st[6], tm.s());
    {
        size_t c1 = 0, c2 = 0, c3 = 0;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : c1, c2, c3)
        for (size_t i = 0; i < S.size(); ++i) {
            if (S[i].S.empty()) continue;
            for (int r = 0; r < 4; ++r) {
                auto p = prune(S[i], cf, D, cal);
                c1 += p.blocks;
                c2 += p.skips;
                c3 += p.ends;
                if (p.blocks + p.skips + p.ends == 0) break;
            }
        }
        if (cf.verbose) fprintf(stderr, "[layout] final pruning: blocks %zu skips %zu ends %zu\n", c1, c2, c3);
    }
    vector<vector<Iso>> O(S.size());
#pragma omp parallel for schedule(dynamic, 4)
    for (size_t i = 0; i < S.size(); ++i)
        if (!S[i].S.empty()) call_locus(S[i], D, cal, O[i]);
    vector<Iso> r;
    for (auto& v : O)
        for (auto& x : v) r.push_back(std::move(x));
    if (out_unclustered) {
        out_unclustered->clear();
        for (size_t i = 0; i < R.size(); ++i)
            if (!clustered[i]) out_unclustered->push_back(std::move(R[i]));
    }
    vector<LState>().swap(S);
    vector<Locus>().swap(L);
    vector<vector<Iso>>().swap(O);
    vector<Read>().swap(R);
    return r;
}

static vector<Iso> run_layout(vector<Read>& R, Cfg cf, int* out_k = nullptr) {
    Timer tm;
    R.erase(std::remove_if(R.begin(), R.end(), [](const Read& r) { return r.size() < 100; }), R.end());
    std::sort(R.begin(), R.end(), Read::before);
    Pilot pi = pilot_error(R, cf.threads, cf.stranded);
    double G = 0;
    for (auto& r : R) G += r.size();
    double eps = cf.eps > 0 ? cf.eps : pi.eps;
    auto [k, w] = choose_seed_kw(eps, G, cf);
    if (out_k) *out_k = k;
    int D = cf.D > 0 ? cf.D : pi.D;
    int D_max = D;
    vector<Read> unclustered;
    const bool allow_residual = (!cf.k && !cf.w && cf.eps <= 0.0 && (k > 11 || w > 3));
    vector<Iso> r = run_layout_pass(R, cf, k, w, eps, D, allow_residual ? &unclustered : nullptr, tm);
    // Residual pass(es) on unclustered reads: if a noisier subpopulation (e.g., Q12-Q13 simplex reads
    // mixed into a Q20+ HiFi/duplex library) was left unclustered at sparse (k, w), calibrate
    // (k2, w2, eps2) strictly on the unclustered subset against the full-library collision floor G
    // and re-run whenever (k2, w2) < (prev_k, prev_w) lexicographically (shorter k2, or same k2
    // with denser syncmer window w2). Uniform libraries exit immediately with zero extra work.
    int prev_k = k, prev_w = w;
    while (allow_residual && (prev_k > 11 || prev_w > 3) && unclustered.size() >= 4) {
        std::sort(unclustered.begin(), unclustered.end(), Read::before);
        Pilot pi2 = pilot_error(unclustered, cf.threads, cf.stranded);
        if (pi2.npairs < 4) break;
        auto [k2, w2] = choose_seed_kw(pi2.eps, G, cf);
        if (k2 > prev_k || (k2 == prev_k && w2 >= prev_w)) break;
        int D2 = cf.D > 0 ? cf.D : pi2.D;
        D_max = std::max(D_max, D2);
        vector<Read> next_unclustered;
        vector<Iso> r2 = run_layout_pass(unclustered, cf, k2, w2, pi2.eps, D2,
                                         (k2 > 11 || w2 > 3) ? &next_unclustered : nullptr, tm);
        for (auto& x : r2) r.push_back(std::move(x));
        prev_k = k2;
        prev_w = w2;
        unclustered.swap(next_unclustered);
    }
    vector<Read>().swap(unclustered);
    consolidate(r, cf, D_max);
    if (cf.verbose) fprintf(stderr, "[layout] done %.1fs\n", tm.s());
    return r;
}
}  // namespace wl
