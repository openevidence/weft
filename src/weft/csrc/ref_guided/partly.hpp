// Transcripts of the annotation of which the molecules show a part only: some of the introns, or just an exon. Some of these
// are there, and the sample is not deep enough to show more of them; others share what is seen with transcripts that are
// there. Halves of the sample teach which is which: what a half shows in part the whole knows better. Where the whole shows
// a part only, too, what has been learned so far says how likely it is there, and that teaches as well. A deeper sample
// holds more mistakes, so that the same evidence says less in it. How much less if it is twice as deep is seen one step
// before: where quarters teach, and halves are asked.
#pragma once
#include "amounts.hpp"
#include "learn.hpp"

namespace weft::rg {

class Partly {
    // What a view of the sample says about such a transcript
    enum { SHARE, TAKES, MISSING, INTRONS, SPLICED, EXPLAINED, MANY, EXPECTED, BEHIND, PASSED, N };
    static_assert((int)N != (int)evidence::N, "learners tell the evidence for transcripts by its size");
    typedef array<Short, N> Known;
    static constexpr int VIEWS = 5;  // the whole sample, two halves of it, and a half of each of these
    typedef array<float, VIEWS> Views;
    static Views views(const Molecules& M, size_t i) {
        Views w{};
        const int half = M.side(i, 0);
        w[0] = w[1 + half] = M.weight(i);
        if (M.side(i, 1)) w[3 + half] = w[0];
        return w;
    }
    static void add(Views& a, const Views& b) {
        for (int z = 0; z < VIEWS; ++z) a[z] += b[z];
    }
    struct At {  // where one of the annotation lies on the chromosome
        int lo, hi, k;
    };
    struct Seen {
        int segment, strand, length, introns, many;  // many: of the annotation, that share molecules with it
        At at;
        float p;                     // how likely it is there if it is considered already, or -1
        array<int, VIEWS> shown{};   // introns
        Views fit{}, takes{};        // molecules that fit it, and its share of these
        Views spliced{}, explained{};  // those with an intron of it; those that fit another one as well, shown as a whole
        Views all{}, most{};         // the molecules of its gene, and what the main transcript there takes
        Views passed{};              // those that go another way where an intron is missing, most over these
    };
    const Sample& S;
    const int D;
    vector<vector<At>> at;  // by strand of a chromosome
    vector<int> longest;
    vector<double> like;  // how well a molecule fits, by the classes of its distances from both ends
    static constexpr int LAST = Away::LAST, CODES = 1 << 11;
    static int code(int from_begin, int to_end, bool whole) {
        const int a = Away::far(from_begin), b = Away::far(to_end);
        return whole << 10 | ((whole ? a : std::min(0, a)) + LAST) | ((whole ? b : std::min(0, b)) + LAST) << 5;
    }

    Partly(const Sample& s, const Ends& ends, int d) : S(s), D(d), at(2 * s.chrom.size()), longest(at.size(), 0), like(CODES, 0) {
        for (size_t c = 0; c < at.size(); ++c) {
            const auto& K = S.guide.on(c / 2, c % 2);
            for (int k = 0; k < K.size(); ++k) {
                Block b = K.span[K.from[k]];
                for (u32 i = K.from[k]; i < K.from[k + 1]; ++i) b = {std::min(b.first, K.span[i].first), std::max(b.second, K.span[i].second)};
                if (c % 2) b = {-b.second, -b.first};
                at[c].push_back({b.first, b.second, k}), longest[c] = std::max(longest[c], b.second - b.first);
            }
            std::sort(at[c].begin(), at[c].end(), [](const At& a, const At& b) { return std::tie(a.lo, a.k) < std::tie(b.lo, b.k); });
        }
        const Away law(ends);
        for (int c = 0; c < CODES; ++c) {
            const int a = (c & 31) - LAST, b = (c >> 5 & 31) - LAST;
            if (std::max(std::abs(a), std::abs(b)) <= LAST) like[c] = law.likely(0, a, c >> 10) * law.likely(1, b, c >> 10);
        }
    }
    vector<Block> exons(int chrom, int strand, const At& a) const {  // along the chromosome
        const auto& K = S.guide.on(chrom, strand);
        const Block* x = K.introns(a.k);
        vector<Block> e;
        int from = strand ? -a.hi : a.lo;
        for (int i = 0; i < K.length(a.k); ++i) e.push_back({from, x[i].first}), from = x[i].second;
        e.push_back({from, strand ? -a.lo : a.hi});
        if (strand) {
            std::reverse(e.begin(), e.end());
            for (auto& b : e) b = {-b.second, -b.first};
        }
        return e;
    }

    // Molecules, by strand and introns, that have an intron where one of the given ones lies, but not this one itself. given:
    // calls put(left, right, strand, number) for each, and gets the number of its place
    template <class Fn>
    static vector<Views> elsewhere(const std::map<vector<int>, Views>& ways, Fn given) {
        typedef array<int, 3> Intron;
        typedef array<double, VIEWS> Many;
        vector<Intron> x;
        given([&](int l, int r, int strand, int&) { x.push_back({strand, l, r}); });
        std::sort(x.begin(), x.end());
        x.erase(std::unique(x.begin(), x.end()), x.end());
        given([&](int l, int r, int strand, int& number) { number = std::lower_bound(x.begin(), x.end(), Intron{strand, l, r}) - x.begin(); });
        vector<Many> n(x.size(), Many{});
        auto count = [](Many& a, const auto& b, double sign) {
            for (int z = 0; z < VIEWS; ++z) a[z] += sign * b[z];
        };
        for (int strand : {0, 1}) {
            // The introns of a molecule that lie across a given one follow each other. So it is found once if it counts for each
            // of these, and for each two neighbours less. Such introns end after the given one begins, and begin before it ends
            struct Pair {
                int end, begin;
                double sign;
                const Views* w;
            };
            vector<Pair> v;
            vector<int> begins;
            for (auto& w : ways) {
                const auto& q = w.first;
                if (q[0] != 2 && q[0] != strand) continue;
                for (size_t j = 1; j < q.size(); j += 2) {
                    v.push_back({q[j + 1], q[j], 1, &w.second}), begins.push_back(q[j]);
                    if (j > 1) v.push_back({q[j - 1], q[j], -1, &w.second});
                    const auto a = std::lower_bound(x.begin(), x.end(), Intron{strand, q[j], q[j + 1]});
                    if (a != x.end() && *a == Intron{strand, q[j], q[j + 1]}) count(n[a - x.begin()], w.second, -1);
                }
            }
            std::sort(begins.begin(), begins.end()), begins.erase(std::unique(begins.begin(), begins.end()), begins.end());
            std::sort(v.begin(), v.end(), [](const Pair& a, const Pair& b) { return a.end > b.end; });
            vector<Many> tree(begins.size() + 1, Many{});  // sums over those that begin before a place
            size_t k = 0;
            for (int i = x.size() - 1; i >= 0; --i) {  // from the last begin to the first
                if (x[i][0] != strand) continue;
                for (; k < v.size() && v[k].end > x[i][1]; ++k)
                    for (size_t t = std::lower_bound(begins.begin(), begins.end(), v[k].begin) - begins.begin() + 1; t < tree.size(); t += t & -t)
                        count(tree[t], *v[k].w, v[k].sign);
                for (size_t t = std::lower_bound(begins.begin(), begins.end(), x[i][2]) - begins.begin(); t > 0; t -= t & -t) count(n[i], tree[t], 1);
            }
        }
        vector<Views> most(x.size());
        for (size_t i = 0; i < x.size(); ++i)
            for (int z = 0; z < VIEWS; ++z) most[i][z] = std::max(0.0, n[i][z]);
        return most;
    }

    // What the molecules of a segment say about each; T: those that are considered already
    vector<Seen> look(int g, const vector<const Transcript*>& T) const {
        const Segment& s = S.segment[g];
        struct One {
            Exonic e;
            int strand;
            At at;  // of the annotation, or none
            float p;
        };
        vector<One> v;
        for (int strand : {0, 1}) {
            const auto& K = S.guide.on(s.chrom, strand);
            const auto& all = at[2 * s.chrom + strand];
            std::map<int, float> known;
            for (auto* t : T) {
                if (t->home->strand != strand) continue;
                const vector<Block> in = introns(*t);
                const int k = K.find(in.data(), in.size());
                if (k >= 0)
                    known[k] = t->p;
                else if (t->p >= 0.5)
                    v.push_back({Exonic(t->exons()), strand, {0, 0, -1}, t->p});
            }
            for (auto a = std::lower_bound(all.begin(), all.end(), s.from - longest[2 * s.chrom + strand], [](const At& x, int y) { return x.lo < y; });
                 a != all.end() && a->lo < s.to; ++a) {
                if (a->hi <= s.from) continue;
                const auto p = known.find(a->k);
                v.push_back({Exonic(exons(s.chrom, strand, *a)), strand, *a, p == known.end() ? -1 : p->second});
            }
        }
        vector<Seen> out;
        if (v.empty()) return out;
        std::stable_sort(v.begin(), v.end(), [](const One& a, const One& b) { return a.e.exon[0].first < b.e.exon[0].first; });
        const int m = v.size();
        vector<Exonic> e;
        for (auto& x : v) e.push_back(std::move(x.e));
        vector<int> up(m), first(m + 1, 0);  // genes; and the introns of each
        for (int k = 0; k < m; ++k) up[k] = k, first[k + 1] = first[k] + e[k].exon.size() - 1;
        const Overlap overlap(e, D);
        vector<Views> fit(m, Views{}), spliced(m, Views{}), intron(first[m], Views{});
        std::map<vector<int>, Views> found, ways;  // molecules, by all that they fit, and how; and by their strand and introns
        vector<int> f, q, near;
        Source source(s.part);
        source.each([&](const Molecules& M, size_t i) {
            const Block* b = M[i];
            const int n = M.blocks(i), lo = b[0].first, hi = b[n - 1].second, strand = M.strand(i);
            const Views w = views(M, i);
            f.clear();
            overlap.find(M, i, near);
            for (int k : near) {
                const auto& exon = e[k].exon;
                if ((strand != 2 && strand != v[k].strand) || !fits(M, i, exon, D)) continue;
                const auto d = e[k].away(lo, hi);
                f.push_back(k * CODES + code(d[v[k].strand], d[!v[k].strand], M.whole(i)));
                add(fit[k], w);
                bool some = false;
                for (int j = 1; j < n; ++j) {
                    if (j == M.cut[i]) continue;
                    const int after = std::lower_bound(exon.begin(), exon.end(), b[j].first, [](const Block& x, int y) { return x.first < y; }) - exon.begin();
                    add(intron[first[k] + after - 1], w), some = true;
                }
                if (some) add(spliced[k], w);
            }
            if (!f.empty()) add(found.emplace(f, Views{}).first->second, w);
            q.assign(1, strand);
            for (int j = 1; j < n; ++j)
                if (j != M.cut[i]) q.push_back(b[j - 1].second), q.push_back(b[j].first);
            if (q.size() > 1) add(ways.emplace(q, Views{}).first->second, w);
        });
        vector<int> place(first[m]);
        const vector<Views> passed = elsewhere(ways, [&](auto put) {
            for (int k = 0; k < m; ++k)
                for (int j = first[k]; j < first[k + 1]; ++j) put(e[k].exon[j - first[k]].second, e[k].exon[j - first[k] + 1].first, v[k].strand, place[j]);
        });
        auto root = [&](int x) {
            while (up[x] != x) x = up[x] = up[up[x]];
            return x;
        };
        for (auto& x : found)
            for (int y : x.first) {
                const int a = root(y / CODES), b = root(x.first[0] / CODES);
                up[std::max(a, b)] = std::min(a, b);
            }
        vector<int> many(m, 0);
        vector<Views> all(m, Views{}), most(m, Views{}), takes(m), explained(m, Views{});
        vector<array<int, VIEWS>> shown(m);
        for (auto& x : found) add(all[root(x.first[0] / CODES)], x.second);
        vector<double> rate(m), got(m), size(m);
        for (int k = 0; k < m; ++k) size[k] = S.places(e[k].length) + S.wholes, many[root(k)] += v[k].at.k >= 0;
        for (int z = 0; z < VIEWS; ++z) {
            std::fill(rate.begin(), rate.end(), 1.0);
            for (int round = 0; round < 100; ++round) {
                std::fill(got.begin(), got.end(), 0.0);
                for (auto& x : found) {
                    if (!(x.second[z] > 0)) continue;
                    double d = 0;
                    for (int y : x.first) d += rate[y / CODES] * like[y % CODES];
                    if (d > 0)
                        for (int y : x.first) got[y / CODES] += x.second[z] * rate[y / CODES] * like[y % CODES] / d;
                }
                double change = 0;
                for (int k = 0; k < m; ++k) change = std::max(change, std::fabs(got[k] - rate[k] * size[k])), rate[k] = got[k] / size[k];
                if (change < 1e-2) break;
            }
            for (int k = 0; k < m; ++k) {
                takes[k][z] = got[k], most[root(k)][z] = std::max(most[root(k)][z], takes[k][z]), shown[k][z] = 0;
                for (int j = first[k]; j < first[k + 1]; ++j) shown[k][z] += intron[j][z] > 0;
            }
            auto there = [&](int k) { return v[k].p >= 0.5 && shown[k][z] == first[k + 1] - first[k]; };
            for (auto& x : found) {
                if (!(x.second[z] > 0)) continue;
                int others = 0;
                for (int y : x.first) others += there(y / CODES);
                for (int y : x.first)
                    if (others > there(y / CODES)) explained[y / CODES][z] += x.second[z];
            }
        }
        for (int k = 0; k < m; ++k) {
            if (v[k].at.k < 0 || !(fit[k][0] > 0)) continue;
            const int r = root(k);
            Views other{};
            for (int z = 0; z < VIEWS; ++z)
                for (int j = first[k]; j < first[k + 1]; ++j)
                    if (!(intron[j][z] > 0)) other[z] = std::max(other[z], passed[place[j]][z]);
            out.push_back({g, 2 * s.chrom + v[k].strand, e[k].length, first[k + 1] - first[k], many[r], v[k].at, v[k].p, shown[k],
                           fit[k], takes[k], spliced[k], explained[k], all[r], most[r], other});
        }
        return out;
    }
    static Known known(const Seen& s, int z) {
        auto few = [](double x) { return std::log(std::max(x, 0.25)); };
        const int missing = s.introns - s.shown[z];
        Known x;
        x[SHARE] = s.takes[z] / std::max(1e-9f, s.all[z]), x[TAKES] = few(s.takes[z]);
        x[MISSING] = missing, x[INTRONS] = s.introns, x[SPLICED] = few(s.spliced[z]);
        x[EXPLAINED] = s.explained[z] / s.fit[z], x[MANY] = s.many;
        x[EXPECTED] = few(s.takes[z]) + std::log((double)missing / s.length);  // molecules that would show what is missing
        x[BEHIND] = few(s.most[z]) - few(s.takes[z]), x[PASSED] = few(s.passed[z]);
        return x;
    }
    static bool in_part(const Seen& s, int z) { return s.fit[z] > 0 && s.shown[z] < s.introns; }

    // Log odds a + b x of what happens with probability y: the likeliest numbers. They count as 0 and 1 before, give or take
    // one
    static void line(const vector<float>& x, const vector<float>& y, array<double, 2>& law, int th) {
        struct Slope {
            Sum g[2], h[3];
            void operator+=(const Slope& o) {
                for (int i : {0, 1}) g[i] += o.g[i];
                for (int i : {0, 1, 2}) h[i] += o.h[i];
            }
        };
        for (int round = 0; round < 50; ++round) {
            const Slope s = sum<Slope>(x.size(), th, [&](size_t from, size_t to, Slope& s) {
                for (size_t i = from; i < to; ++i) {
                    const double p = 1 / (1 + std::exp(-law[0] - law[1] * x[i])), q = p * (1 - p), d = y[i] - p;
                    s.g[0] += d, s.g[1] += d * x[i], s.h[0] += q, s.h[1] += q * x[i], s.h[2] += q * x[i] * x[i];
                }
            });
            const double g0 = s.g[0] - law[0], g1 = s.g[1] - (law[1] - 1), a = s.h[0] + 1, b = s.h[1], c = s.h[2] + 1, det = a * c - b * b;
            double d0 = (c * g0 - b * g1) / det, d1 = (a * g1 - b * g0) / det;
            const double far = std::max(1.0, std::max(std::fabs(d0), std::fabs(d1)));  // no step is longer than one
            law[0] += d0 / far, law[1] += d1 / far;
            if (std::fabs(d0) + std::fabs(d1) < 1e-3) break;
        }
    }

  public:
    static vector<Partial> find(const Sample& S, const vector<Transcript*>& T, const Ends& ends, const Cfg& cf) {
        const Partly P(S, ends, cf.D);
        const int segments = S.segment.size();
        vector<Seen> v;
        {
            vector<vector<const Transcript*>> of(segments);
            bool some = false;
            for (auto* t : T) of[t->home->segment].push_back(t), some |= t->known() && t->p > 0;
            if (!some) return {};  // then nothing can teach
            vector<int> order(segments);  // large ones first
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return S.segment[a].different > S.segment[b].different; });
            vector<vector<Seen>> found(segments);
            each_of(segments, cf.th, [&](size_t i) { found[order[i]] = P.look(order[i], of[order[i]]); });
            for (auto& x : found) v.insert(v.end(), x.begin(), x.end()), vector<Seen>().swap(x);
        }
        // one that lies in several segments is asked where most of it is
        std::stable_sort(v.begin(), v.end(), [](const Seen& a, const Seen& b) {
            return a.strand != b.strand ? a.strand < b.strand : a.at.k != b.at.k ? a.at.k < b.at.k : a.takes[0] > b.takes[0];
        });
        v.erase(std::unique(v.begin(), v.end(), [](const Seen& a, const Seen& b) { return a.strand == b.strand && a.at.k == b.at.k; }), v.end());
        vector<Known> x;
        vector<u8> parts, way;
        vector<int> of;
        vector<float> there, real(v.size());  // chance that some molecule of it is in the view; that it is there at all
        auto place = [&](const Seen& s) { return part(S.chrom[s.strand / 2], S.size[s.strand / 2], s.at.lo, s.at.hi); };
        for (size_t i = 0; i < v.size(); ++i) {
            real[i] = std::max(0.0f, v[i].p);
            for (int z = 1; z < VIEWS; ++z)
                if (in_part(v[i], z)) {
                    x.push_back(known(v[i], z)), parts.push_back(place(v[i])), way.push_back(z > 2), of.push_back(i);
                    there.push_back(-std::expm1(-v[i].takes[0] / (z > 2 ? 4 : 2)));
                }
        }
        vector<int> open;  // those of which the whole sample shows a part only
        for (size_t i = 0; i < v.size(); ++i)
            if (v[i].p < 0 && in_part(v[i], 0)) open.push_back(i);
        if (x.empty() || open.empty()) return {};
        typedef Examples_<N> Cases;
        // before any example is known: as likely there as not if it takes all molecules of its gene, and less so with a smaller share
        const Cases X(x, parts, way, 2, cf.th, {0, 1, [](const Known& k) -> float { return k[SHARE] - 1; }});
        vector<Known>().swap(x);
        const auto whole = X.sorted(open.size(), [&](size_t i) { return known(v[open[i]], 0); }, [&](size_t i) { return place(v[open[i]]); },
                                    [](size_t) { return true; });
        const auto& halves = X.way[0];
        Learner_<N> learner(X);
        vector<float> found(of.size()), answer(halves.number.size());
        auto tell = [&] {
            for (size_t i = 0; i < of.size(); ++i) found[i] = real[of[i]] * there[i];
        };
        vector<vector<float>> by_halves, by_quarters;
        array<double, 2> law{0, 1};
        int seen = 0;
        auto ask = [&](int trees) {
            learner.unseen(whole, seen, trees, by_halves, cf.th), learner.unseen(halves, seen, trees, by_quarters, cf.th);
            seen = trees;
            for (size_t k = 0; k < answer.size(); ++k) answer[k] = found[halves.number[k]];
            line(by_quarters[1], answer, law, cf.th);
            for (size_t k = 0; k < open.size(); ++k) real[open[whole.number[k]]] = 1 / (1 + std::exp(-law[0] - law[1] * by_halves[0][k]));
            tell();
        };
        tell();
        learner.fit(found, cf.th, [&](int trees) {
            if (trees) ask(trees);
            return trees > 0;
        });
        seen = 0, ask(learner.size());
        vector<Partial> out;
        Sum all;
        for (int i : open) {
            const Seen& s = v[i];
            out.push_back({s.segment, s.strand % 2, s.shown[0], s.introns, P.exons(s.strand / 2, s.strand % 2, s.at), real[i]});
            all += real[i];
        }
        LOG("%zu more transcripts of the annotation are shown in part; %.0f of these are there; log odds from half the depth %.2f + %.2f x",
            out.size(), (double)all, law[0], law[1]);
        return out;
    }
};

}  // namespace weft::rg
