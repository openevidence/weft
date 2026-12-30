// How many molecules every reported transcript has. When the transcripts and their ends are known, all molecules are looked at
// once more, and divided among those that they fit, on both strands if they do not tell their own: maximum likelihood. A
// transcript gives so many fragments for every place on it, and so many whole molecules, which begin and end where it does
// unless they broke; how far from there they begin and end is learned from the sample. The gap between two mates says how
// long their molecule is if it comes from this or that transcript, and some lengths are likelier than others.
#pragma once
#include "ends.hpp"
#include "lines.hpp"

namespace weft::rg {

// Can a molecule come from a transcript with these exons? It has the introns of the transcript where it lies and no
// others; as elsewhere, its ends may run some bases past a splice site
static bool fits(const Molecules& M, size_t i, const vector<Block>& exon, int D) {
    const Block* b = M[i];
    const int n = M.blocks(i), cut = M.cut[i];
    if (b[n - 1].second <= exon[0].first || b[0].first >= exon.back().second) return false;
    int before = -1;
    for (int k = 0; k < n; ++k) {
        const int at = std::upper_bound(exon.begin(), exon.end(), b[k].second - 1,
                                        [](int x, const Block& e) { return x < e.first; }) -
                       exon.begin() - 1;  // the last exon that begins before its end
        const bool left = !k || k == cut, right = k + 1 == n || k + 1 == cut;  // are these ends of a read?
        const int e = std::max(0, at);
        if (e && b[k].first < exon[e].first - (left ? D - 1 : 0)) return false;
        if (e + 1 < (int)exon.size() && b[k].second > exon[e].second + (right ? D - 1 : 0)) return false;
        if (!left && (e != before + 1 || exon[before].second != b[k - 1].second || exon[e].first != b[k].first)) return false;
        before = e;
    }
    return true;
}

struct Yield {  // what some transcripts get
    double whole = 0, fragments = 0, rate = 0, places = 0;
    void operator+=(const Yield& o) { whole += o.whole, fragments += o.fragments, rate += o.rate, places += o.places; }
};
// The rate, depth, and expected molecule count of a transcript that gets so many fragments and whole molecules
static Yield share(const Sample& S, double length, const double* n, double place, double whole, float& rate, float& cov, double& est_counts) {
    const double places = S.places(length);
    const double denom = place * places + whole;
    est_counts = n[0] + n[1];
    rate = denom > 0 ? (float)(est_counts / denom) : 0.0f;
    cov = length > 0 ? (float)((n[0] * S.fragment + n[1] * std::min(length, S.whole)) / length) : 0.0f;
    return {n[1], n[0], rate, rate * places};
}

// How far from the ends of their transcript molecules begin and end
struct Away {
    static constexpr int WIDE = Exons::WIDE;
    static constexpr int LAST = 12;  // classes of distance: up to 10 bases, to 20, to 40 and so on
    static int far(int d) {          // the class of a distance: 0 beside the end, negative outside
        int c = 0;
        for (i64 x = WIDE / 2; c < LAST && std::abs(d) > x; x *= 2) ++c;
        return d < 0 ? -c : c;
    }
    static double edge(int c) { return c ? (WIDE / 2) * std::exp2(c - 1) : 0; }  // where a class begins: it is as wide
    // How often whole molecules of a transcript begin (0) or end (1) on a base so far inside, once they reach it; and so
    // far outside. For fragments, how many there are for one place so far outside, relative to one on the transcript
    double in[2][LAST + 1], out[2][LAST + 1], over[2][LAST + 1];
    double likely(int side, int c, bool whole) const {
        return c == 0 ? 1 : !whole ? (c > 0 ? 1 : over[side][-c]) : WIDE * (c > 0 ? in[side][c] : out[side][-c]);
    }
    explicit Away(const Ends& ends) {  // before the sample has taught it
        for (int s : {0, 1})
            for (int c = 0; c <= LAST; ++c) in[s][c] = ends.breaks(s, 1), out[s][c] = 1e-3 / WIDE, over[s][c] = 1e-3;
    }
};
struct Exonic {  // the exons of a transcript, and bases of the exons before each
    vector<Block> exon;
    vector<int> before;
    int length = 0;
    explicit Exonic(vector<Block>&& e) : exon(std::move(e)) {
        for (auto& x : exon) before.push_back(length), length += x.second - x.first;
    }
    array<int, 2> away(int lo, int hi) const {  // so many of its bases lie before these, and after them; negative outside
        const int l = std::max<int>(0, std::upper_bound(exon.begin(), exon.end(), lo, [](int x, const Block& e) { return x < e.first; }) - exon.begin() - 1),
                  r = std::max<int>(0, std::lower_bound(exon.begin(), exon.end(), hi, [](const Block& e, int x) { return e.first < x; }) - exon.begin() - 1);
        return {before[l] + (l + 1 < (int)exon.size() ? std::min(lo, exon[l].second) : lo) - exon[l].first,
                length - before[r] - (hi - exon[r].first)};
    }
};

// Finds the transcripts that have an exon where one of the blocks of a molecule lies: it can fit no others
class Overlap {
    static constexpr int BIN = 2048;  // bases that are looked up together
    int from = 0;
    vector<u32> first{0};  // of a bin
    vector<int> number;    // of the transcripts there
    int bin(int at) const { return std::min(std::max(0, at - from) / BIN, (int)first.size() - 2); }

  public:
    Overlap(const vector<Exonic>& e, int D) {
        if (e.empty()) return;
        int to = from = e[0].exon[0].first;
        for (auto& t : e) from = std::min(from, t.exon[0].first), to = std::max(to, t.exon.back().second);
        first.assign((to - from) / BIN + 2, 0);
        for (const bool count : {true, false}) {
            for (int k = 0; k < (int)e.size(); ++k) {
                int done = -1;
                for (auto& x : e[k].exon)
                    for (int b = std::max(done + 1, bin(x.first - D)); b <= bin(x.second + D); ++b) {
                        count ? (void)++first[b + 1] : (void)(number[first[b]++] = k);
                        done = b;
                    }
            }
            if (count)
                std::partial_sum(first.begin(), first.end(), first.begin()), number.resize(first.back());
            else
                std::rotate(first.begin(), first.end() - 1, first.end()), first[0] = 0;
        }
    }
    void find(const Molecules& M, size_t i, vector<int>& v) const {  // the last ones first
        v.clear();
        if (number.empty()) return;
        const Block* b = M[i];
        const int n = M.blocks(i), cut = M.cut[i];
        int from = 1, to;  // one between two introns has to be an exon of all that the molecule fits
        while (from + 1 < n && (from == cut || from + 1 == cut)) ++from;
        from + 1 < n ? to = from + 1 : (from = 0, to = n);
        for (; from < to; ++from)
            for (int x = bin(b[from].first), y = bin(b[from].second - 1); x <= y; ++x)
                v.insert(v.end(), number.begin() + first[x], number.begin() + first[x + 1]);
        std::sort(v.begin(), v.end(), std::greater<int>());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }
};

class Amounts {
    static constexpr int LAST = Away::LAST;
    static constexpr int STEPS = 4;  // in which a doubling of a likelihood is told
    static double edge(int c) { return Away::edge(c); }
    struct Tally {  // what teaches it
        double n[2][2 * LAST + 1] = {}, over[2][LAST + 1] = {}, bases[2][LAST + 1] = {}, whole = 0;
        void operator+=(const Tally& o) {
            for (int s : {0, 1}) {
                for (int c = 0; c <= 2 * LAST; ++c) n[s][c] += o.n[s][c];
                for (int c = 0; c <= LAST; ++c) over[s][c] += o.over[s][c], bases[s][c] += o.bases[s][c];
            }
            whole += o.whole;
        }
        void add(const array<int, 2>& c, double length, bool is_whole, double many) {
            if (!is_whole) {
                for (int s : {0, 1})
                    if (c[s] < 0) over[s][-c[s]] += many;
                return;
            }
            whole += many;
            for (int s : {0, 1}) {
                n[s][c[s] + LAST] += many;
                const double from = c[s] > 0 ? 1.5 * edge(c[s]) : 0, to = length - (c[!s] > 0 ? 1.5 * edge(c[!s]) : 0);
                for (int k = 1; k <= LAST && edge(k) < to; ++k)  // bases that it has passed
                    bases[s][k] += many * std::max(0.0, std::min(to, 2 * edge(k)) - std::max(from, edge(k)));
            }
        }
    };
    struct Fit {
        int k, how;  // a transcript; and classes of both distances, and how much less likely the length is than in the best
        bool operator<(const Fit& o) const { return std::tie(k, how) < std::tie(o.k, o.how); }
        array<int, 2> classes() const { return {(how & 31) - LAST, (how >> 5 & 31) - LAST}; }
        double length() const { return std::exp2(-(double)(how >> 10) / STEPS); }
    };
    typedef pair<vector<Fit>, bool> Kind;  // all that a molecule fits; is it a whole one?
    class Kinds {  // of many molecules, one after the other
        vector<Fit> fit;
        vector<u32> end;      // of each in these, twice, and one more for whole molecules
        vector<double> many;  // of each

      public:
        struct One {
            const Fit *a, *b;
            bool whole;
            double many;
            const Fit* begin() const { return a; }
            const Fit* end() const { return b; }
            size_t size() const { return b - a; }
        };
        Kinds() {}
        explicit Kinds(const std::map<Kind, double>& all) {
            size_t n = 0;
            for (auto& x : all) n += x.first.first.size();
            fit.reserve(n), end.reserve(all.size()), many.reserve(all.size());
            for (auto& x : all) add(x.first.first.data(), x.first.first.data() + x.first.first.size(), x.first.second, x.second);
        }
        void add(const Fit* a, const Fit* b, bool whole, double n) {
            fit.insert(fit.end(), a, b), end.push_back((u32)fit.size() << 1 | whole), many.push_back(n);
        }
        size_t size() const { return many.size(); }
        One operator[](size_t i) const { return {fit.data() + fits(i), fit.data() + (end[i] >> 1), (bool)(end[i] & 1), many[i]}; }
        size_t fits(size_t i) const { return i ? end[i - 1] >> 1 : 0; }  // of those before it
        template <class Fn>
        void each(Fn fn) const {
            for (size_t i = 0; i < size(); ++i) fn((*this)[i]);
        }
    };
    // One of the places of a read that lies in several
    struct Place {
        u64 name;
        int segment, kind;  // what it fits there: the number of this among those of the segment, or -1
        float many;         // of the first alignments, 0 for others
        u16 off, bare;
        bool operator<(const Place& o) const {
            return std::tie(name, segment, kind, many, off, bare) < std::tie(o.name, o.segment, o.kind, o.many, o.off, o.bare);
        }
    };
    struct Local {  // what the molecules of a segment fit
        vector<double> length;           // of its transcripts
        vector<array<double, 2>> only;   // fragments and whole molecules that fit no other one
        vector<Tally> sure;              // what these teach
        Kinds several;                   // those that do
        Kinds kind;                      // the same for those that lie elsewhere, too
        double all = 0, none = 0;        // molecules, and those that fit no transcript
    };
    static constexpr double CLOSE = 1e-3;  // amounts that are off by this share are right
    struct Group {  // transcripts that share molecules
        vector<Line*> t;
        vector<double> length;
        vector<array<double, 2>> only;
        Kinds several;
        Tally sure, all;
        bool large() const { return several.size() > 1 << 16; }  // enough for all threads
        Yield solve(const Sample& S, const Away& law, double place, double whole, int th, double prior = 1.0) {
            const int m = t.size();
            vector<double> x(m), rate(m);
            double most = 0;
            for (int k = 0; k < m; ++k) x[k] = std::max(1e-12, place * S.places(length[k]) + whole), most = std::max<double>(most, t[k]->rate);
            for (int k = 0; k < m; ++k) rate[k] = most > 0 ? t[k]->rate + prior / x[k] : 1.0;
            vector<double> like;
            several.each([&](const Kinds::One& s) {
                for (auto& f : s) {
                    const auto c = f.classes();
                    like.push_back(f.length() * law.likely(0, c[0], s.whole) * law.likely(1, c[1], s.whole));
                }
            });
            // Every molecule is divided by the rates, and each transcript then has the rate that would bring it what it got, and
            // one more. Returns how likely all of them are by the rates before
            const int parts = large() ? 16 : 1;
            vector<vector<array<double, 2>>> some(parts);
            vector<array<double, 2>> part;
            vector<double> sum(parts);
            auto turn = [&](const vector<double>& r, vector<double>& next) {
                each_of(parts, th, [&](size_t p) {
                    auto& got = some[p];
                    got.assign(m, {0, 0}), sum[p] = 0;
                    const size_t from = several.size() * p / parts, to = several.size() * (p + 1) / parts;
                    const double* l = like.data() + several.fits(from);
                    for (size_t i = from; i < to; ++i) {
                        const auto s = several[i];
                        double d = 0;
                        for (size_t j = 0; j < s.size(); ++j) d += r[s.a[j].k] * l[j];
                        if (d > 0) {
                            sum[p] += s.many * std::log(d);
                            for (size_t j = 0; j < s.size(); ++j) got[s.a[j].k][s.whole] += s.many * r[s.a[j].k] * l[j] / d;
                        }
                        l += s.size();
                    }
                });
                double value = std::accumulate(sum.begin(), sum.end(), 0.0);
                part = only;
                for (auto& got : some)
                    for (int k = 0; k < m; ++k)
                        for (int w : {0, 1}) part[k][w] += got[k][w];
                for (int k = 0; k < m; ++k) {
                    value += (only[k][0] + only[k][1] + prior) * std::log(r[k]) - x[k] * r[k];
                    next[k] = (part[k][0] + part[k][1] + prior) / x[k];
                }
                return value;
            };
            // Such turns get slower and slower. How much two of them slow down tells how far it still is: there they go on, if
            // that is no worse, and it is over when nothing is left to go
            vector<double> a(m), b(m), back;
            double best = -INFINITY;
            for (int round = 0; round < 1000; ++round) {
                const double value = turn(rate, a);
                if (!(value >= best)) {
                    rate = back, best = -INFINITY;
                    continue;
                }
                best = value, turn(a, b);
                double step = 0, slower = 0, rest = 0;
                for (int k = 0; k < m; ++k) {
                    const double u = std::log(a[k] / rate[k]), v = std::log(b[k] / a[k]) - u;
                    step += u * u, slower += v * v;
                }
                const double far = slower > 0 ? std::max(1.0, std::sqrt(step / slower)) : 1;
                for (int k = 0; k < m; ++k) {
                    const double u = std::log(a[k] / rate[k]), v = std::log(b[k] / a[k]) - u;
                    const double go = std::clamp(far * (2 * u + far * v), -30.0, 30.0);
                    rest = std::max(rest, std::fabs(go)), rate[k] *= std::exp(go);
                }
                back = b;
                if (rest < CLOSE) break;
            }
            if (!(turn(rate, a) >= best) && !back.empty()) {
                rate = back;
                turn(rate, a);
            }
            all = sure;
            const double* l = like.data();
            several.each([&](const Kinds::One& s) {
                double d = 0;
                for (size_t j = 0; j < s.size(); ++j) d += rate[s.a[j].k] * l[j];
                for (size_t j = 0; d > 0 && j < s.size(); ++j)
                    all.add(s.a[j].classes(), length[s.a[j].k], s.whole, s.many * rate[s.a[j].k] * l[j] / d);
                l += s.size();
            });
            Yield y;
            for (int k = 0; k < m; ++k)
                y += share(S, length[k], &part[k][0], place, whole, t[k]->rate, t[k]->cov, t[k]->est_counts);
            return y;
        }
    };
    const Sample& S;
    const int D;
    vector<double> pieces;  // how likely a pair has each length: logarithms
    mutable Parts<Place> places{256};
    Amounts(const Sample& s, int d) : S(s), D(d), pieces(s.lengths.size()) {
        for (int l = 0; l < (int)pieces.size(); ++l) {
            double x = 0;
            for (int d = -5; d <= 5; ++d)
                if (l + d >= 0 && l + d < (int)pieces.size()) x += S.lengths[l + d] / 11;
            pieces[l] = std::log2(x + 1e-6);
        }
    }
    Local local(const Line* T, int first, int n, const Segment& s) const {  // T: its transcripts, the first ones of so many before
        vector<Exonic> e;
        Local L;
        L.length.resize(n), L.only.assign(n, {0, 0}), L.sure.resize(n);
        for (int k = 0; k < n; ++k) e.emplace_back(T[k].exons()), L.length[k] = e[k].length;
        const Overlap overlap(e, D);
        vector<int> near;
        std::map<Kind, double> several;
        std::map<Kind, int> kind;
        vector<pair<Fit, double>> fit;
        vector<Place> place;
        auto hand_on = [&] { places.add(place, [](const Place& x) { return (int)(x.name >> 56); }); };
        Kind f;
        for (const bool other : {false, true}) {
            Source source(other ? s.other : s.part);
            source.each([&](const Molecules& M, size_t i) {
                const int lo = M[i][0].first, hi = M[i][M.blocks(i) - 1].second, strand = M.strand(i);
                fit.clear(), f.first.clear(), f.second = M.whole(i);
                double best = -1e300;
                overlap.find(M, i, near);
                for (int k : near)
                    if ((strand == 2 || strand == T[k].strand) && fits(M, i, e[k].exon, D)) {
                        const auto d = e[k].away(lo, hi);
                        const int l = e[k].length - d[0] - d[1], s = T[k].strand;
                        const double x = f.second || !M.gap(i) ? 0 : l >= 0 && l < (int)pieces.size() ? pieces[l] : std::log2(1e-6);
                        fit.push_back({{k, (Away::far(d[s]) + LAST) | (Away::far(d[!s]) + LAST) << 5}, x}), best = std::max(best, x);
                    }
                const Link& link = M.link[i];
                // Where the files do not hold all places of a read, those that they hold get their share only
                const double many = !link.name ? M.weight(i) : other ? 0 : M.weight(i) + S.listed * (M.copies[i] - M.weight(i));
                L.all += many;
                if (!link.name && fit.empty()) return void(L.none += many);
                if (!link.name && fit.size() == 1) {
                    const Fit& x = fit[0].first;
                    L.only[x.k][f.second] += many, L.sure[x.k].add(x.classes(), e[x.k].length, f.second, many);
                    return;
                }
                for (auto& x : fit)
                    f.first.push_back({first + x.first.k, x.first.how | (int)std::lround(STEPS * (link.name ? -x.second : std::min(15.0, best - x.second))) << 10});
                std::sort(f.first.begin(), f.first.end());
                if (!link.name) return void(several[f] += many);
                if (fit.empty() && !(many > 0)) return;  // it says nothing
                const int number = fit.empty() ? -1 : kind.emplace(f, (int)kind.size()).first->second;
                place.push_back({link.name, (int)(&s - &S.segment[0]), number, (float)many, link.off, link.bare});
                if (place.size() == 1 << 14) hand_on();
            });
        }
        L.several = Kinds(several);
        vector<const Kind*> number(kind.size());
        for (auto& x : kind) number[x.second] = &x.first;
        for (auto* x : number) L.kind.add(x->first.data(), x->first.data() + x->first.size(), x->second, 0);
        hand_on();
        return L;
    }
    // Reads that lie in several places fit transcripts in all of these. The less a place differs from them, the likelier it
    // is theirs
    Kinds together(vector<Local>& L, double& none, int th) const {
        const double off = std::log2(3 * (1 - S.wrong) / S.wrong), bare = std::log2(4 * (1 - S.wrong));
        vector<std::map<Kind, double>> found(places.size());
        vector<double> lost(places.size(), 0);
        each_of(places.size(), th, [&](size_t p) {
            vector<Place> v = places.take(p);
            std::sort(v.begin(), v.end());
            Kind f;
            for (size_t a = 0, b; a < v.size(); a = b) {
                double many = 0, best = 1e300;
                for (b = a; b < v.size() && v[b].name == v[a].name; ++b) many += v[b].many;
                f.first.clear(), f.second = false;
                for (size_t k = a; k < b; ++k) {
                    if (v[k].kind < 0) continue;
                    const auto x = L[v[k].segment].kind[v[k].kind];
                    f.second |= x.whole;  // in any of them
                    const double cost = STEPS * (v[k].off * off + v[k].bare * bare);
                    for (auto& y : x)
                        f.first.push_back({y.k, (y.how & 1023) | (int)std::min(1e6, cost + (y.how >> 10)) << 10}), best = std::min(best, (double)(f.first.back().how >> 10));
                }
                if (f.first.empty()) lost[p] += many;
                if (!(many > 0) || f.first.empty()) continue;
                for (auto& y : f.first) y.how = (y.how & 1023) | std::min(63, (y.how >> 10) - (int)best) << 10;
                std::sort(f.first.begin(), f.first.end());
                f.first.erase(std::unique(f.first.begin(), f.first.end(), [](const Fit& a, const Fit& b) { return a.k == b.k; }), f.first.end());
                found[p][f] += many;
            }
        });
        for (double x : lost) none += x;
        std::map<Kind, double> all;
        for (auto& x : found) {
            for (auto& y : x) all[y.first] += y.second;
            x.clear();
        }
        return Kinds(all);
    }
    vector<Group> groups(vector<Line>& v, vector<Local>& L, const vector<int>& first, int th) const {
        double all = 0, none = 0;
        for (auto& l : L) all += l.all, none += l.none;
        const auto shared = together(L, none, th);
        LOG("%.0f molecules are divided among these; %.1f%% fit none", all, 100 * none / std::max(1.0, all));
        vector<int> up(v.size());
        std::iota(up.begin(), up.end(), 0);
        auto root = [&](int x) {
            while (up[x] != x) x = up[x] = up[up[x]];
            return x;
        };
        auto unite = [&](const Kinds::One& c) {
            for (auto& x : c) {
                const int a = root(x.k), b = root(c.a->k);
                up[std::max(a, b)] = std::min(a, b);
            }
        };
        for (auto& l : L) l.several.each(unite);
        shared.each(unite);
        vector<int> group(v.size(), -1), number(v.size());
        vector<Group> G;
        for (size_t g = 0; g < L.size(); ++g)
            for (int k = 0; k < (int)L[g].length.size(); ++k) {
                const int me = first[g] + k, r = root(me);
                if (r == me) group[me] = G.size(), G.emplace_back();
                Group& x = G[group[me] = group[r]];
                number[me] = x.t.size(), x.t.push_back(&v[me]), x.length.push_back(L[g].length[k]), x.only.push_back(L[g].only[k]), x.sure += L[g].sure[k];
            }
        vector<Fit> f;
        auto put = [&](const Kinds::One& c) {
            Group& g = G[group[c.a->k]];
            f.assign(c.a, c.b);
            for (auto& x : f) x.k = number[x.k];
            if (f.size() > 1) return g.several.add(f.data(), f.data() + f.size(), c.whole, c.many);
            const int k = f[0].k;
            g.only[k][c.whole] += c.many, g.sure.add(f[0].classes(), g.length[k], c.whole, c.many);
        };
        for (auto& l : L) l.several.each(put), l = Local();
        shared.each(put);
        return G;
    }

    // RNA that is not spliced yet has fragments in the exons, too, as many as in the introns: for each gene one more
    static void unspliced(vector<Line>& v) {
        std::map<tuple<int, int, int>, pair<Block, int>> gene;
        for (int k = 0; k < (int)v.size(); ++k) {
            const auto e = v[k].exons();
            if (e.size() < 2) continue;
            Block& b = gene.emplace(std::make_tuple(v[k].segment, v[k].strand, v[k].gene), pair<Block, int>{{e[0].first, e.back().second}, k}).first->second.first;
            b = {std::min(b.first, e[0].first), std::max(b.second, e.back().second)};
        }
        for (auto& g : gene) v.emplace_back(v[g.second.second], vector<Block>{g.second.first}, 1, 0, 0), v.back().spliced = false;
    }

  public:
    static void divide(const Sample& S, const Ends& ends, vector<Line>& v, const Cfg& cf) {
        const Amounts A(S, cf.D);
        unspliced(v);
        std::stable_sort(v.begin(), v.end(), [](const Line& a, const Line& b) { return std::tie(a.segment, a.first) < std::tie(b.segment, b.first); });
        const int segments = S.segment.size();
        vector<int> first(segments), size(segments);  // the transcripts of each
        for (int g = 0, k = 0; g < segments; ++g)
            for (first[g] = k; k < (int)v.size() && v[k].segment == g; ++k) ++size[g];
        vector<int> order(segments);  // large ones first
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return S.segment[a].different > S.segment[b].different; });
        vector<Local> L(segments);
        each_of(segments, cf.th, [&](size_t k) {
            const int g = order[k];
            L[g] = A.local(v.data() + first[g], first[g], size[g], S.segment[g]);
        });
        vector<Group> G = A.groups(v, L, first, cf.th);
        std::sort(G.begin(), G.end(), [](const Group& a, const Group& b) { return a.several.size() != b.several.size() ? a.several.size() > b.several.size() : a.t[0] < b.t[0]; });
        Away law(ends);
        const double usual[2] = {ends.breaks(0, 1), ends.breaks(1, 1)};
        // fragments and whole molecules are taken from the sample at different rates: how different is found in turns
        const double prior = cf.estimate_only ? 1e-6 : 1.0;
        double place = 1, whole = 0;
        for (int round = 0; round < 8; ++round) {
            vector<Yield> y(G.size());
            const size_t large = std::partition_point(G.begin(), G.end(), [](const Group& g) { return g.large(); }) - G.begin();
            for (size_t g = 0; g < large; ++g) y[g] = G[g].solve(S, law, place, whole, cf.th, prior);
            each_of(G.size() - large, cf.th, [&](size_t g) { y[large + g] = G[large + g].solve(S, law, place, whole, 1, prior); });
            Yield all;
            Tally t;
            for (auto& x : y) all += x;
            for (auto& x : G) t += x.all;
            for (int s : {0, 1})
                for (int c = 1; c <= LAST; ++c) {
                    law.in[s][c] = (t.n[s][LAST + c] + 1) / (t.bases[s][c] + 1 / usual[s]);
                    law.out[s][c] = (t.n[s][LAST - c] + 1) / (edge(c) * (t.whole + 1e3));
                    law.over[s][c] = (t.over[s][c] + 1) / (edge(c) * place * all.rate + 1e3);
                }
            if (!(all.whole > 0) || !place) continue;
            if (all.fragments > 0)
                whole = all.whole / all.fragments * all.places / all.rate;
            else
                place = 0, whole = 1;
        }
        string line;
        char b[64];
        for (int s : {0, 1}) {
            line = s ? "end" : "begin";
            for (int c = -LAST; c <= LAST; ++c) snprintf(b, sizeof b, " %.2g", c < 0 ? law.out[s][-c] : c ? law.in[s][c] : 1), line += b;
            LOG("whole molecules %s", line.c_str());
            line = s ? "end" : "begin";
            for (int c = 1; c <= LAST; ++c) snprintf(b, sizeof b, " %.2g", law.over[s][c]), line += b;
            LOG("fragments outside %s", line.c_str());
        }
        v.erase(std::remove_if(v.begin(), v.end(), [](const Line& x) { return !x.spliced; }), v.end());
    }
};

}  // namespace weft::rg
