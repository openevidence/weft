// Genes without introns. What is covered between the main splice sites is a landscape: a gene is a hill that stands
// out. Of all hills those are taken that hold the most, over the logarithm of the depth, as a whole or in parts. The
// reads alone do not tell which of them are genes, but the sequence does: hills that are genes have longer reading
// frames than stretches of the same length elsewhere in the genome, and how many hills do tells how sure that is for
// each. A hill with two such frames is two genes, which meet where the depth is least.
#pragma once
#include "sweep.hpp"

namespace weft::rg {

class Plain {
    static constexpr int STEP = 4;  // levels of the depth for every doubling
    struct Run {                    // from here on this depth
        int at, depth;
    };
    struct Frame {
        int lo, hi, strand;
        double chance;  // that a sequence of this length and composition has one as long
        int lead;       // bases before it
    };
    // How likely the longest frame of a hill is there because it is a gene, by its chance: as far as such frames are
    // more frequent in hills than elsewhere. The smaller the chance the larger this share.
    class Law {
        static constexpr int N = 41;  // quarters of an order of magnitude
        array<double, N> real{};
        static int bin(double chance) { return std::min(N - 1, (int)(-4 * std::log10(std::max(chance, 1e-12)))); }

      public:
        // The chances of the longest frames in the hills, and in stretches elsewhere: several for one hill, with a weight
        // of one in all
        struct Seen {
            static constexpr int ONE = 840;  // can be divided by all numbers up to 8
            array<i64, N> hill{}, other{};
            i64 hills = 0, others = 0, compared = 0;  // the last ones are the hills with stretches elsewhere
            void add(double chance) { ++hill[bin(chance)], ++hills; }
            void compare(const vector<double>& elsewhere) {
                compared += !elsewhere.empty(), others += elsewhere.size();
                for (double x : elsewhere) other[bin(x)] += ONE / elsewhere.size();
            }
            void add(const Seen& o) {
                for (int b = 0; b < N; ++b) hill[b] += o.hill[b], other[b] += o.other[b];
                hills += o.hills, others += o.others, compared += o.compared;
            }
        };
        void learn(const Seen& s) {
            real.fill(0);
            if (!s.compared) return;
            struct Pool {
                double n = 0, expected = 0;
                int bins = 1;
            };
            vector<Pool> p(N);
            const double unit = (s.hills + 1.0) / (s.others + 1.0);
            for (int b = 0; b < N; ++b)
                p[b].n = s.hill[b], p[b].expected = (double)s.other[b] / Seen::ONE * s.hills / s.compared;
            size_t k = 0;
            for (size_t b = 1; b < p.size(); ++b) {
                p[++k] = p[b];
                for (; k && p[k - 1].n * p[k].expected >= p[k].n * p[k - 1].expected; --k)
                    p[k - 1].n += p[k].n, p[k - 1].expected += p[k].expected, p[k - 1].bins += p[k].bins;
            }
            // Are the hills different at all? The gain in likelihood must outweigh the number of differences (Schwarz), and
            // the number of ways to place them
            double gain = -0.5 * k * std::log((double)s.hills) - log_gamma(N) + log_gamma(k + 1) + log_gamma(N - k);
            for (size_t i = 0; i <= k; ++i)
                if (p[i].n) gain += p[i].n * std::log(p[i].n / (p[i].expected + unit));
            const double any = 1 / (1 + std::exp(-gain)),
                         none = std::min(1.0, p[0].n / std::max(unit, p[0].expected));  // share that are no genes
            for (int b = 0, i = 0, end = p[0].bins; b < N; ++b) {
                if (b == end) end += p[++i].bins;
                if (p[i].n > 1) // as the others tell
                    real[b] = any * std::max(0.0, 1 - none * (p[i].expected + unit) / (p[i].n - 1));
            }
        }
        double operator()(double chance) const { return real[bin(chance)]; }
    } law;
    bool learned = false;
    Sample& S;

    struct Hill {
        u64 key;
        int chrom, strand;
        Block place;
    };
    struct Found {
        vector<Hill> hill;  // to learn from
        vector<Alone> gene;
        size_t hills = 0;
    };
    struct Middles {  // of molecules without introns, twice their places, as far as they are needed
        struct One {
            int at;
            u32 n;
            double bases;  // of all of these
            bool operator<(const One& x) const { return std::tie(at, n) < std::tie(x.at, x.n); }
        };
        vector<One> v;
        size_t sorted = 0;                 // so many of them are
        vector<array<double, 2>> before;  // how many lie before each, and their bases
        void add(int at, u32 n, int length) { v.push_back({at, n, (double)n * length}); }
        void sort() {
            std::sort(v.begin() + sorted, v.end());
            std::inplace_merge(v.begin(), v.begin() + sorted, v.end());
            sorted = v.size();
            before.assign(v.size() + 1, {0, 0});
            for (size_t i = 0; i < v.size(); ++i) before[i + 1] = {before[i][0] + v[i].n, before[i][1] + v[i].bases};
        }
        const array<double, 2>& up(int at) const {
            return before[std::lower_bound(v.begin(), v.end(), One{at, 0, 0}) - v.begin()];
        }
        void forget(int at) {
            auto gone = [&](const One& x) {
                return x.at < at;
            };
            const size_t n = std::count_if(v.begin(), v.begin() + sorted, gone);
            v.erase(std::remove_if(v.begin(), v.end(), gone), v.end());
            sorted -= n;
        }
    };
    struct Track {  // the molecules of a strand of a chromosome, or of both if they do not tell the strand
        int chrom, strand;
        Middles own[2];                   // of fragments, and of whole molecules
        Middles same_d, opp_d;            // distinct unspliced molecules on this vs opposite strand (only when S.stranded_evidence > 0)
        vector<pair<int, double>> share;  // splice sites, and which share of the molecules there is spliced
    };

    // The hills of a covered stretch up to hi, given as runs. None is shorter than its molecules are on average
    vector<Block> hills(const Track& T, const vector<Run>& r, int hi) const {
        auto small = [&](int from, int to) {
            double n[2], bases[2];
            for (int k : {0, 1}) {
                const auto &a = T.own[k].up(2 * from), &b = T.own[k].up(2 * to);
                n[k] = b[0] - a[0], bases[k] = b[1] - a[1];
            }
            return to - from < (n[1] > 0 ? (n[0] * S.fragment + bases[1]) / (n[0] + n[1]) : S.fragment);
        };
        struct Open {
            int level, from, kids;
            double own, best;  // what it holds as a whole since two hills met in it, and at most
            size_t base;       // the hills chosen in it begin here
        };
        auto level = [](int depth) {
            return (int)std::floor(STEP * std::log2((double)depth) + 1e-9);
        };
        vector<Open> open;
        vector<Block> h;
        for (size_t i = 0; i <= r.size(); ++i) {
            const int k = i < r.size() ? level(r[i].depth) : -1, x = i < r.size() ? r[i].at : hi;
            while (!open.empty() && open.back().level > k) {
                Open& o = open.back();
                const int below = open.size() > 1 ? open[open.size() - 2].level : -1, down = std::max(k, below),
                          l = x - o.from;
                const bool less = small(o.from, x);
                if (less) {
                    h.resize(o.base), o.own = o.best = 0;
                } else {
                    o.own += (double)l * (o.level - down);
                    if (o.own >= o.best) h.resize(o.base), h.push_back({o.from, x}), o.best = o.own;
                }
                if (down >= 0 && down > below) {
                    o.level = down, o.kids = !less;  // it is the first in what it is a part of from here on
                    continue;
                }
                const Open c = o;
                open.pop_back();
                if (down < 0 || less) continue;
                Open& p = open.back();
                if (!p.kids++)
                    p.own = c.own, p.best = c.best;
                else
                    p.own = 0, p.best += c.best;
            }
            if (k >= 0 && (open.empty() || open.back().level < k)) open.push_back({k, x, 0, 0, 0, h.size()});
        }
        return h;
    }
    // The reading frames of a sequence from the first start codon after a stop codon to the next one, and those that
    // come from a splice site at its begin or run up to one at its end
    static void frames(const string& s, bool left, bool right, vector<Frame>& v) {
        const int m = s.size();
        double n[5] = {1, 1, 1, 1, 0};
        for (char c : s) ++n[(int)c];
        const double all = n[0] + n[1] + n[2] + n[3], a = n[0] / all, g = n[2] / all, t = n[3] / all,
                     stop = t * a * (a + 2 * g);
        auto add = [&](int from, int to, bool open) {
            const double none = std::exp((to - from) / 3 * std::log1p(-stop));  // no stop codon in so many
            v.push_back({from, to, 0, open ? std::min(1.0, 3 * none) : -std::expm1(-m * a * t * g * none), from});
        };
        auto start = [&](int i) {
            return s[i] == 0 && s[i + 1] == 3 && s[i + 2] == 2;
        };
        for (int f = 0; f < 3; ++f) {
            int from = left ? f : -1;
            bool open = left;
            for (int i = f; i + 3 <= m; i += 3) {
                if (s[i] > 3 || s[i + 1] > 3 || s[i + 2] > 3) from = -1, open = false;
                if (from < 0 && start(i)) from = i;
                if (!stops(&s[i])) continue;
                if (from >= 0) add(from, i + 3, open);
                from = -1, open = false;
            }
            if (right && from >= 0) add(from, m, true);
        }
    }
    vector<Frame> frames(int chrom, int strand, Block b, bool left, bool right) const {
        vector<Frame> v, w;
        string s;
        for (int t : {0, 1}) {
            if (strand < 2 && strand != t) continue;
            s.clear(), w.clear();
            S.G.read(chrom, t, t ? -b.second : b.first, t ? -b.first : b.second, s);
            frames(s, t ? right : left, t ? left : right, w);
            for (auto& f : w) {
                f = {t ? b.second - f.hi : b.first + f.lo, t ? b.second - f.lo : b.first + f.hi, t, f.chance, f.lead};
                if (strand == 2) f.chance = std::min(1.0, 2 * f.chance);
                v.push_back(f);
            }
        }
        std::sort(v.begin(), v.end(), [](const Frame& a, const Frame& b) {
            return std::tie(a.chance, a.lead, a.strand, a.lo) < std::tie(b.chance, b.lead, b.strand, b.lo);
        });
        return v;
    }
    // a hill in parts, each with a frame of its own
    vector<Block> parts(const vector<Frame>& all, const vector<Run>& r, int hi, Block hill) const {
        vector<Block> f, v;
        for (auto& x : all) {
            if (law(x.chance) < 0.5) break;
            if (std::all_of(f.begin(), f.end(), [&](const Block& y) { return x.hi <= y.first || x.lo >= y.second; }))
                f.push_back({x.lo, x.hi});
        }
        std::sort(f.begin(), f.end());
        int lo = hill.first;
        for (size_t i = 0; i + 1 < f.size(); ++i) {
            int least = INT32_MAX, end = f[i].second, begin = f[i + 1].first;
            for (size_t z = 0; z < r.size(); ++z) {
                const int a = std::max(f[i].second, r[z].at),
                          b = std::min(f[i + 1].first, z + 1 < r.size() ? r[z + 1].at : hi);
                if (a >= b || r[z].depth > least) continue;
                if (r[z].depth < least) least = r[z].depth, end = a;
                begin = b;
            }
            v.push_back({lo, end}), lo = begin;
        }
        v.push_back({lo, hill.second});
        return v;
    }
    // Molecules within it, and whether another sample covers it without a gap: so many begin for every molecule that
    // ends where no other goes on
    double again(const Track& T, const vector<Run>& r, int hi, Block b, double* n) const {
        for (int k : {0, 1}) {
            auto before = [&](int x) {  // one at the border counts half
                return (T.own[k].up(2 * x)[0] + T.own[k].up(2 * x + 1)[0]) / 2;
            };
            n[k] = before(b.second) - before(b.first);
        }
        double bases = 0;
        for (size_t z = 0; z < r.size(); ++z)
            bases += (double)r[z].depth *
                     std::max(0, std::min(b.second, z + 1 < r.size() ? r[z + 1].at : hi) - std::max(b.first, r[z].at));
        const double all = n[0] + n[1];
        return std::exp(-all * std::exp(-bases / (b.second - b.first))) * -std::expm1(-all);
    }
    // A covered stretch between two places where the coverage begins or ends (0), most exons end or begin while others
    // go on (1), or its own exon begins or ends (2). A hill that belongs to an exon is no gene of its own
    void stretch(Track& T, const vector<Run>& r, int hi, int begin, int end, Found& o) const {
        for (auto& x : T.own) x.sort();
        const double p_prior = T.strand < 2 ? S.stranded_evidence : 0.0;
        if (p_prior > 0.0) T.same_d.sort(), T.opp_d.sort();
        const vector<Block> h = hills(T, r, hi);
        if (h.empty()) return;
        const bool left = begin + (h[0].first == r[0].at) > 1, right = end + (h.back().second == hi) > 1;
        double n[2];
        struct Part {
            Block place;
            vector<Frame> f;  // without splice sites
        };
        vector<Part> v;
        for (size_t i = 0; i < h.size(); ++i) {
            const bool l = left && !i, e = right && i + 1 == h.size();
            if (learned) {
                vector<Frame> f = frames(T.chrom, T.strand, h[i], l, e);
                const auto p = parts(f, r, hi, h[i]);
                if (p.size() == 1 && !l && !e)
                    v.push_back({h[i], std::move(f)});
                else
                    for (auto& b : p) v.push_back({b, frames(T.chrom, T.strand, b, false, false)});
            } else if (!l && !e && again(T, r, hi, h[i], n) >= 0.5) {
                o.hill.push_back({Molecules::content(&h[i], 1, 1, T.strand, S.size[T.chrom]), T.chrom, T.strand, h[i]});
            }
        }
        o.hills += h.size();
        auto hill_strand_p = [&](const Block& b) -> double {
            if (p_prior <= 0.0) return 0.0;
            double bases = 0.0;
            for (size_t z = 0; z < r.size(); ++z)
                bases += (double)r[z].depth *
                         std::max(0, std::min(b.second, z + 1 < r.size() ? r[z + 1].at : hi) - std::max(b.first, r[z].at));
            const double w_no_intron = 1.0 - S.lasting(bases / std::max(1, b.second - b.first));
            if (w_no_intron <= 0.0) return 0.0;
            auto cnt = [&](const Middles& m) {
                const double a0 = (m.up(2 * b.first)[0] + m.up(2 * b.first + 1)[0]) / 2.0;
                const double a1 = (m.up(2 * b.second)[0] + m.up(2 * b.second + 1)[0]) / 2.0;
                return std::max(0.0, a1 - a0);
            };
            const double a = cnt(T.same_d), b_cnt = cnt(T.opp_d);
            if (a <= b_cnt || a + b_cnt < 2.0) return 0.0;
            static constexpr double A0 = 3.0;
            static const double lb0 = 2.0 * log_gamma(A0) - log_gamma(2.0 * A0);
            const double l_null = log_gamma(a + A0) + log_gamma(b_cnt + A0) - log_gamma(a + b_cnt + 2.0 * A0) - lb0;
            const double e = std::clamp(S.stranded_eps, 1e-3, 0.20);
            const double l_str = a * std::log(1.0 - e) + b_cnt * std::log(e);
            return w_no_intron * p_prior / (1.0 + std::exp(-std::clamp(l_str - l_null, -60.0, 60.0)));
        };
        for (size_t i = left; i + right < v.size(); ++i) {
            const Block& b = v[i].place;
            const auto& f = v[i].f;
            const double p_str = hill_strand_p(b);
            if (f.empty() && p_str <= 0.0) continue;
            Alone x{b.first,
                    b.second,
                    f.empty() ? T.strand : f[0].strand,
                    T.strand,
                    left ? v[0].place.second : b.first,
                    right ? v.back().place.first : b.second,
                    {},
                    0};
            const double p_orf = f.empty() ? 0.0 : law(f[0].chance);
            const double p_real = 1.0 - (1.0 - p_orf) * (1.0 - p_str);
            x.p = p_real * again(T, r, hi, b, x.n);
            double spliced = 0;
            for (auto s = std::lower_bound(T.share.begin(), T.share.end(), std::make_pair(b.first, 0.0));
                 s != T.share.end() && s->first <= b.second; ++s)
                spliced = std::max(spliced, s->second);
            x.p *= 1 - spliced;
            if (x.p > 0) o.gene.push_back(x);
        }
    }
    void track(const Segment& G, Source& F, int strand, Found& o) const {
        Track T{G.chrom, strand, {}, {}, {}, {}};
        bool own = false;  // are the middles needed?
        const bool track_opp = strand < 2 && S.stranded_evidence > 0.0;
        auto blocks = [&](Sweep& W, const Molecules& M, size_t i) {
            if (strand < 2 && M.strand(i) != strand) {
                if (own && track_opp && M.plain(i) && M.strand(i) == 1 - strand) {
                    const Block *b = M[i], *end = b + M.blocks(i);
                    T.opp_d.add(b->first + end[-1].second, 1, end[-1].second - b->first);
                }
                return;
            }
            const Block *b = M[i], *end = b + M.blocks(i), *cut = b + M.cut[i];
            const int n = M.copies[i];
            const bool near = cut < end && cut->first - cut[-1].second < S.longest;
            if (own && M.plain(i)) {
                T.own[M.whole(i)].add(b->first + end[-1].second, n, end[-1].second - b->first);
                if (track_opp) T.same_d.add(b->first + end[-1].second, 1, end[-1].second - b->first);
            }
            for (; b < end; ++b) {
                const int from = b->first;
                if (near && b + 1 == cut) ++b;
                W.add(from, b->second, n);
            }
        };
        // splice sites that most of the molecules there use: exons begin or end there
        struct Site {
            int at;
            bool ends;
            double n;  // spliced molecules
            bool operator<(const Site& x) const { return std::tie(at, ends) < std::tie(x.at, x.ends); }
        };
        vector<Site> site;
        for (int s : {0, 1})
            if (strand == 2 || strand == s)
                for (auto& x : G.trust[s])
                    if (x.real >= 0.5) site.push_back({x.left, true, x.reads}), site.push_back({x.right, false, x.reads});
        std::stable_sort(site.begin(), site.end());
        size_t w = 0;
        for (auto& x : site)
            if (w && !(site[w - 1] < x))
                site[w - 1].n += x.n;
            else
                site[w++] = x;
        site.resize(w);
        vector<pair<int, bool>> cuts;
        if (w) {
            size_t k = 0;
            double depth = 0;
            auto pass = [&](double over) {  // so many go on over the next site
                const Site& x = site[k++];
                if (x.n > over) cuts.push_back({x.at, x.ends});
                T.share.push_back({x.at, x.n / (x.n + over)});
            };
            Sweep::over(F, blocks, [&](int x, int in, int out) {
                while (k < w && site[k].at < x) pass(depth);
                while (k < w && site[k].at == x) pass(depth - out);
                depth += in - out;
            });
            while (k < w) pass(0);
        }
        own = true;
        vector<Run> r;
        size_t k = 0;
        int depth = 0, left = 0;
        auto done = [&](int to, int end) {
            stretch(T, r, to, left, end, o);
            r.clear();
            for (auto& x : T.own) x.forget(2 * to);
            if (track_opp) T.same_d.forget(2 * to), T.opp_d.forget(2 * to);
        };
        Sweep::over(F, blocks, [&](int x, int in, int out) {
            for (; k < cuts.size() && cuts[k].first <= x;) {
                const int y = cuts[k].first;
                bool begins = false, ends = false;
                for (; k < cuts.size() && cuts[k].first == y; ++k) (cuts[k].second ? ends : begins) = true;
                if (!r.empty()) done(y, 1 + ends);
                left = 1 + begins;
                if (depth && y < x) r.push_back({y, depth});
            }
            depth += in - out;
            if (depth) {
                if (r.empty() && !(k && cuts[k - 1].first == x)) left = 0;
                if (r.empty() || r.back().depth != depth) r.push_back({x, depth});
            } else if (!r.empty()) {
                done(x, 0), left = 0;
            }
        });
    }

  public:
    Plain(Sample& S_, int th) : S(S_) {
        if (S.G.empty()) return;
        double known = 0, all = 0;  // of the molecules without introns: those that tell their strand
        for_segments(S.segment, 1, th, [&](int, int, Source& F) {
            double k = 0, a = 0;
            F.each([&](const Molecules& M, size_t i) {
                if (M.plain(i)) k += (M.strand(i) < 2) * (double)M.copies[i], a += M.copies[i];
            });
#pragma omp atomic
            known += k;
#pragma omp atomic
            all += a;
        });
        const bool told = known > 0.8 * all;
        size_t hills = 0, genes = 0;
        for (int round : {0, 1}) {
            vector<Hill> hill;
            vector<array<vector<Alone>, 2>> gene(S.segment.size());
            for_segments(S.segment, told ? 2 : 1, th, [&](int g, int s, Source& F) {
                Found f;
                track(S.segment[g], F, told ? s : 2, f);
                gene[g][s] = std::move(f.gene);
#pragma omp critical(hill)
                hill.insert(hill.end(), f.hill.begin(), f.hill.end()), hills += round ? 0 : f.hills;
            });
            if (!round) {
                learn(hill, th);
                continue;
            }
            for (size_t g = 0; g < gene.size(); ++g)
                for (auto& v : gene[g])
                    for (auto& x : v) S.segment[g].alone.push_back(x), genes += x.p >= 0.5;
        }
        LOG("%zu hills in the depth between the main splice sites, %zu of them genes without introns", hills, genes);
    }

  private:
    void learn(vector<Hill>& hill, int th) {
        static constexpr size_t MANY = 1 << 16;  // are enough to say what is elsewhere
        std::sort(hill.begin(), hill.end(), [](const Hill& a, const Hill& b) {
            return std::tie(a.key, a.place, a.strand, a.chrom) < std::tie(b.key, b.place, b.strand, b.chrom);
        });
        typename Law::Seen seen;
        in_pieces(hill.size(), 256, th, [&](size_t from, size_t to) {
            typename Law::Seen s;
            vector<double> v;
            for (size_t i = from; i < to; ++i) {
                const Hill& h = hill[i];
                auto chance = [&](Block b) {
                    const auto f = frames(h.chrom, h.strand, b, false, false);
                    return f.empty() ? 1 : f[0].chance;
                };
                s.add(chance(h.place));
                if (i >= MANY) continue;
                v.clear();
                const int size = S.size[h.chrom], length = h.place.second - h.place.first,
                          at = size - h.place.second;  // the mirror image
                for (int k = -4; k <= 4; ++k) {
                    const Block b(at + k * length, at + (k + 1) * length);
                    if (k && b.first >= 0 && b.second <= size && S.G.known(h.chrom, b.first, b.second))
                        v.push_back(chance(b));
                }
                s.compare(v);
            }
#pragma omp critical(seen)
            seen.add(s);
        });
        law.learn(seen), learned = true;
    }
};

}  // namespace weft::rg
