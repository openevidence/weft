// Genes without introns. What is covered between the main splice sites is a landscape: a gene is a hill that stands
// out. Of all hills those are taken that hold the most, over the logarithm of the depth, as a whole or in parts. The
// reads alone do not tell which of them are genes, but the sequence does: hills that are genes have longer reading
// frames than stretches of the same length elsewhere in the genome, and how many hills do tells how sure that is for
// each. A hill with two such frames is two genes, which meet where the depth is least.
#pragma once
#include "sample.hpp"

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
        void learn(const vector<double>& hill, const vector<pair<double, double>>& other) {
            struct Pool {
                double n = 0, expected = 0;
                int bins = 1;
            };
            vector<Pool> p(N);
            const double unit = (hill.size() + 1.0) / (other.size() + 1.0);
            for (double x : hill) ++p[bin(x)].n;
            for (auto& x : other) p[bin(x.first)].expected += x.second;
            size_t k = 0;
            for (size_t b = 1; b < p.size(); ++b) {
                p[++k] = p[b];
                for (; k && p[k - 1].n * p[k].expected >= p[k].n * p[k - 1].expected; --k)
                    p[k - 1].n += p[k].n, p[k - 1].expected += p[k].expected, p[k - 1].bins += p[k].bins;
            }
            const double none =
                std::min(1.0, p[0].n / std::max(unit, p[0].expected));  // share of the hills that are no genes
            for (int b = 0, i = 0, end = p[0].bins; b < N; ++b) {
                if (b == end) end += p[++i].bins;
                real[b] = p[i].n > 1 ? std::max(0.0, 1 - none * (p[i].expected + unit) / (p[i].n - 1))
                                     : 0;  // as the others tell
            }
        }
        double operator()(double chance) const { return real[bin(chance)]; }
    } law;
    bool learned = false;
    Sample& S;

    struct Found {
        vector<double> hill;  // to learn from: the chance of the longest frame in every hill,
        vector<pair<double, double>>
            other;  // and in stretches elsewhere, those for one hill with a weight of one in all
        vector<Alone> gene;
        size_t hills = 0;
    };
    struct Track {  // the molecules of a strand of a chromosome, or of both if they do not tell the strand
        int chrom, strand;
        vector<int> own[2];               // twice the middle of fragments, and of whole molecules, without introns
        vector<pair<int, double>> share;  // splice sites, and which share of the molecules there is spliced
    };

    // The hills of a covered stretch up to hi, given as runs
    vector<Block> hills(const vector<Run>& r, int hi) const {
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
                if (l < S.fragment) {
                    h.resize(o.base), o.own = o.best = 0;
                } else {
                    o.own += (double)l * (o.level - down);
                    if (o.own >= o.best) h.resize(o.base), h.push_back({o.from, x}), o.best = o.own;
                }
                if (down >= 0 && down > below) {
                    o.level = down, o.kids = l >= S.fragment;  // it is the first in what it is a part of from here on
                    continue;
                }
                const Open c = o;
                open.pop_back();
                if (down < 0 || l < S.fragment) continue;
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
    vector<Frame> frames(const Track& T, Block b, bool left, bool right) const {
        vector<Frame> v, w;
        string s;
        for (int t : {0, 1}) {
            if (T.strand < 2 && T.strand != t) continue;
            s.clear(), w.clear();
            S.G.read(T.chrom, t, t ? -b.second : b.first, t ? -b.first : b.second, s);
            frames(s, t ? right : left, t ? left : right, w);
            for (auto& f : w) {
                f = {t ? b.second - f.hi : b.first + f.lo, t ? b.second - f.lo : b.first + f.hi, t, f.chance, f.lead};
                if (T.strand == 2) f.chance = std::min(1.0, 2 * f.chance);
                v.push_back(f);
            }
        }
        std::sort(v.begin(), v.end(), [](const Frame& a, const Frame& b) {
            return std::tie(a.chance, a.lead, a.strand, a.lo) < std::tie(b.chance, b.lead, b.strand, b.lo);
        });
        return v;
    }
    // a hill in parts, each with a frame of its own
    vector<Block> parts(const Track& T, const vector<Run>& r, int hi, Block hill, bool left, bool right) const {
        vector<Block> f, v;
        for (auto& x : frames(T, hill, left, right)) {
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
                const auto e = std::equal_range(T.own[k].begin(), T.own[k].end(), 2 * x);
                return ((e.first - T.own[k].begin()) + (e.second - T.own[k].begin())) / 2.0;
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
    void stretch(const Track& T, const vector<Run>& r, int hi, int begin, int end, Found& o) const {
        const vector<Block> h = hills(r, hi);
        if (h.empty()) return;
        const bool left = begin + (h[0].first == r[0].at) > 1, right = end + (h.back().second == hi) > 1;
        double n[2];
        vector<Block> v;
        for (size_t i = 0; i < h.size(); ++i) {
            const bool l = left && !i, e = right && i + 1 == h.size();
            if (learned) {
                for (auto& b : parts(T, r, hi, h[i], l, e)) v.push_back(b);
            } else if (!l && !e && again(T, r, hi, h[i], n) >= 0.5) {
                auto chance = [&](Block b) {
                    const auto f = frames(T, b, false, false);
                    return f.empty() ? 1 : f[0].chance;
                };
                const int size = S.size[T.chrom], length = h[i].second - h[i].first,
                          at = size - h[i].second;  // the mirror image
                vector<double> v;
                for (int k = -4; k <= 4; ++k) {
                    const Block b(at + k * length, at + (k + 1) * length);
                    if (k && b.first >= 0 && b.second <= size && S.G.known(T.chrom, b.first, b.second))
                        v.push_back(chance(b));
                }
                if (v.empty()) continue;
                o.hill.push_back(chance(h[i]));
                for (double x : v) o.other.push_back({x, 1.0 / v.size()});
            }
        }
        o.hills += h.size();
        for (size_t i = left; i + right < v.size(); ++i) {
            const Block& b = v[i];
            const auto f = frames(T, b, false, false);
            if (f.empty()) continue;
            Alone x{b.first,
                    b.second,
                    f[0].strand,
                    T.strand,
                    left ? v[0].second : b.first,
                    right ? v.back().first : b.second,
                    {},
                    0};
            x.p = law(f[0].chance) * again(T, r, hi, b, x.n);
            double spliced = 0;
            for (auto s = std::lower_bound(T.share.begin(), T.share.end(), std::make_pair(b.first, 0.0));
                 s != T.share.end() && s->first <= b.second; ++s)
                spliced = std::max(spliced, s->second);
            x.p *= 1 - spliced;
            if (x.p > 0) o.gene.push_back(x);
        }
    }
    void track(int c, int strand, Found& o) const {
        const Fragments& F = S.F[c];
        Track T{c, strand, {}, {}};
        vector<int> from, to;
        for (size_t i = 0; i < F.size(); ++i) {
            if (strand < 2 && F.strand(i) != strand) continue;
            const u32 a = F.first[i], z = F.first[i + 1], cut = a + F.cut[i];
            const bool near = cut < z && F.block[cut].first - F.block[cut - 1].second < S.longest;
            if (z - a == (cut < z ? 2 : 1)) T.own[F.whole(i)].push_back(F.block[a].first + F.block[z - 1].second);
            for (u32 b = a; b < z; ++b) {
                from.push_back(F.block[b].first);
                if (near && b + 1 == cut) ++b;
                to.push_back(F.block[b].second);
            }
        }
        if (from.empty()) return;
        radix(from, 0), radix(to, 0);
        for (auto& x : T.own) std::sort(x.begin(), x.end());
        // splice sites that most of the molecules there use: exons begin or end there
        std::map<pair<int, bool>, double> site;
        for (int s : {0, 1})
            if (strand == 2 || strand == s)
                for (auto& x : S.trust[2 * c + s])
                    if (x.real >= 0.5) site[{x.left, true}] += x.reads, site[{x.right, false}] += x.reads;
        vector<pair<int, bool>> cuts;
        for (auto& [x, n] : site) {
            const double over = (std::lower_bound(from.begin(), from.end(), x.first) - from.begin()) -
                                (std::upper_bound(to.begin(), to.end(), x.first) - to.begin());
            if (n > over) cuts.push_back(x);
            T.share.push_back({x.first, n / (n + over)});
        }
        vector<Run> r;
        size_t i = 0, j = 0, k = 0;
        int depth = 0;
        int left = 0;
        while (i < from.size() || j < to.size()) {
            const int x = std::min(i < from.size() ? from[i] : INT32_MAX, j < to.size() ? to[j] : INT32_MAX);
            for (; k < cuts.size() && cuts[k].first <= x;) {
                const int y = cuts[k].first;
                bool begins = false, ends = false;
                for (; k < cuts.size() && cuts[k].first == y; ++k) (cuts[k].second ? ends : begins) = true;
                if (!r.empty()) stretch(T, r, y, left, 1 + ends, o);
                r.clear(), left = 1 + begins;
                if (depth && y < x) r.push_back({y, depth});
            }
            for (; i < from.size() && from[i] == x; ++i) ++depth;
            for (; j < to.size() && to[j] == x; ++j) --depth;
            if (depth) {
                if (r.empty() && !(k && cuts[k - 1].first == x)) left = 0;
                if (r.empty() || r.back().depth != depth) r.push_back({x, depth});
            } else if (!r.empty()) {
                stretch(T, r, x, left, 0, o);
                r.clear(), left = 0;
            }
        }
    }

  public:
    Plain(Sample& S_, int th) : S(S_) {
        (void)th;
        S.alone.assign(S.F.size(), {});
        if (S.G.empty()) return;
        double known = 0, all = 0;  // of the molecules without introns: those that tell their strand
        for (auto& F : S.F)
            for (size_t i = 0; i < F.size(); ++i)
                if (F.first[i + 1] - F.first[i] == (F.cut[i] < F.first[i + 1] - F.first[i] ? 2 : 1))
                    known += F.strand(i) < 2, ++all;
        vector<pair<int, int>> job;
        for (int c = 0; c < (int)S.F.size(); ++c) {
            if (known > 0.8 * all)
                job.push_back({c, 0}), job.push_back({c, 1});
            else
                job.push_back({c, 2});
        }
        std::stable_sort(job.begin(), job.end(), [&](auto& a, auto& b) {
            const size_t sa = S.F[a.first].size(), sb = S.F[b.first].size();
            if (sa != sb) return sa > sb;
            if (S.chrom[a.first] != S.chrom[b.first]) return S.chrom[a.first] < S.chrom[b.first];
            return a.second < b.second;
        });
        size_t hills = 0, genes = 0;
        for (int round : {0, 1}) {
            vector<Found> found(job.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(th)
            for (size_t i = 0; i < job.size(); ++i) track(job[i].first, job[i].second, found[i]);
            if (!round) {
                vector<double> hill;
                vector<pair<double, double>> other;
                for (auto& x : found) {
                    hill.insert(hill.end(), x.hill.begin(), x.hill.end()),
                        other.insert(other.end(), x.other.begin(), x.other.end());
                    hills += x.hills;
                }
                law.learn(hill, other), learned = true;
                continue;
            }
            for (size_t i = 0; i < job.size(); ++i)
                for (auto& x : found[i].gene) S.alone[job[i].first].push_back(x), genes += x.p >= 0.5;
        }
        LOG("%zu hills in the depth between the main splice sites, %zu of them genes without introns", hills, genes);
    }
};

}  // namespace weft::rg
