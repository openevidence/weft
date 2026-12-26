// What the splice sites and the lengths of real introns look like in this sample. The introns that most molecules use
// where they lie are real; their sites are learned position by position, each base given the one before. An intron at a
// wrong place looks like any other place inside introns. Some real sites look like that, too: how many is learned as
// well, so that sites unlike the usual ones make an intron only so much less likely. And if a read did not need the
// intron, since it goes on without it nearly as well (a repeat, a deletion, a few errors at its end), then the bases
// beyond one end of the intron are like those beyond the other end. At real introns they are so by chance only.
#pragma once
#include "sample.hpp"

namespace weft::rg {

class Likeness {
  public:
    static constexpr int IN5 = 6, OUT5 = 3, IN3 = 20, OUT3 = 3, L5 = IN5 + OUT5, L3 = IN3 + OUT3;
    static constexpr int LENGTHS = 100;
    struct Sites {
        array<u8, L5> five;  // bases around the 5' site and the 3' site, in the direction of the transcript
        array<u8, L3> three;
        bool known = false;
    };
    typedef array<array<double, 4>, 4> Chain;  // counts of a base after another one
    vector<Chain> five, three;                 // by position
    array<array<u64, 4>, 4> inside{};          // the same for any place inside introns; every intron weighs the same
    array<double, LENGTHS> length{};
    double n = 0;
    array<array<double, 4>, 5> any{};
    vector<double> weight5, weight3;
    Likeness() : five(L5), three(L3) {}
    static int bin(int l) { return std::min(LENGTHS - 1, (int)(4 * std::log2(std::max(l, 1)))); }
    // How far the bases beyond one end go on like those beyond the other: one for each that is the same, less two for
    // each that is not, at its best. The longer of both directions
    static constexpr int AHEAD = 48, FEW = 5,
                         ALIKE = AHEAD - FEW + 1;  // up to a few it says no more than the bases at the sites
    static int alike(const Genome& G, int chrom, int left, int right) {
        int most = 0;
        for (int side : {0, 1})
            for (int i = 0, s = 0; i < AHEAD; ++i) {
                const int a = G.base(chrom, side ? left + i : left - 1 - i),
                          b = G.base(chrom, side ? right + i : right - 1 - i);
                s += a < 4 && a == b ? 1 : -2;
                most = std::max(most, s);
            }
        return most;
    }
    static int level(int alike) { return std::max(0, alike - FEW); }
    // What chance gives, by what the main introns have: beyond a few bases the number falls by the same factor for each
    // more (a random walk). So the few among them that are no introns do not count
    static array<double, ALIKE> by_chance(const array<double, AHEAD + 1>& main) {
        array<double, ALIKE> p{};
        const double some =
            2 / (3 + std::sqrt(21.0));  // the factor for random bases, which weighs as much as one intron
        double all = 0;
        for (int s = 0; s <= FEW; ++s) p[0] += main[s] + (1 - some) * std::pow(some, s);
        const double more = std::min(0.95, (main[FEW] + some) / (main[FEW - 1] + 1));
        p[1] = (main[FEW] + (1 - some) * std::pow(some, FEW)) * more;
        for (int k = 2; k < ALIKE; ++k) p[k] = p[k - 1] * more;
        for (double x : p) all += x;
        for (double& x : p) x /= all;
        return p;
    }
    static Sites read(const Genome& G, int chrom, int left, int right, int strand) {
        Sites s;
        if (right - left < 4) return s;
        for (int i = 0; i < L5; ++i) {
            const int c = strand ? G.base(chrom, right + OUT5 - 1 - i) : G.base(chrom, left - OUT5 + i);
            if (c > 3) return s;
            s.five[i] = strand ? 3 - c : c;
        }
        for (int i = 0; i < L3; ++i) {
            const int c = strand ? G.base(chrom, left + IN3 - 1 - i) : G.base(chrom, right - IN3 + i);
            if (c > 3) return s;
            s.three[i] = strand ? 3 - c : c;
        }
        s.known = true;
        return s;
    }
    void add(const Sites& s, int l) {
        for (int i = 0; i < L5; ++i) ++five[i][i ? s.five[i - 1] : 0][s.five[i]];
        for (int i = 0; i < L3; ++i) ++three[i][i ? s.three[i - 1] : 0][s.three[i]];
        ++length[bin(l)];
        ++n;
    }
    void interior(const Genome& G, int chrom, int left, int right, int strand) {
        array<array<u64, 4>, 4> k{};
        u64 all = 0;
        const int from = left + (strand ? IN3 : IN5), to = right - (strand ? IN5 : IN3);
        if (to - from < 2) return;
        string s;
        G.read(chrom, 0, from, to, s);
        for (size_t i = 1; i < s.size(); ++i) {
            const int a = s[i - 1], b = s[i];
            if (a < 4 && b < 4) ++all, strand ? ++k[3 - b][3 - a] : ++k[a][b];
        }
        if (!all) return;
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) inside[a][b] += (k[a][b] << 20) / all;
    }
    void add(const Likeness& o) {
        for (int i = 0; i < L5; ++i)
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) five[i][a][b] += o.five[i][a][b];
        for (int i = 0; i < L3; ++i)
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) three[i][a][b] += o.three[i][a][b];
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) inside[a][b] += o.inside[a][b];
        for (int i = 0; i < LENGTHS; ++i) length[i] += o.length[i];
        n += o.n;
    }
    // How often a base follows another one inside introns; after 4: how often it is there at all
    array<array<double, 4>, 5> anywhere() const {
        array<array<double, 4>, 5> p{};
        double all = 0;
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) p[a][b] = inside[a][b] + 1.0, p[4][b] += p[a][b], all += p[a][b];
        for (int a = 0; a < 5; ++a) {
            const double s = a < 4 ? p[a][0] + p[a][1] + p[a][2] + p[a][3] : all;
            for (double& x : p[a]) x /= s;
        }
        return p;
    }
    // How far a position departs from any place inside introns is learned as well: the weight of the latter, in
    // introns, is the likeliest for the counts
    void weigh() {
        any = anywhere();
        weight5.clear(), weight3.clear();
        for (int i = 0; i < L5; ++i) weight5.push_back(weight(five[i], i));
        for (int i = 0; i < L3; ++i) weight3.push_back(weight(three[i], i));
    }
    double weight(const Chain& c, int position) const {
        auto fit = [&](double z) {  // log likelihood of the counts
            const double w = std::exp(z);
            double s = 0;
            for (int a = 0; a < (position ? 4 : 1); ++a) {
                double all = 0;
                for (int b = 0; b < 4; ++b) {
                    const double p = w * any[position ? a : 4][b];
                    s += std::lgamma(c[a][b] + p) - std::lgamma(p), all += c[a][b];
                }
                s += std::lgamma(w) - std::lgamma(all + w);
            }
            return s;
        };
        double lo = -2, hi = 14;
        for (int k = 0; k < 40; ++k) {  // it has one maximum
            const double x = lo + (hi - lo) / 3, y = hi - (hi - lo) / 3;
            (fit(x) < fit(y) ? lo : hi) = fit(x) < fit(y) ? x : y;
        }
        return std::exp((lo + hi) / 2);
    }
    // log likelihood ratio of a site against any other place, but for the two bases of the intron next to it; an intron
    // that was counted does not speak for itself
    template <size_t L>
    double site(const vector<Chain>& c, const vector<double>& w, const array<u8, L>& s, int di, bool counted) const {
        double r = 0;
        for (int i = 0; i < (int)L; ++i) {
            if (i == di || i == di + 1) continue;
            const int a = i ? s[i - 1] : 0, b = s[i];
            const double p = any[i ? a : 4][b], q = c[i][a][0] + c[i][a][1] + c[i][a][2] + c[i][a][3];
            r += std::log((c[i][a][b] - counted + w[i] * p) / (q - counted + w[i])) - std::log(p);
        }
        return r;
    }
    double five_(const Sites& s, bool counted) const { return site(five, weight5, s.five, OUT5, counted); }
    double three_(const Sites& s, bool counted) const { return site(three, weight3, s.three, IN3 - 2, counted); }
    static int di5(const Sites& s) { return 4 * s.five[OUT5] + s.five[OUT5 + 1]; }
    static int di3(const Sites& s) { return 4 * s.three[IN3 - 2] + s.three[IN3 - 1]; }
    // The law of the two sites of an intron together: like the usual ones or not, each, and the two bases next to them
    struct Both {
        double part[2][2] = {{0.25, 0.25}, {0.25, 0.25}};  // share of the introns with a usual (0) 5' site, and 3' site
        array<array<double, 16>, 16> pair{};
        array<double, 16> five{}, three{};
        // log likelihood ratios of the sites, given those of a usual one. A site that is known to be real is given: its
        // doubt is 0
        double sites(double like5, double like3, double doubt5, double doubt3) const {
            const double a = std::exp(like5), b = std::exp(like3),
                         r = (part[0][0] * b + part[0][1]) * a + part[1][0] * b + part[1][1];
            return std::log(r) - (1 - doubt5) * std::log((part[0][0] + part[0][1]) * a + part[1][0] + part[1][1]) -
                   (1 - doubt3) * std::log((part[0][0] + part[1][0]) * b + part[0][1] + part[1][1]);
        }
        double pairs(int a, int b, double doubt5, double doubt3) const {
            return std::log(pair[a][b]) - (1 - doubt5) * std::log(five[a]) - (1 - doubt3) * std::log(three[b]);
        }
        void learn(const vector<array<double, 2>>& like, const array<array<double, 16>, 16>& count) {
            for (int round = 0; round < 1000; ++round) {
                double n[2][2] = {{0.25, 0.25}, {0.25, 0.25}}, all = 1, most = 0;
                for (auto& x : like) {
                    const double e[2][2] = {{x[0] + x[1], x[0]}, {x[1], 0}},
                                 top = std::max({e[0][0], e[0][1], e[1][0], 0.0});
                    double s = 0, p[2][2];
                    for (int a : {0, 1})
                        for (int b : {0, 1}) s += p[a][b] = part[a][b] * std::exp(e[a][b] - top);
                    for (int a : {0, 1})
                        for (int b : {0, 1}) n[a][b] += p[a][b] / s;
                    ++all;
                }
                for (int a : {0, 1})
                    for (int b : {0, 1})
                        n[a][b] /= all, most = std::max(most, std::fabs(std::log(n[a][b] / part[a][b]))),
                                        part[a][b] = n[a][b];
                if (most < 1e-3) break;
            }
            double all = 1;
            for (auto& x : count)
                for (double y : x) all += y;
            array<double, 16> f, t;
            f.fill(1.0 / 16), t.fill(1.0 / 16);
            for (int a = 0; a < 16; ++a)
                for (int b = 0; b < 16; ++b) f[a] += count[a][b], t[b] += count[a][b];
            for (int a = 0; a < 16; ++a)
                for (int b = 0; b < 16;
                     ++b) {  // unless they are seen together, as if the one did not depend on the other
                    pair[a][b] = (count[a][b] + f[a] * t[b] / (all * all)) / all;
                    five[a] += pair[a][b], three[b] += pair[a][b];
                }
        }
    };
    // a smooth distribution of lengths: a mixture of kernels around every length
    static double kernel(int d) { return std::max(0, 3 - std::abs(d)) / 9.0; }
    static array<double, LENGTHS> smooth(const array<double, LENGTHS>& part) {
        array<double, LENGTHS> s{};
        double all = 0;
        for (int i = 0; i < LENGTHS; ++i) {
            for (int d = -2; d <= 2; ++d)
                if (i + d >= 0 && i + d < LENGTHS) s[i] += part[i + d] * kernel(d);
            all += s[i];
        }
        for (double& x : s) x /= all;
        return s;
    }
    // better shares of the kernels for these counts, one of them spread over all lengths
    static array<double, LENGTHS> parts(const array<double, LENGTHS>& part, const array<double, LENGTHS>& s,
                                        const array<double, LENGTHS>& count) {
        array<double, LENGTHS> q;
        q.fill(1.0 / LENGTHS);
        for (int i = 0; i < LENGTHS; ++i)
            for (int d = -2; d <= 2; ++d)
                if (i + d >= 0 && i + d < LENGTHS) q[i + d] += count[i] * part[i + d] * kernel(d) / s[i];
        double all = 0;
        for (double x : q) all += x;
        for (double& x : q) x /= all;
        return q;
    }
};

}  // namespace weft::rg
