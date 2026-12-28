// What the splice sites and the lengths of real introns look like in this sample. The introns that most molecules use
// where they lie are real, but for those that look like any other place inside introns: genomic DNA has only such ones,
// gaps where the sample lacks a piece of the genome. What real sites have in common is known from the spliceosome, which
// is the same everywhere: the 5' site pairs with U1 RNA, and pyrimidines lie before the 3' site. The sample says how its
// own depart from that, position by position, each base given the one before. Some real sites look like any other place,
// too: how many is learned as well, so that a site unlike the usual ones makes an intron only so much less likely. And if a read did not need the
// intron, since it goes on without it nearly as well (a repeat, a deletion, a few errors at its end), then the bases
// beyond one end of the intron are like those beyond the other end. At real introns they are so by chance only.
#pragma once
#include "sample.hpp"

namespace weft::rg {

class Likeness {
  public:
    static constexpr int IN5 = 6, OUT5 = 3, IN3 = 20, OUT3 = 3, L5 = IN5 + OUT5, L3 = IN3 + OUT3;
    static constexpr int LENGTHS = 100;
    struct Sites {  // the bases around the 5' site and the 3' site, in the direction of the transcript, two bits each
        u64 bases = 0;
        int five(int i) const { return bases >> 2 * i & 3; }
        int three(int i) const { return bases >> 2 * (L5 + i) & 3; }
    };
    static_assert(L5 + L3 <= 32);
    typedef array<array<double, 4>, 4> Chain;  // counts of a base after another one
    vector<Chain> five, three;                 // by position
    array<array<u64, 4>, 4> inside{};          // the same for any place inside introns; every intron weighs the same
    array<array<u64, 4>, 4> beside{};          // and inside those that are not the main ones where they lie: as one
    u64 others = 0;                            // number of these
    array<double, LENGTHS> length{};
    double n = 0;
    array<array<double, 4>, 5> any{};
    vector<Chain> five_mean, three_mean;  // what is expected before an intron is seen, and its weight in introns
    vector<double> five_weight, three_weight;
    Likeness() : five(L5), three(L3), five_mean(L5), three_mean(L3), five_weight(L5), three_weight(L3) {}
    static int bin(int l) { return std::min(LENGTHS - 1, (int)(4 * std::log2(std::max(l, 1)))); }
    // How far the bases beyond one end go on like those beyond the other: one for each that is the same, less two for
    // each that is not, at its best. The longer of both directions
    static constexpr int AHEAD = 48, FEW = 3,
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
    // What chance gives: up to a few bases what the main introns have, and beyond the number falls by the same factor for
    // each more (a random walk), which follows from how often a base follows another one in introns
    static array<double, ALIKE> by_chance(const array<double, AHEAD + 1>& main, const array<array<double, 4>, 4>& next) {
        array<double, ALIKE> p{};
        double like = 0, last = 0, all = 0;  // two bases are the same if those before them are
        for (auto& x : next) {
            const double n = x[0] + x[1] + x[2] + x[3];
            last += n * n;
            for (double y : x) like += y * y;
        }
        like /= last;
        const double more = 2 * like / (1 - like + std::sqrt((1 - like) * (1 + 3 * like)));
        for (int s = 0; s <= FEW; ++s) p[0] += main[s] + (1 - more) * std::pow(more, s);
        p[1] = (main[FEW] + (1 - more) * std::pow(more, FEW)) * more;
        for (int k = 2; k < ALIKE; ++k) p[k] = p[k - 1] * more;
        for (double x : p) all += x;
        for (double& x : p) x /= all;
        return p;
    }
    static bool read(const Genome& G, int chrom, int left, int right, int strand, Sites& s) {  // are all known?
        if (right - left < 4) return false;
        for (int i = 0; i < L5 + L3; ++i) {
            const int k = i < L5 ? i - OUT5 : i - L5 - IN3;  // from the site on
            const int c = strand ? G.base(chrom, (i < L5 ? right : left) - 1 - k) : G.base(chrom, (i < L5 ? left : right) + k);
            if (c > 3) return false;
            s.bases |= (u64)(strand ? 3 - c : c) << 2 * i;
        }
        return true;
    }
    void add(const Sites& s, double real) {
        for (int i = 0; i < L5; ++i) five[i][i ? s.five(i - 1) : 0][s.five(i)] += real;
        for (int i = 0; i < L3; ++i) three[i][i ? s.three(i - 1) : 0][s.three(i)] += real;
    }
    void interior(const Genome& G, int chrom, int left, int right, int strand, bool main) {
        static constexpr int MANY = 1024;  // bases in the middle are enough
        array<array<u64, 4>, 4> k{};
        u64 all = 0;
        int from = left + (strand ? IN3 : IN5), to = right - (strand ? IN5 : IN3);
        const int beside_ = std::max(0, (to - from - MANY + 1) / 2);
        from += beside_, to -= beside_;
        if (to - from < 2) return;
        string s;
        G.read(chrom, 0, from, to, s);
        for (size_t i = 1; i < s.size(); ++i) {
            const int a = s[i - 1], b = s[i];
            if (a < 4 && b < 4) ++all, strand ? ++k[3 - b][3 - a] : ++k[a][b];
        }
        if (!all) return;
        others += !main;
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) (main ? inside : beside)[a][b] += (k[a][b] << 20) / all;
    }
    void add(const Likeness& o) {
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) inside[a][b] += o.inside[a][b], beside[a][b] += o.beside[a][b];
        others += o.others;
    }
    // How often a base follows another one inside introns; after 4: how often it is there at all
    array<array<double, 4>, 5> anywhere() const {
        array<array<double, 4>, 5> p{};
        double all = 0;
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                p[a][b] = inside[a][b] + (others ? (double)beside[a][b] / others : 0) + 1;
                p[4][b] += p[a][b], all += p[a][b];
            }
        for (int a = 0; a < 5; ++a) {
            const double s = a < 4 ? p[a][0] + p[a][1] + p[a][2] + p[a][3] : all;
            for (double& x : p[a]) x /= s;
        }
        return p;
    }
    // Contacts of the spliceosome: with U1 RNA, whose end is the same in all eukaryotes, and with a run of pyrimidines
    static bool contact5(int i, int b) { return "CAGGTAAGT"[i] == "ACGT"[b]; }
    static bool contact3(int i, int b) {
        return i < IN3 - 2 ? i != IN3 - 4 && (b == 1 || b == 3) : i < IN3 && "AG"[i - IN3 + 2] == "ACGT"[b];
    }
    // The sites that such contacts make. They must be found among all places of an intron, so a site tells as much as
    // the logarithm of their number: this gives how much likelier each contact makes a base
    void expect(double places) {
        any = anywhere();
        auto make = [&](vector<Chain>& mean, int di, auto contact) {
            auto law = [&](int i, int a, double more) {
                array<double, 4> p;
                double all = 0;
                for (int b = 0; b < 4; ++b) all += p[b] = any[a][b] * std::exp(contact(i, b) * more);
                for (double& x : p) x /= all;
                return p;
            };
            double lo = 0, hi = 20;
            for (int round = 0; round < 50; ++round) {
                const double more = (lo + hi) / 2;
                double told = 0;
                for (int i = 0; i < (int)mean.size(); ++i) {
                    const auto p = law(i, 4, i == di || i == di + 1 ? 20 : more);
                    for (int b = 0; b < 4; ++b) told += p[b] * std::log(p[b] / any[4][b]);
                }
                (told < places ? lo : hi) = more;
            }
            for (int i = 0; i < (int)mean.size(); ++i)
                for (int a = 0; a < 4; ++a) mean[i][a] = law(i, i ? a : 4, lo);
        };
        make(five_mean, OUT5, contact5), make(three_mean, IN3 - 2, contact3);
        for (auto* c : {&five, &three}) std::fill(c->begin(), c->end(), Chain{});
    }
    // How far a position departs from this is learned as well, and only as far as the introns force it: the weight of the
    // expected one, in introns, is the largest that agrees with the counts
    void weigh() {
        for (int i = 0; i < L5; ++i) five_weight[i] = weight(five[i], five_mean[i]);
        for (int i = 0; i < L3; ++i) three_weight[i] = weight(three[i], three_mean[i]);
    }
    static double weight(const Chain& c, const Chain& mean) {
        auto fit = [&](double z) {  // log likelihood of the counts
            const double w = std::exp(z);
            double s = 0;
            for (int a = 0; a < 4; ++a) {
                double all = 0;
                for (int b = 0; b < 4; ++b) all += c[a][b];
                if (!all) continue;
                for (int b = 0; b < 4; ++b) s += std::lgamma(c[a][b] + w * mean[a][b]) - std::lgamma(w * mean[a][b]);
                s += std::lgamma(w) - std::lgamma(all + w);
            }
            return s;
        };
        double lo = -2, hi = 14;
        for (int k = 0; k < 40; ++k) {  // it has one maximum
            const double x = lo + (hi - lo) / 3, y = hi - (hi - lo) / 3;
            (fit(x) < fit(y) ? lo : hi) = fit(x) < fit(y) ? x : y;
        }
        const double most = fit((lo + hi) / 2);
        for (hi = 14; hi - lo > 1e-3;) {  // the largest that the counts do not reject, at a level of 5%
            const double x = (lo + hi) / 2;
            (fit(x) > most - 1.92 ? lo : hi) = x;
        }
        return std::exp(lo);
    }
    // log likelihood ratio of a site against any other place, but for the two bases of the intron next to it; an intron
    // does not speak for itself, as far as it was counted
    double site(const vector<Chain>& c, const vector<Chain>& mean, const vector<double>& w, u64 bases, int di,
                double counted) const {
        double r = 0;
        for (int i = 0; i < (int)c.size(); ++i) {
            if (i == di || i == di + 1) continue;
            const int a = i ? bases >> 2 * (i - 1) & 3 : 0, b = bases >> 2 * i & 3;
            const double p = any[i ? a : 4][b], q = c[i][a][0] + c[i][a][1] + c[i][a][2] + c[i][a][3];
            r += std::log((std::max(0.0, c[i][a][b] - counted) + w[i] * mean[i][a][b]) / (std::max(0.0, q - counted) + w[i])) -
                 std::log(p);
        }
        return r;
    }
    // The same as tables: by position, the base before it (4: none) and the base
    typedef vector<array<array<float, 4>, 5>> Ratios;
    Ratios ratios(int side) const {
        const auto &c = side ? three : five, &mean = side ? three_mean : five_mean;
        const auto& w = side ? three_weight : five_weight;
        const int di = side ? IN3 - 2 : OUT5;
        Ratios r(c.size());
        for (int i = 0; i < (int)c.size(); ++i)
            for (int a = 0; a < 5; ++a)
                for (int b = 0; b < 4; ++b) {
                    const int k = i ? a & 3 : 0;
                    const double q = c[i][k][0] + c[i][k][1] + c[i][k][2] + c[i][k][3];
                    r[i][a][b] = i == di || i == di + 1 ? 0
                                                        : std::log((c[i][k][b] + w[i] * mean[i][k][b]) / (q + w[i])) -
                                                              std::log(any[i ? k : 4][b]);
                }
        return r;
    }
    double five_(const Sites& s, double counted) const {
        return site(five, five_mean, five_weight, s.bases, OUT5, counted);
    }
    double three_(const Sites& s, double counted) const {
        return site(three, three_mean, three_weight, s.bases >> 2 * L5, IN3 - 2, counted);
    }
    static int di5(const Sites& s) { return 4 * s.five(OUT5) + s.five(OUT5 + 1); }
    static int di3(const Sites& s) { return 4 * s.three(IN3 - 2) + s.three(IN3 - 1); }
    // The law of the two sites of an intron together: how often each is unlike the usual ones, and the two bases next to
    // them
    struct Both {
        static constexpr double ODD = 0.01;  // before any is seen; weighs as much as the introns of which one is so
        static constexpr double STRANGE = 0.1;  // samples in which all introns have unusual sites, before any is seen
        // Not all that seems to be an intron is one: there are gaps between a sample and its genome. Aligners prefer to put
        // them where they look like introns, and could do so with this share. The others, whose pairs of bases are those of
        // any place, tell how many there are; and before any is seen, one for so many bases is expected
        static constexpr double PLACED = 0.95, EVERY = 1e5;
        double odd[2] = {ODD, ODD};
        double all = 1;   // introns that taught the pairs of bases
        double many = 0;  // the seeming main introns that are introns,
        double gaps = 0;  // and as many gaps as there could be among them
        double show = 1;  // the share of the introns with usual pairs that cannot be such gaps: only these teach
        array<array<double, 16>, 16> pair{};
        array<double, 16> five{}, three{}, any{};   // and any other place
        array<array<double, 16>, 16> expected{};    // the pairs of bases, before an intron is seen
        double usual(int side, double like) const { return (1 - odd[side]) * std::exp(like) + odd[side]; }
        double pairs(int a, int b, double counted) const {  // logarithm of its share, without what it taught itself
            return std::log(std::max(1e-3 * pair[a][b], pair[a][b] - counted / all) * all / (all - counted));
        }
        struct Main {
            double like5, like3, weight;  // it weighs less if it has copies
            int a, b;                     // its two pairs of bases
        };
        // What is expected before an intron is seen: GT and AG, which the spliceosome needs; GC and AG, or AT and AC,
        // which it also takes; and anything else, as at any other place, no more often than other sites are unlike the
        // usual ones
        static constexpr int GT = 11, GC = 9, AT = 3, AG = 2, AC = 1;
        static bool common(int a, int b) { return ((a == GT || a == GC) && b == AG) || (a == AT && b == AC); }
        void expect(const array<array<double, 4>, 5>& p) {
            for (int a = 0; a < 16; ++a) any[a] = p[4][a >> 2] * p[a >> 2][a & 3];
            for (int a = 0; a < 16; ++a)
                for (int b = 0; b < 16; ++b)
                    expected[a][b] = (1 - ODD) * ((a == GT) * (1 - ODD) + ODD * any[a]) * ((b == AG) * (1 - ODD) + ODD * any[b]);
            expected[GC][AG] += ODD / 2, expected[AT][AC] += ODD / 2;
        }
        // The gaps that there could be among seeming main introns, if so many bases are covered deeply enough to show one. A
        // species can have introns with a pair of bases of its own, too: then all that have it look like introns otherwise
        void count(const vector<Main>& v, double bases) {
            array<array<double, 16>, 16> speaks{};
            for (auto& x : v) speaks[x.a][x.b] += x.like5 + x.like3;
            double usual = 0, others = 1;
            for (auto& x : v)
                common(x.a, x.b) ? usual += 1 : others += 1 / (1 + ODD / (1 - ODD) * std::exp(std::min(700.0, speaks[x.a][x.b])));
            gaps = others / (EVERY / std::max(1.0, bases) + 1 - PLACED);
            show = usual ? std::max(0.0, 1 - PLACED * gaps / usual) : 0;
            many = v.size();
        }
        // the pairs of bases at the ends of a gap
        double gap(int a, int b) const { return PLACED * expected[a][b] + (1 - PLACED) * any[a] * any[b]; }
        // How much likelier are its pairs of bases in introns than in gaps?
        double against(const Main& x) const {
            return expected[x.a][x.b] / gap(x.a, x.b);
        }
        // One round for seeming main introns: how likely each is real, and the shares; returns the largest change of these
        double round(const vector<Main>& v, vector<double>& real) {
            double n[2] = {1, 1}, yes = 1 / ODD, sum = 0, most = 0;
            for (size_t i = 0; i < v.size(); ++i) {
                const Main& x = v[i];
                const double a = usual(0, x.like5), b = usual(1, x.like3), r = many * against(x) * a * b,
                             y = r / (r + gaps);
                n[0] += show * y * odd[0] / a, n[1] += show * y * odd[1] / b, yes += show * y, sum += y, real[i] = y;
            }
            auto set = [&](double& x, double y) { most = std::max(most, std::fabs(std::log(y / x))), x = y; };
            set(odd[0], n[0] / yes), set(odd[1], n[1] / yes), set(many, std::max(1e-9, sum));
            return most;
        }
        // Do the sites of the whole sample say nothing, as those of synthetic genes? Then only the number of its introns
        // and their pairs of bases tell them from gaps. It is so if this makes the sample likelier
        bool strange(const vector<Main>& v, vector<double>& real) {
            double l = -many, other = v.size();
            for (auto& x : v) l += std::log1p(many * against(x) * usual(0, x.like5) * usual(1, x.like3) / gaps);
            for (double o : odd) l += std::log(o / ODD) + (1 / ODD - 1) * std::log((1 - o) / (1 - ODD));
            vector<double> y(v.size());
            for (int round = 0; round < 1000; ++round) {
                double sum = 0;
                for (size_t i = 0; i < v.size(); ++i) {
                    const double r = other * against(v[i]);
                    sum += y[i] = r / (r + gaps);
                }
                const double before = other;
                other = std::max(1e-9, sum);
                if (std::fabs(other - before) < 1e-3 * before) break;
            }
            double m = std::log(STRANGE) - other;
            for (auto& x : v) m += std::log1p(other * against(x) / gaps);
            if (m <= l) return false;
            odd[0] = odd[1] = 1, many = other, real = y;
            return true;
        }
        // Genes whose introns have sites of their own, as those of a virus, of another species or of synthetic genes: one
        // gap can look like an intron, but not all that a gene shows. Is each gene more likely such a one than not? Before
        // any is seen as many are as introns with both sites unlike the usual ones. Returns how many are, and all genes
        array<size_t, 2> foreign(const vector<Main>& v, const vector<int>& gene, vector<u8>& own,
                                 vector<double>& real) const {
            constexpr double USUAL = ODD * ODD;
            vector<double> speaks(own.size(), 0), is(own.size(), 0);
            vector<u8> seen(own.size(), 0);
            auto odds = [&](const Main& x) { return many * against(x) / gaps; };
            for (size_t i = 0; i < v.size(); ++i)
                if (gene[i] >= 0) {
                    const double r = odds(v[i]), sites = usual(0, v[i].like5) * usual(1, v[i].like3);
                    speaks[gene[i]] += v[i].weight * (std::log1p(r) - std::log1p(r * sites)), seen[gene[i]] = 1;
                }
            const double n = std::accumulate(seen.begin(), seen.end(), 0.0);
            double share = USUAL;
            for (int round = 0; round < 1000; ++round) {
                double sum = 1;
                for (size_t g = 0; g < own.size(); ++g)
                    if (seen[g]) sum += is[g] = 1 / (1 + (1 - share) / share * std::exp(-speaks[g]));
                const double before = share;
                share = sum / (1 / USUAL + n);
                if (std::fabs(std::log(share / before)) < 1e-3) break;
            }
            size_t some = 0;
            for (size_t g = 0; g < own.size(); ++g) some += own[g] = is[g] > 0.5;
            for (size_t i = 0; i < v.size(); ++i)
                if (gene[i] >= 0 && own[gene[i]]) real[i] = odds(v[i]) / (1 + odds(v[i]));
            return {some, (size_t)n};
        }
        // The pairs of bases of those that are real, and of as many expected ones as it takes for one that is unlike them
        void learn(const vector<Main>& v, const vector<double>& real) {
            array<array<double, 16>, 16> count;
            for (int a = 0; a < 16; ++a)
                for (int b = 0; b < 16; ++b) count[a][b] = expected[a][b] / ODD;
            for (size_t i = 0; i < v.size(); ++i) count[v[i].a][v[i].b] += v[i].weight * real[i];
            all = 1;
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
    // better shares of the kernels for these counts, and some more that are spread over all lengths
    static array<double, LENGTHS> parts(const array<double, LENGTHS>& part, const array<double, LENGTHS>& s,
                                        const array<double, LENGTHS>& count, double more) {
        array<double, LENGTHS> q;
        q.fill(more / LENGTHS);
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
