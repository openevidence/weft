// Introns that reads show by mistake. A read with errors is often aligned a few bases beside its splice site, or its
// end to a wrong place, and at a deep gene the same mistake comes up again and again. But at a wrong place the first
// bases beside the intron are right only by chance. How many are right there at real introns and at mistakes, how many
// reads a mistake collects beside a stronger intron, and what the sites look like is learned from the sample. Without a
// genome only the counts are left: how many real introns are seen once follows from how many are seen twice and three
// times.
#pragma once
#include "beside.hpp"
#include "likeness.hpp"
#include "tails.hpp"

namespace weft::rg {

// The reads of an intron by the number of right bases beside it. Reads at one place share their errors, so their kinds
// are a draw from a Dirichlet-multinomial distribution
class Kinds {
  public:
    static constexpr int FEW = 64, STEPS = 8,
                         SIZE = FEW + 26 * STEPS;  // more reads are counted in steps of an eighth of a doubling
    static int bin(u32 n) { return n < FEW ? n : std::min(SIZE - 1, FEW + (int)(STEPS * std::log2((double)n / FEW))); }
    static double value(int b) { return b < FEW ? b : FEW * std::exp2((b - FEW + 0.5) / STEPS); }
    static constexpr int N = Bam::RIGHT + 1;
    typedef array<short, N + 1> Counts;              // of the reads of each kind, and of all, as bins
    typedef array<array<double, SIZE>, N + 1> Sums;  // how many introns have such a count
    static Counts bins(const array<u32, N>& n) {
        Counts c;
        u32 all = 0;
        for (int k = 0; k < N; ++k) c[k] = bin(n[k]), all += n[k];
        c[N] = bin(all);
        return c;
    }
    array<double, N> a;
    Kinds() { a.fill(1); }
    void prepare() {
        for (int k = 0; k <= N; ++k) {
            const double x = of(k), zero = std::lgamma(x);
            for (int b = 0; b < SIZE; ++b) rise[k][b] = std::lgamma(x + value(b)) - zero;
        }
    }
    double log_(const Counts& c) const {
        double s = -rise[N][c[N]];
        for (int k = 0; k < N; ++k) s += rise[k][c[k]];
        return s;
    }
    // the likeliest parameters for these introns and one more, one read of which is divided like this
    void fit(const Sums& S, const array<double, N>& one) {
        for (int round = 0; round < 200; ++round) {
            double most = 0, s[N + 1];
            for (int k = 0; k <= N; ++k) {
                const double x = of(k), zero = digamma(x);
                s[k] = digamma(x + (k < N ? one[k] : 1)) - zero;
                for (int b = 1; b < SIZE; ++b)
                    if (S[k][b] > 0) s[k] += S[k][b] * (digamma(x + value(b)) - zero);
            }
            for (int k = 0; k < N; ++k) {
                const double r = s[k] / s[N];
                a[k] = std::min(1e4, std::max(1e-4, a[k] * r));
                most = std::max(most, std::fabs(std::log(r)));
            }
            if (most < 1e-4) break;
        }
    }

  private:
    array<array<double, SIZE>, N + 1> rise;
    double of(int k) const { return k < N ? a[k] : std::accumulate(a.begin(), a.end(), 0.0); }
};

class Slips {
    static constexpr int NEAR = 128;  // a read that misses a site by up to this many bases belongs to that site
    static constexpr int BINS = 12,
                         GROUPS =
                             3 * BINS + 3;  // distances of the 5' site, of the 3' site, of both; three for introns
                                            // with none beside: they share no site with a stronger one, or one, or both
    static constexpr int DEEP = 8;          // molecules that show what most of them do
    struct Junction {
        int left, right;
        u64 key = 0;               // of its place, the same for its mirror image
        double all = 0, told = 0;  // its reads, and those that were compared with the genome
        array<u32, Kinds::N> n{};  // these by the right bases beside it
        Kinds::Counts kinds;
        int parent = -1, far = -1;        // a stronger one beside it; one that shares a site farther off
        double near = 0, off = 0;         // its reads divided by the distance
        int group = 3 * BINS, pair = -1;  // and its numbers of reads among those of the group
        double over = 0;                  // reads of the stronger one
        double u = 0, v = 0;              // logarithms of its reads, and of their ratio to those of others there
        int top5 = -1, top3 = -1;         // the strongest one that shares the site, if it is stronger
        bool main = false;                // most molecules use it where it lies
        double on = 0;                    // molecules that read on at its sites, the fewer of both
        Likeness::Sites sites;
        double like5 = 0, like3 = 0;    // log likelihood ratios of its sites, but for the pairs of bases
        int alike = 0;                  // see Likeness
        double doubt5 = 1, doubt3 = 1;  // of its sites: that of a stronger, real intron is real
        double astray = 0;              // doubt that the stronger one beside it is real
        double real = 1;
        bool guided = false;  // annotated in optional -G guide GTF
        int to = -1;          // the one that its reads belong to, -2: none
    };
    typedef vector<Junction> Table;
    struct Laws {
        // Log odds that an intron is real if none is beside it: w0 + w1 u + w2 v. More reads, or a greater share, never
        // speak against it. Unless the sample says otherwise it is as likely real as not if its reads are as many as
        // the noise in those around, the square root of their number
        static constexpr array<double, 3> USUAL{0, 1, 1};
        // And if one is beside it: as many real ones as places for mistakes, which take one in a hundred reads
        Beside::Law beside{0, std::log(0.01),
                           0};  // at any distance; at each it is like this unless the sample says otherwise
        array<array<double, 3>, GROUPS> w;
        Kinds clean, chance;  // the reads of real introns, and of mistakes
        double odd[2] = {ODD,
                         ODD};  // share of the real introns whose reads look like those of mistakes, and the reverse
        array<double, 16> five, three;                  // mistakes: the pairs of bases at their own sites
        array<double, Likeness::LENGTHS> length, part;  // and the lengths, if none is beside: a mixture of kernels
        array<double, Likeness::ALIKE> alike[2];        // how alike their ends are: with one beside, and with none
        static constexpr double ODD = 0.01;
        Laws() {
            w.fill(beside);
            std::fill(w.begin() + 3 * BINS, w.end(), USUAL);
            five.fill(1.0 / 16), three.fill(1.0 / 16), part.fill(1.0 / Likeness::LENGTHS);
            length = Likeness::smooth(part);
            for (auto& x : alike) x.fill(1.0 / Likeness::ALIKE);
        }
        template <class A>
        static void norm(A& a) {
            const double s = std::accumulate(a.begin(), a.end(), 0.0);
            for (double& x : a) x /= s;
        }
    };
    Likeness mainly;
    Likeness::Both both;  // the sites of real introns
    array<double, Likeness::LENGTHS> length{};
    array<double, Likeness::ALIKE> alike{};
    array<double, Kinds::N> usual[2];  // reads of main introns by kind, and as chance would have it at a wrong place
    Kinds clean;  // the law of the former, but for a share of the main introns whose reads look like the latter
    double unlike = Laws::ODD;
    bool genome = false;
    double once[3] = {};  // number of real introns that are seen once and have no stronger one beside

    static int bin(int d) { return d <= 6 ? d - 1 : std::min(BINS - 1, 6 + (int)(4 * std::log2(d / 6.0) / 3)); }
    template <class Fn>
    static void introns(const Fragments& F, size_t i, Fn fn) {
        for (u32 b = F.first[i]; b + 1 < F.first[i + 1]; ++b)
            if (b + 1 != F.first[i] + F.cut[i]) fn(b);
    }
    // the introns of one strand of a chromosome, each with a stronger one beside it
    Table table(const Fragments& F, int strand) const {
        struct One {
            int l, r, c;
        };
        vector<One> v;
        for (size_t i = 0; i < F.size(); ++i)
            if (F.strand(i) == strand)
                introns(F, i, [&](u32 b) { v.push_back({F.block[b].second, F.block[b + 1].first, F.right[b]}); });
        std::sort(v.begin(), v.end(),
                  [](const One& a, const One& b) { return std::tie(a.l, a.r) < std::tie(b.l, b.r); });
        Table T;
        for (auto& x : v) {
            if (T.empty() || T.back().left != x.l || T.back().right != x.r)
                T.emplace_back(), T.back().left = x.l, T.back().right = x.r;
            ++T.back().all;
            if (x.c != Bam::UNTOLD) ++T.back().n[x.c], ++T.back().told;
        }
        for (auto& x : T) x.kinds = Kinds::bins(x.n);
        const int n = T.size();
        // near ones are likelier, as the inverse of the distance; if two are alike, the one upstream
        auto before = [&](int j, int k) {
            const Junction &a = T[j], &b = T[k];
            const int d = (a.left + a.right) - (b.left + b.right);
            return a.all != b.all ? a.all > b.all : d ? (d < 0) == (strand == 0) : a.right - a.left > b.right - b.left;
        };
        auto offer = [&](int i, int j, double d, int group) {
            Junction& x = T[i];
            const double w = T[j].all / d;
            if (T[j].all <= x.all) return;
            if (group < 2 * BINS) {
                int& top = group < BINS ? x.top3 : x.top5;  // the other site is shared
                if (top < 0 || T[j].all > T[top].all || (T[j].all == T[top].all && before(j, top))) top = j;
            }
            if (d > NEAR) {
                if (w > x.off || (w == x.off && before(j, x.far))) x.off = w, x.far = j;
            } else if (w > x.near || (w == x.near && before(j, x.parent))) {
                x.near = w, x.parent = j, x.group = group;
            }
        };
        for (int i = 0, j = 0; i < n; i = j) {
            while (j < n && T[j].left == T[i].left) ++j;
            for (int a = i; a < j; ++a)
                for (int b = i; b < j; ++b)
                    if (a != b)
                        offer(a, b, std::abs(T[a].right - T[b].right),
                              (strand == 0) * BINS + bin(std::abs(T[a].right - T[b].right)));
        }
        vector<int> o(n);
        std::iota(o.begin(), o.end(), 0);
        std::sort(o.begin(), o.end(),
                  [&](int a, int b) { return T[a].right != T[b].right ? T[a].right < T[b].right : a < b; });
        for (int i = 0, j = 0; i < n; i = j) {
            while (j < n && T[o[j]].right == T[o[i]].right) ++j;
            for (int a = i; a < j; ++a)
                for (int b = i; b < j; ++b)
                    if (a != b)
                        offer(o[a], o[b], std::abs(T[o[a]].left - T[o[b]].left),
                              (strand == 1) * BINS + bin(std::abs(T[o[a]].left - T[o[b]].left)));
        }
        for (int i = 0, from = 0; i < n; ++i) {
            while (T[from].left < T[i].left - NEAR) ++from;
            if (T[i].parent >= 0) continue;  // sharing a site is likelier
            for (int j = from; j < n && T[j].left <= T[i].left + NEAR; ++j) {
                const int a = std::abs(T[j].left - T[i].left), b = std::abs(T[j].right - T[i].right);
                if (a && b && b <= NEAR) offer(i, j, std::max(a, b), 2 * BINS + bin(std::max(a, b)));
            }
        }
        surround(F, strand, T);
        if (genome) prevail(F, strand, T);
        return T;
    }
    // how many molecules there are at every intron or beside it
    void surround(const Fragments& F, int strand, Table& T) const {
        vector<pair<int, int>> ends, ask;  // a block begins (1) or ends (-1)
        for (int i = 0; i < (int)T.size(); ++i) {
            T[i].u = T[i].v = std::log(T[i].all);
            if (T[i].parent >= 0)
                T[i].over = T[T[i].parent].all, T[i].v -= std::log(T[i].over);
            else if (T[i].far >= 0)
                T[i].v -= std::log(T[T[i].far].all);
            else if (T[i].all == 1 || genome)
                ask.push_back({T[i].left - 1, i}), ask.push_back({T[i].right, i});
        }
        if (ask.empty()) return;
        for (size_t i = 0; i < F.size(); ++i)
            if (F.strand(i) == strand)
                for (u32 b = F.first[i]; b < F.first[i + 1]; ++b)
                    ends.push_back({F.block[b].first, 1}), ends.push_back({F.block[b].second, -1});
        std::sort(ends.begin(), ends.end()), std::sort(ask.begin(), ask.end());
        double now_ = 0;
        size_t k = 0;
        for (auto& q : ask) {
            for (; k < ends.size() && ends[k].first <= q.first; ++k) now_ += ends[k].second;
            Junction& x = T[q.second];  // others than its own
            x.v = std::min(x.v, x.u - std::log(std::max(1.0, now_ - x.all)));
        }
    }
    // the introns that most molecules use where they lie
    static void prevail(const Fragments& F, int strand, Table& T) {
        static constexpr int SURE = 6;  // a molecule reads on at a site if it covers so many bases on both sides of it
        vector<int> from, to, at;
        for (size_t i = 0; i < F.size(); ++i)
            if (F.strand(i) != 1 - strand)
                for (u32 b = F.first[i]; b < F.first[i + 1]; ++b)
                    if (F.block[b].second - F.block[b].first >= 2 * SURE)
                        from.push_back(F.block[b].first + SURE), to.push_back(F.block[b].second - SURE);
        std::sort(from.begin(), from.end()), std::sort(to.begin(), to.end());
        auto over = [&](int x) {
            return (std::upper_bound(from.begin(), from.end(), x) - from.begin()) -
                   (std::lower_bound(to.begin(), to.end(), x) - to.begin());
        };
        for (auto& x : T) {
            if (x.top5 >= 0 || x.top3 >= 0 || x.all < DEEP) continue;
            x.on = std::min(over(x.left), over(x.right));
            x.main = x.all >= x.on;
        }
    }
    // Real introns by the right bases of their reads, as the main ones have them. A few of these can have a wrong base
    // next to them in every read, where the sample differs from the genome
    void reads(const vector<Table>& T) {
        vector<const Junction*> X;
        for (auto& t : T)
            for (auto& x : t)
                if (x.main && x.told > 0) X.push_back(&x);
        std::sort(X.begin(), X.end(), [](const Junction* a, const Junction* b) { return a->key < b->key; });
        Kinds other;
        clean.a = usual[0], other.a = usual[1];
        other.prepare();
        for (int round = 0; round < 100; ++round) {
            clean.prepare();
            Kinds::Sums sum{};
            double odd = 1, all = 1 / Laws::ODD;
            for (const Junction* x : X) {
                const double f =
                    1 / (1 + (1 - unlike) / unlike * std::exp(clean.log_(x->kinds) - other.log_(x->kinds)));
                odd += f, ++all;
                for (int k = 0; k <= Kinds::N; ++k) sum[k][x->kinds[k]] += 1 - f;
            }
            const double before = unlike;
            unlike = odd / all;
            clean.fit(sum, usual[0]);
            if (std::fabs(std::log(unlike / before)) < 1e-3) break;
        }
        LOG("the reads of %.2f%% of the main introns look like those of mistakes", 100 * unlike);
    }
    void look(const Sample& S, vector<Table>& T, int threads) {
        (void)threads;
        size_t known = 0, mains = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+ : known)
        for (int t = 0; t < (int)T.size(); ++t)
            for (auto& x : T[t]) {
                x.sites = Likeness::read(S.G, t / 2, x.left, x.right, t % 2);
                if (x.sites.known) ++known, x.alike = Likeness::alike(S.G, t / 2, x.left, x.right);
            }
        array<double, Likeness::AHEAD + 1> usually{};
        for (auto& t : T)
            for (auto& x : t) {
                if (x.main && x.sites.known) ++mains, ++usually[x.alike];
                x.alike = Likeness::level(x.alike);
            }
        alike = Likeness::by_chance(usually);
        double tail[Likeness::ALIKE + 1] = {};
        for (int s = Likeness::ALIKE; s--;) tail[s] = tail[s + 1] + alike[s];
        vector<Likeness> part(threads);
        vector<array<double, Kinds::N>> seen(threads);
        for (auto& x : seen) x.fill(0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int t = 0; t < (int)T.size(); ++t)
            for (auto& x : T[t]) {
                x.main = x.main && x.sites.known && mains * tail[x.alike] >= 0.5;  // chance does not make one so alike
                if (!x.main) continue;
                Likeness& P = part[omp_get_thread_num()];
                P.add(x.sites, x.right - x.left);
                P.interior(S.G, t / 2, x.left, x.right, t % 2);
                for (int k = 0; k < Kinds::N; ++k) seen[omp_get_thread_num()][k] += x.n[k];
            }
        for (auto& p : part) mainly.add(p);
        mainly.weigh();
        for (double& x : mainly.length) x += 1.0 / Likeness::LENGTHS;
        length = Likeness::smooth(mainly.length);
        for (int k = 0; k < Kinds::N; ++k) {
            usual[0][k] = 1, usual[1][k] = std::pow(16, -k);  // a base on each side
            for (auto& x : seen) usual[0][k] += x[k];
        }
        for (auto& x : usual) Laws::norm(x);
        reads(T);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (size_t t = 0; t < T.size(); ++t)
            for (auto& x : T[t])
                if (x.sites.known) x.like5 = mainly.five_(x.sites, x.main), x.like3 = mainly.three_(x.sites, x.main);
        vector<array<double, 2>> like;
        array<array<double, 16>, 16> pair{};
        for (auto& t : T)
            for (auto& x : t)
                if (x.main) like.push_back({x.like5, x.like3}), ++pair[Likeness::di5(x.sites)][Likeness::di3(x.sites)];
        std::sort(like.begin(), like.end());
        both.learn(like, pair);
        LOG("%zu introns lie on the genome; %.0f of them are the main ones where they lie. Unlike the usual ones are "
            "%.2f%% of their 5' sites, %.2f%% of their 3' sites, and both of %.2f%%",
            known, mainly.n, 100 * both.part[1][0], 100 * both.part[0][1], 100 * both.part[1][1]);
    }
    double evidence(const Junction& x, const Laws& L, bool lone) const {
        if (!x.sites.known) return 0;
        const int a = Likeness::di5(x.sites), b = Likeness::di3(x.sites), l = Likeness::bin(x.right - x.left);
        double e = both.sites(x.like5, x.like3, x.doubt5, x.doubt3) + both.pairs(a, b, x.doubt5, x.doubt3) -
                   x.doubt5 * std::log(L.five[a]) - x.doubt3 * std::log(L.three[b]);
        if (lone) e += std::max(x.doubt5, x.doubt3) * std::log(length[l] / L.length[l]);
        e += std::log(alike[x.alike] / L.alike[lone][x.alike]);
        e = std::max(-300.0, std::min(300.0, e));
        return x.guided ? std::max(0.0, e) : e;
    }
    struct Sums {
        double all = 0;  // log likelihood
        Kinds::Sums chance{};
        double odd = 0, n = 0;                      // mistakes whose reads look like those of real introns, and all
        array<double, 16> five{}, three{};          // mistakes: the pairs of bases at their own sites
        array<double, Likeness::LENGTHS> length{};  // and the lengths, if none is beside
        array<double, Likeness::ALIKE> alike[2]{};  // how alike their ends are
    };
    // a better law for a group
    Sums step(const vector<Junction*>& X, vector<Beside::Pair>& P, const Laws& L, array<double, 3>& W, bool lone,
              int shared) const {
        Sums S;
        double seen = 0, free = 1e-9;
        if (!lone) Beside::odds(P, W);
        for (Junction* x : X) {
            const double a = L.clean.log_(x->kinds), b = L.chance.log_(x->kinds), top = std::max(a, b),
                         s = std::exp(a - top), t = std::exp(b - top), r = (1 - L.odd[0]) * s + L.odd[0] * t,
                         m = (1 - L.odd[1]) * t + L.odd[1] * s;
            auto alone = [&](const array<double, 3>& w) {
                return 1 / (1 + std::exp(-w[0] - w[1] * x->u - w[2] * x->v));
            };
            double p = lone ? alone(W) : 1 / (1 + std::exp(-P[x->pair].odds));
            // Beside a mistake it is real only if it would also be without that one: both can come from the same true
            // intron
            if (x->astray) p *= 1 - x->astray * (1 - alone(L.w[3 * BINS]));
            const double A = p * r * std::exp(evidence(*x, L, lone)), B = (1 - p) * m, y = A / (A + B), w = B / (A + B);
            x->real = y;
            S.all += std::log(A + B) + top;
            if (!lone) S.all += P[x->pair].all, P[x->pair].real += y, P[x->pair].wrong += w;
            if (x->told > 0) {
                const double f = y * L.odd[0] * t / r, g = w * L.odd[1] * s / m;
                for (int k = 0; k <= Kinds::N; ++k) S.chance[k][x->kinds[k]] += w - g + f;
                S.odd += g, S.n += w;
            }
            if (x->sites.known) {  // the evidence is relative to a mistake
                const int c = Likeness::di5(x->sites), d = Likeness::di3(x->sites),
                          l = Likeness::bin(x->right - x->left);
                const double e = lone ? std::max(x->doubt5, x->doubt3) : 0;
                S.all += x->doubt5 * std::log(L.five[c]) + x->doubt3 * std::log(L.three[d]) +
                         e * std::log(L.length[l]) + std::log(L.alike[lone][x->alike]);
                S.five[c] += w * x->doubt5, S.three[d] += w * x->doubt3, S.length[l] += w * e,
                    S.alike[lone][x->alike] += w;
            }
            if (x->all == 1) seen += p, free += p * (1 - p);
        }
        if (!lone) return S;
        const double w = W[0];
        regress(X, W);
        if (!genome) W[0] = w + std::min(1.0, std::max(-1.0, (once[shared] - seen) / free));
        return S;
    }
    // The likeliest weights if the introns are real with these probabilities: Newton's method, with shorter steps where
    // a whole one goes too far
    static void regress(const vector<Junction*>& X, array<double, 3>& W) {
        struct Place {
            double value = 0, q[3], H[3][3] = {};
        };
        auto at = [&](const array<double, 3>& w) {
            Place P;
            for (int i = 0; i < 3; ++i) P.q[i] = Laws::USUAL[i] - w[i], P.H[i][i] = 1, P.value -= P.q[i] * P.q[i] / 2;
            for (const Junction* x : X) {
                const double z[3] = {1, x->u, x->v}, e = w[0] + w[1] * x->u + w[2] * x->v, p = 1 / (1 + std::exp(-e));
                P.value += x->real * e - std::max(0.0, e) - std::log1p(std::exp(-std::fabs(e)));
                for (int i = 0; i < 3; ++i) {
                    P.q[i] += (x->real - p) * z[i];
                    for (int j = 0; j < 3; ++j) P.H[i][j] += p * (1 - p) * z[i] * z[j];
                }
            }
            return P;
        };
        Place P = at(W);
        for (int round = 0; round < 50; ++round) {
            array<double, 3> to = W;
            solve(P.H, P.q, to);
            Place Q = at(to);
            for (int half = 0; !(Q.value >= P.value) && half < 30; ++half) {
                for (int i = 0; i < 3; ++i) to[i] = (to[i] + W[i]) / 2;
                Q = at(to);
            }
            const double gain = Q.value - P.value;
            if (!(gain > 0)) break;
            W = to, P = Q;
            if (gain < 0.01) break;
        }
    }
    // The likeliest step that keeps the signs
    static void solve(const double (&H)[3][3], const double (&q)[3], array<double, 3>& W) {
        bool fixed[3] = {false, false, false};
        double d[3], h[3][4];
        for (bool again = true; again;) {
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) h[i][j] = fixed[i] || fixed[j] ? i == j : H[i][j];
                h[i][3] = fixed[i] ? -W[i] : q[i];
                for (int j = 0; j < 3; ++j)
                    if (!fixed[i] && fixed[j]) h[i][3] += H[i][j] * W[j];
            }
            for (int i = 0; i < 3; ++i)
                for (int j = i + 1; j < 3; ++j) {
                    const double f = h[j][i] / h[i][i];
                    for (int k = i; k < 4; ++k) h[j][k] -= f * h[i][k];
                }
            for (int i = 2; i >= 0; --i) {
                d[i] = h[i][3];
                for (int j = i + 1; j < 3; ++j) d[i] -= h[i][j] * d[j];
                d[i] /= h[i][i];
            }
            again = false;
            if (!fixed[1] && W[1] + d[1] < 0) fixed[1] = again = true;
            if (!fixed[2] && W[2] + d[2] < 0) fixed[2] = again = true;
        }
        for (int i = 0; i < 3; ++i) W[i] += d[i];
    }
    struct Groups {
        vector<vector<Junction*>> X = vector<vector<Junction*>>(GROUPS);
        vector<vector<Beside::Pair>> pair =
            vector<vector<Beside::Pair>>(3 * BINS);              // numbers of reads that occur in a group
        vector<Beside::Pair> any;                                // and in any of them
        vector<vector<int>> at = vector<vector<int>>(3 * BINS);  // where the former are among the latter
        void count() {
            typedef std::pair<int, int> Two;
            auto two = [](const Junction* x) {
                return Two(Kinds::bin(x->all), Kinds::bin(x->over));
            };
            auto unique = [](vector<Two>& v) {
                std::sort(v.begin(), v.end()), v.erase(std::unique(v.begin(), v.end()), v.end());
            };
            auto find = [](const vector<Two>& v, const Two& t) {
                return std::lower_bound(v.begin(), v.end(), t) - v.begin();
            };
            auto numbers = [](const vector<Two>& v) {
                vector<Beside::Pair> p;
                for (auto& t : v) p.push_back({Kinds::value(t.first), Kinds::value(t.second)});
                return p;
            };
            vector<vector<Two>> v(3 * BINS);
            vector<Two> all;
            for (int g = 0; g < 3 * BINS; ++g) {
                for (auto* x : X[g]) v[g].push_back(two(x));
                unique(v[g]);
                for (auto* x : X[g]) x->pair = find(v[g], two(x));
                pair[g] = numbers(v[g]);
                all.insert(all.end(), v[g].begin(), v[g].end());
            }
            unique(all);
            any = numbers(all);
            for (int g = 0; g < 3 * BINS; ++g)
                for (auto& t : v[g]) at[g].push_back(find(all, t));
        }
    };
    double step(Groups& G, Laws& L, int threads) const {
        (void)threads;
        vector<Sums> s(GROUPS);
        L.clean.prepare(), L.chance.prepare();
        Laws M = L;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int g = 0; g < GROUPS; ++g) {
            vector<Beside::Pair> none;
            const bool lone = g >= 3 * BINS;
            s[g] = step(G.X[g], lone ? none : G.pair[g], L, M.w[g], lone, g - 3 * BINS);
        }
        const Laws first;  // weighs as much as one intron
        for (auto& p : G.any) p.real = p.wrong = 0;
        for (int g = 0; g < 3 * BINS; ++g)
            for (size_t i = 0; i < G.at[g].size(); ++i) {
                auto& p = G.any[G.at[g][i]];
                p.real += G.pair[g][i].real, p.wrong += G.pair[g][i].wrong;
            }
        Beside::fit(G.any, first.beside, M.beside);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int g = 0; g < 3 * BINS; ++g) Beside::fit(G.pair[g], M.beside, M.w[g]);
        Sums a;
        a.five = first.five, a.three = first.three;
        std::copy(first.alike, first.alike + 2, a.alike);
        auto add = [](auto& x, const auto& y) {
            for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
        };
        for (auto& x : s) {
            a.all += x.all;
            for (int k = 0; k <= Kinds::N; ++k) add(a.chance[k], x.chance[k]);
            a.odd += x.odd, a.n += x.n;
            add(a.five, x.five), add(a.three, x.three), add(a.length, x.length);
            for (int k : {0, 1}) add(a.alike[k], x.alike[k]);
        }
        if (genome) M.chance.fit(a.chance, usual[1]);
        M.odd[1] = (1 + a.odd) / (1 / Laws::ODD + a.n);
        M.five = a.five, M.three = a.three;
        std::copy(a.alike, a.alike + 2, M.alike);
        M.part = Likeness::parts(L.part, L.length, a.length);
        bound(M);
        L = M;
        return a.all;
    }
    static void bound(Laws& L) {
        for (int g = 0; g < GROUPS; ++g)
            if (g < 3 * BINS)
                Beside::bound(L.w[g]);
            else
                L.w[g][1] = std::max(0.0, L.w[g][1]), L.w[g][2] = std::max(0.0, L.w[g][2]);
        for (double& x : L.odd) x = std::min(1 - 1e-6, std::max(1e-6, x));
        Laws::norm(L.five), Laws::norm(L.three);
        for (auto& x : L.alike) Laws::norm(x);
        L.length = Likeness::smooth(L.part);
    }
    // a step along the line of the last two (squared extrapolation)
    static Laws ahead(const Laws& a, const Laws& b, const Laws& c) {
        auto list = [](const Laws& L) {
            vector<double> v;
            for (auto& w : L.w) v.insert(v.end(), w.begin(), w.end());
            return v;
        };
        const vector<double> x = list(a), y = list(b), z = list(c);
        double rr = 0, vv = 0;
        for (size_t i = 0; i < x.size(); ++i)
            rr += (y[i] - x[i]) * (y[i] - x[i]), vv += (z[i] - 2 * y[i] + x[i]) * (z[i] - 2 * y[i] + x[i]);
        const double s = vv > 0 ? std::max(1.0, std::sqrt(rr / vv)) : 1;
        auto at = [&](size_t i) {
            return x[i] + 2 * s * (y[i] - x[i]) + s * s * (z[i] - 2 * y[i] + x[i]);
        };
        Laws L = c;
        size_t i = 0;
        for (auto& w : L.w)
            for (double& t : w) t = at(i++);
        bound(L);
        return L;
    }

  public:
    void correct(Sample& S, int threads) {
        (void)threads;
        genome = !S.G.empty();
        const int n = S.F.size();
        for (auto& x : usual) x.fill(1.0 / Kinds::N);
        vector<Table> T(2 * n);
        vector<vector<int>> order(2 * n);  // of the introns, those with more reads first
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int t = 0; t < 2 * n; ++t) {
            T[t] = table(S.F[t / 2], t % 2);
            order[t].resize(T[t].size());
            std::iota(order[t].begin(), order[t].end(), 0);
            std::stable_sort(order[t].begin(), order[t].end(), [&](int a, int b) { return T[t][a].all > T[t][b].all; });
            u64 h = 0;
            for (char c : S.chrom[t / 2]) h = mix(h + (u8)c);
            for (auto& x : T[t]) x.key = mix(h + Fragments::content({{x.left, x.right}}, 1, t % 2, S.size[t / 2]));
        }
        if (genome) look(S, T, threads);
        if (!S.guide.empty()) {
            for (int t = 0; t < 2 * n; ++t) {
                const auto& g = S.guide[t];
                if (g.empty()) continue;
                for (auto& x : T[t]) {
                    const pair<int, int> key(x.left, x.right);
                    if (std::binary_search(g.begin(), g.end(), key)) x.guided = true;
                }
            }
        }
        Groups G;
        // Where the sequence says nothing, only introns seen once are in question, and the counts tell how many are
        // real.
        double seen[3][4] = {};  // introns with none beside that are seen once, twice, three times
        for (auto& t : T)
            for (auto& x : t) {
                const int k = (x.top5 >= 0) + (x.top3 >= 0);
                if (x.parent < 0) x.group += k;
                x.doubt5 = x.top5 < 0, x.doubt3 = x.top3 < 0;
                if (x.parent >= 0 || (genome ? k < 2 : x.all == 1)) G.X[x.group].push_back(&x);
                if (x.parent < 0 && x.all < 4) ++seen[k][(int)x.all];
            }
        for (auto& g : G.X)  // so that sums do not depend on the order of the chromosomes
            std::sort(g.begin(), g.end(), [](const Junction* a, const Junction* b) { return a->key < b->key; });
        G.count();
        const double fall = std::log((seen[0][2] + 1) / (seen[0][3] + 1)) / std::log(1.5);
        for (int k : {0, 1, 2}) once[k] = std::min(0.99 * seen[k][1], (seen[k][2] + 1) * std::pow(2, fall));
        Laws L;
        L.clean = clean, L.odd[0] = unlike, L.chance.a = usual[1];
        int rounds = 0;
        auto learn = [&] {
            double before = -1e300;
            for (int k = 0; k < 300; ++k) {
                const Laws a = L;
                Laws b = a;
                const double la = step(G, b, threads);
                Laws c = b;
                step(G, c, threads);
                Laws d = ahead(a, b, c);
                const double ld = step(G, d, threads);
                rounds += 3;
                L = ld >= la ? d : c;
                if (std::abs(la - before) < 1) break;
                before = la;
            }
            step(G, L, threads);
            ++rounds;
        };
        // A site is real if a stronger intron that uses it is real. At first all stronger ones are taken for real
        learn();
        for (size_t before = -1; genome;) {
            size_t changed = 0;
            for (int t = 0; t < 2 * n; ++t)
                for (int i : order[t]) {
                    auto& x = T[t][i];
                    auto doubt = [&](int j) {
                        return j < 0 ? 1 : 1 - T[t][j].real;
                    };
                    const double a = doubt(x.top5), b = doubt(x.top3), c = x.parent < 0 ? 0 : doubt(x.parent);
                    changed += ((a < 0.5) != (x.doubt5 < 0.5)) + ((b < 0.5) != (x.doubt3 < 0.5)) +
                               ((c < 0.5) != (x.astray < 0.5));
                    x.doubt5 = a, x.doubt3 = b, x.astray = c;
                    if (x.parent < 0 && x.top5 >= 0 && x.top3 >= 0) x.real = (1 - a) * (1 - b);
                }
            if (changed >= before) break;
            before = changed;
            learn();
        }
        size_t all = 0, wrong = 0, moved = 0, cuts = 0;
        for (int k = 0; k < 2 * n; ++k) {
            auto& t = T[k];
            for (int i : order[k]) {
                auto& x = t[i];
                ++all;
                if (x.real >= 0.5) continue;
                ++wrong;
                x.to = -2;
                if (x.parent < 0) continue;
                const int p = t[x.parent].to == -1 ? x.parent : t[x.parent].to;
                if (p >= 0 && std::abs(t[p].left - x.left) <= NEAR && std::abs(t[p].right - x.right) <= NEAR) x.to = p;
            }
        }
        S.trust.resize(2 * n);
        for (int t = 0; t < 2 * n; ++t)
            for (auto& x : T[t])
                if (x.to == -1) S.trust[t].push_back({x.left, x.right, (float)x.real, (float)x.all});
        size_t onward = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+ : moved, cuts, onward)
        for (int c = 0; c < n; ++c) {
            Fragments& F = S.F[c];
            Fragments G;
            std::unique_ptr<Onward> on;
            if (!F.at.empty() && !S.G.empty() && S.G.size(c)) on.reset(new Onward(S, c));
            vector<Block> longer;
            vector<int> to;  // the intron to which the one after each block moves; -1: it stays, -2: none
            for (size_t i = 0; i < F.size(); ++i) {
                const u32 a = F.first[i], z = F.first[i + 1];
                u32 from = a;
                if (F.strand(i) < 2 && z > a + 1) {
                    const Table& t = T[2 * c + F.strand(i)];
                    to.assign(z - a, -1);
                    introns(F, i, [&](u32 b) {
                        const pair<int, int> v(F.block[b].second, F.block[b + 1].first);
                        to[b - a] =
                            std::lower_bound(t.begin(), t.end(), v, [](const Junction& x, const pair<int, int>& y) {
                                return std::tie(x.left, x.right) < std::tie(y.first, y.second);
                            })->to;
                    });
                    auto place = [&](u32 b) {
                        Block x = F.block[b];
                        if (b > a && to[b - 1 - a] >= 0) x.first = t[to[b - 1 - a]].right;
                        if (to[b - a] >= 0) x.second = t[to[b - a]].left;
                        return x;
                    };
                    for (bool again = true; again;) {  // an intron cannot move to where it leaves nothing of an exon
                        again = false;
                        vector<u32> none;
                        for (u32 b = a; b < z; ++b) {
                            const Block x = place(b);
                            if (x.first < x.second) continue;
                            if (b > a && to[b - 1 - a] >= 0) none.push_back(b - 1);
                            if (to[b - a] >= 0) none.push_back(b);
                        }
                        for (u32 b : none) to[b - a] = -2, again = true;
                    }
                    for (u32 b = a; b < z; ++b) {
                        const Block x = place(b);
                        if (b > a && to[b - 1 - a] == -2) G.take(F, i, from, b), from = b, ++cuts;
                        moved += to[b - a] >= 0;
                        if (b > a) F.block[b].first = x.first;
                        F.block[b].second = x.second;
                    }
                }
                if (on && from == a && i < F.at.size() && F.at[i]) {
                    longer.assign(&F.block[a], &F.block[0] + z);
                    int strand = F.strand(i);
                    if (on->extend(longer, strand, F.tails[F.at[i] - 1])) {
                        G.put(longer, (F.info[i] & ~3) | strand, F.key[i],
                              i < F.cell.size() ? F.cell[i] : 0u, !F.cell.empty(),
                              i < F.nh.size() ? F.nh[i] : (u16)1, !F.nh.empty());
                        ++onward;
                        continue;
                    }
                }
                G.take(F, i, from, z);
            }
            vector<u32>().swap(G.at);
            G.sort();
            vector<u8>().swap(G.right);
            F = std::move(G);
        }
        LOG("%zu introns, %zu of them mistakes (%d rounds); molecules corrected %zu "
            "times, divided %zu times; %zu go on beyond their alignment",
            all, wrong, rounds, moved, cuts, onward);
    }
};

}  // namespace weft::rg
