// Introns that reads show by mistake. A read with errors is often aligned a few bases beside its splice site, or its
// end to a wrong place, and at a deep gene the same mistake comes up again and again. But at a wrong place the first
// bases beside the intron are right only by chance. How many are right there at real introns and at mistakes, how many
// reads a mistake collects beside a stronger intron, and what the sites look like is learned from the sample. Without a
// genome only the counts are left: how many real introns are seen once follows from how many are seen twice and three
// times.
#pragma once
#include "beside.hpp"
#include "clues.hpp"
#include "regress.hpp"
#include "sweep.hpp"
#include "tails.hpp"
#include "teacher.hpp"

namespace weft::rg {

// The reads of an intron by the number of right bases beside it, and by whether they fit in one place only. Reads at one
// place share their errors, so their kinds are a draw from a Dirichlet-multinomial distribution
class Kinds {
  public:
    static constexpr int FEW = 64, STEPS = 8,
                         SIZE = FEW + 24 * STEPS;  // more reads are counted in steps of an eighth of a doubling
    static int bin(u32 n) { return n < FEW ? n : std::min(SIZE - 1, FEW + (int)(STEPS * std::log2((double)n / FEW))); }
    static double value(int b) { return b < FEW ? b : FEW * std::exp2((b - FEW + 0.5) / STEPS); }
    static constexpr int ONE = Reads::RIGHT + 1, N = 3 * ONE;  // by the doubt of their place, and by the right bases
    typedef array<u8, N + 1> Counts;                 // of the reads of each kind, and of all, as bins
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
            const double x = of(k), zero = log_gamma(x);
            for (int b = 0; b < SIZE; ++b) rise[k][b] = log_gamma(x + value(b)) - zero;
        }
    }
    double log_(const Counts& c) const {
        double s = -rise[N][c[N]];
        for (int k = 0; k < N; ++k) s += rise[k][c[k]];
        return s;
    }
    double log_(const array<double, N>& one) const {  // for one read that is divided like this
        double s = log_gamma(of(N)) - log_gamma(of(N) + 1);
        for (int k = 0; k < N; ++k) s += log_gamma(a[k] + one[k]) - log_gamma(a[k]);
        return s;
    }
    // the likeliest parameters for these introns and some more, each with one read that is divided like this
    void fit(const Sums& S, const array<double, N>& one, double more) {
        for (int round = 0; round < 200; ++round) {
            double most = 0, s[N + 1];
            for (int k = 0; k <= N; ++k) {
                const double x = of(k), zero = digamma(x);
                s[k] = more * (digamma(x + (k < N ? one[k] : 1)) - zero);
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
        u64 key = 0;  // of its place, the same for its mirror image
        Likeness::Sites sites;
        float all = 0, moved = 0;      // its reads, and those of them that the annotation put here
        int parent = -1, far = -1;     // a stronger one beside it; one that shares a site farther off
        int top5 = -1, top3 = -1;      // the strongest one that shares the site, if it is stronger
        int to = -1;                   // the one that its reads belong to, -2: none
        float over = 0;                // reads of the stronger one
        float v = 0;                   // logarithm of the ratio of its reads to those of others there
        float like5 = 0, like3 = 0;    // log likelihood ratios of its sites, but for the pairs of bases
        float taught = 0;              // how much it, and those with the same bases, told about these and about lengths
        float doubt5 = 1, doubt3 = 1;  // of its sites: that of a stronger, real intron is real
        float astray = 0;              // doubt that the stronger one beside it is real
        float odds = 9;                // log odds that it is real by all that is known without an annotation
        float real = 1, blind = 1;     // probability that it is real; the same if the annotation did not hold it
        float lasting = 1;             // see Lasting
        Kinds::Counts kinds{};  // of its reads, by the right bases beside it
        u8 alike = 0;           // see Likeness
        u8 group = 3 * BINS;
        bool told = false;   // some reads were compared with the genome
        bool known = false;  // the bases at its sites are known
        bool main = false;   // most molecules use it where it lies
        bool guided = false;  // it is in the annotation that was given
        bool own = false;     // it is of a gene whose introns have sites of their own
        void says(double x) { odds = x, real = 1 / (1 + std::exp(-x)); }
    };
    typedef vector<Junction> Table;
    struct Laws {
        // Log odds that an intron is real if none is beside it: w0 + w1 u + w2 v. More reads, or a greater share, never
        // speak against it. Unless the sample says otherwise it is as likely real as not if its reads are as many as
        // the noise in those around, the square root of their number
        static constexpr Weights USUAL{0, 1, 1};
        // And if one is beside it: as many real ones as places for mistakes, which take one in a hundred reads
        Beside::Law beside{0, std::log(0.01),
                           0};  // at any distance; at each it is like this unless the sample says otherwise
        array<Weights, GROUPS> w;
        Kinds chance;  // the reads of mistakes
        // Share of the real introns whose reads look like those of mistakes; and the reverse, beside a stronger one, and
        // with none beside: there an aligner looks for a place that fits, and before any is seen it finds one every other
        // time. What the sample says about it is the same for both
        double odd[3] = {ODD, ODD, 0.5};
        array<double, 16> five, three;                  // mistakes: the pairs of bases at their own sites,
        array<double, 256> pair;                        // and how much more often two of them go together than by chance
        array<double, Likeness::LENGTHS> length, part;  // and the lengths, if none is beside: a mixture of kernels
        array<double, Likeness::ALIKE> alike[2];        // how alike their ends are: with one beside, and with none
        // before any is seen; and the other laws, too, weigh as much as the introns of which one is so before any is seen
        static constexpr double ODD = 0.01;
        Laws() {
            w.fill(beside);
            std::fill(w.begin() + 3 * BINS, w.end(), USUAL);
            five.fill(1.0 / 16), three.fill(1.0 / 16), pair.fill(1), part.fill(1.0 / Likeness::LENGTHS);
            length = Likeness::smooth(part);
            for (auto& x : alike) x.fill(1.0 / Likeness::ALIKE);
        }
        template <class A>
        static void norm(A& a) {
            const double s = std::accumulate(a.begin(), a.end(), 0.0);
            for (double& x : a) x /= s;
        }
    };
    // The laws before any mistake is seen: aligners put gaps where they look like introns, and only by chance are their
    // ends more alike than those of introns
    Laws before() const {
        Laws L;
        if (!genome) return L;
        L.alike[0] = L.alike[1] = alike;
        L.five.fill(0), L.three.fill(0);
        for (int k = 0; k < 256; ++k)
            L.pair[k] = both.gap(k / 16, k % 16), L.five[k / 16] += L.pair[k], L.three[k % 16] += L.pair[k];
        for (int k = 0; k < 256; ++k) L.pair[k] /= L.five[k / 16] * L.three[k % 16];
        return L;
    }
    // What speaks for these laws before anything is seen, as a logarithm: each has the weight that step gives it
    double before(const Laws& L) const {
        static constexpr double MANY = 1 / Laws::ODD;
        const Laws first = before();
        Sum all;
        auto shares = [&](const auto& x, const auto& usual) {
            for (size_t i = 0; i < x.size(); ++i)
                if (usual[i] > 0) all += MANY * usual[i] * std::log(x[i]);
        };
        auto near = [&](const auto& x, const auto& usual, int from) {
            for (int i = from; i < 3; ++i) all += -(x[i] - usual[i]) * (x[i] - usual[i]) / 2;
        };
        for (int g = 0; g < GROUPS; ++g) {
            const auto& w = L.w[g];
            if (g < 3 * BINS) {
                near(w, L.beside, 0);
            } else {
                near(w, Laws::USUAL, 1);
                all += w[0] / 2 - std::max(0.0, w[0]) - std::log1p(std::exp(-std::fabs(w[0])));
            }
        }
        near(L.beside, first.beside, 0);
        shares(L.five, first.five), shares(L.three, first.three), shares(L.part, first.part);
        for (int k : {0, 1}) shares(L.alike[k], first.alike[k]);
        array<double, 256> both_;
        for (int k = 0; k < 256; ++k) both_[k] = first.five[k / 16] * first.three[k % 16] * first.pair[k];
        shares(L.pair, both_);
        for (int k : {1, 2})
            all += MANY * (first.odd[k] * std::log(L.odd[k]) + (1 - first.odd[k]) * std::log(1 - L.odd[k]));
        all += MANY * L.chance.log_(usual[1]);
        return all;
    }
    Likeness mainly;
    Likeness::Both both;  // the sites of real introns
    array<double, Likeness::LENGTHS> length{};
    double lengths = 0;  // of so many introns
    array<double, Likeness::ALIKE> alike{};
    array<double, Likeness::ALIKE> repeats{};  // how much more often a mistake with none beside has ends so alike
    array<double, Kinds::N> usual[2];  // reads by kind before an intron is seen: at a real one, and at a wrong place by chance
    array<double, Kinds::N> seen{};    // reads of the main introns by kind
    Kinds clean;  // the law of the former, but for a share of the main introns whose reads look like the latter
    double unlike = Laws::ODD;
    Kinds noise;  // the law for mistakes, as learned in the end
    array<double, Lasting::N> bases{};  // covered ones, by how many molecules lie there
    array<double, 3> doubt{1, 1, 1};  // shares of all molecules, by the doubt of their place
    bool genome = false;
    double once[3] = {};  // number of real introns that are seen once and have no stronger one beside

    static int bin(int d) { return d <= 6 ? d - 1 : std::min(BINS - 1, 6 + (int)(4 * std::log2(d / 6.0) / 3)); }
    template <class Fn>
    static void introns(const Molecules& M, size_t i, Fn fn) {
        for (u32 b = M.first[i]; b + 1 < M.first[i + 1]; ++b)
            if (b + 1 != M.first[i] + M.cut[i]) fn(b);
    }
    struct Seen {  // reads of one kind at an intron
        int left, right, kind;
        u32 n, moved;  // so many; and of these the annotation put so many there
        bool operator<(const Seen& o) const { return std::tie(left, right, kind) < std::tie(o.left, o.right, o.kind); }
    };
    static void together(vector<Seen>& v) {
        std::sort(v.begin(), v.end());
        size_t w = 0;
        for (auto& x : v)
            if (w && !(v[w - 1] < x))
                v[w - 1].n += x.n, v[w - 1].moved += x.moved;
            else
                v[w++] = x;
        v.resize(w), v.shrink_to_fit();
    }
    // the introns of molecules, by strand, with their reads
    static void count(const Molecules& M, vector<Seen>* v) {
        for (size_t i = 0; i < M.size(); ++i)
            if (M.strand(i) < 2)
                introns(M, i, [&](u32 b) {
                    const u8 r = M.right[b];
                    if (r == Molecules::MUTE) return;
                    const bool told = r != Molecules::UNTOLD, moved = told && r & Molecules::MOVED;
                    v[M.strand(i)].push_back({M.block[b].second, M.block[b + 1].first,
                                              told ? r % Molecules::MOVED - 1 + M.doubt(i) * Kinds::ONE : -1, M.copies[i],
                                              moved ? M.copies[i] : 0});
                });
        for (int s : {0, 1}) together(v[s]);
    }
    static Table table(vector<vector<Seen>>& part) {  // of all pieces
        vector<Seen> v;
        for (auto& p : part) v.insert(v.end(), p.begin(), p.end()), vector<Seen>().swap(p);
        together(v);
        Table T;
        size_t many = 0;
        for (size_t i = 0; i < v.size(); ++i) many += !i || v[i].left != v[i - 1].left || v[i].right != v[i - 1].right;
        T.reserve(many);
        for (size_t i = 0; i < v.size();) {
            Junction x;
            x.left = v[i].left, x.right = v[i].right;
            array<u32, Kinds::N> n{};
            for (; i < v.size() && v[i].left == x.left && v[i].right == x.right; ++i) {
                x.all += v[i].n, x.moved += v[i].moved;
                if (v[i].kind >= 0) n[v[i].kind] += v[i].n, x.told = true;
            }
            x.kinds = Kinds::bins(n);
            T.push_back(x);
        }
        return T;
    }
    // Each of them with a stronger one beside it
    static void relate(Table& T, int strand) {
        const int n = T.size();
        vector<double> near(n, 0), off(n, 0);  // the reads of these divided by the distance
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
                if (w > off[i] || (w == off[i] && before(j, x.far))) off[i] = w, x.far = j;
            } else if (w > near[i] || (w == near[i] && before(j, x.parent))) {
                near[i] = w, x.parent = j, x.group = group;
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
    }
    // How many molecules cover certain places
    struct Cover {
        vector<int> at;
        vector<double> n;  // changes from one place to the next, until all are counted
        void ask(int x) { at.push_back(x); }
        void prepare() {
            std::sort(at.begin(), at.end()), at.erase(std::unique(at.begin(), at.end()), at.end());
            n.assign(at.size() + 1, 0);
        }
        void add(vector<double>& to, size_t& near, int from, int end, double w) const {  // up to the place before the end
            const size_t a = below(at, from, near);
            size_t b = a;
            while (b < at.size() && at[b] < end) ++b;
            to[a] += w, to[b] -= w;
        }
        void sum() {
            for (size_t i = 1; i < n.size(); ++i) n[i] += n[i - 1];
        }
        double operator()(int x) const { return n[std::lower_bound(at.begin(), at.end(), x) - at.begin()]; }
    };
    // How many molecules there are at every intron or beside it, and the introns that most of them use where they lie
    void surround(const Sample& S, vector<Table>& T, int threads) const {
        static constexpr int SURE = 6;  // a molecule reads on at a site if it covers so many bases on both sides of it
        const int n = S.read.size();
        vector<array<Cover, 2>> C(2 * n);  // all that may be of this strand; and those that read on
        auto lone = [&](const Junction& x) {
            return x.parent < 0 && x.far < 0 && (x.all == 1 || genome);
        };
        auto top = [&](const Junction& x) {
            return genome && x.top5 < 0 && x.top3 < 0 && x.all >= DEEP;
        };
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int t = 0; t < 2 * n; ++t) {
            for (auto& x : T[t]) {
                if (lone(x)) C[t][0].ask(x.left - 1), C[t][0].ask(x.right);
                if (top(x)) C[t][1].ask(x.left), C[t][1].ask(x.right);
            }
            for (auto& c : C[t]) c.prepare();
        }
        pieces(S, threads, [&](int c, const Molecules& M) {
            for (int s : {0, 1})
                for (int k : {0, 1}) {
                    Cover& cover = C[2 * c + s][k];
                    if (cover.at.empty()) continue;
                    vector<double> to(cover.n.size(), 0);
                    size_t near = 0;
                    for (size_t i = 0; i < M.size(); ++i) {
                        if (M.strand(i) == 1 - s) continue;
                        for (u32 b = M.first[i]; b < M.first[i + 1]; ++b) {
                            const Block& x = M.block[b];
                            if (!k)
                                cover.add(to, near, x.first, x.second, M.copies[i]);
                            else if (x.second - x.first >= 2 * SURE)
                                cover.add(to, near, x.first + SURE, x.second - SURE + 1, M.copies[i]);
                        }
                    }
#pragma omp critical(cover)
                    for (size_t i = 0; i < to.size(); ++i) cover.n[i] += to[i];
                }
        });
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int t = 0; t < 2 * n; ++t) {
            for (auto& c : C[t]) c.sum();
            for (auto& x : T[t]) {
                const float u = std::log(x.all);
                x.v = u;
                if (x.parent >= 0)
                    x.over = T[t][x.parent].all, x.v -= std::log(x.over);
                else if (x.far >= 0)
                    x.v -= std::log(T[t][x.far].all);
                else if (lone(x))
                    for (int q : {x.left - 1, x.right})  // others than its own
                        x.v = std::min<double>(x.v, u - std::log(std::max(1.0, C[t][0](q) - x.all)));
                if (top(x)) x.main = x.all >= std::min(C[t][1](x.left), C[t][1](x.right));
            }
        }
    }
    template <class Fn>
    static void pieces(const Sample& S, int threads, Fn fn) {  // the molecules of a chromosome, piece by piece
        vector<pair<int, int>> job;
        for (int c = 0; c < (int)S.read.size(); ++c)
            for (int k = 0; k < (int)S.read[c].size(); ++k) job.push_back({c, k});
        each_of(job.size(), threads, [&](size_t j) {
            Molecules M;
            S.read[job[j].first][job[j].second].open(M);
            fn(job[j].first, M);
        });
    }
    struct All {  // the molecules of a chromosome, by position
        const vector<Coded>& part;
        template <class Fn>
        void each(Fn fn) {
            for (auto& x : part) {
                Molecules M;
                x.open(M);
                for (size_t i = 0; i < M.size(); ++i) fn((const Molecules&)M, i);
            }
        }
    };
    // Bases by how many molecules cover them; those that enough of them cover to show a main intron lie in `deep`. Returns
    // the number of the latter
    double covered(const Sample& S, int threads, vector<vector<Block>>& deep) {
        vector<array<double, Lasting::N>> n(threads);
        for (auto& x : n) x.fill(0);
        deep.assign(S.read.size(), {});
        each_of(S.read.size(), threads, [&](size_t c) {
            All all{S.read[c]};
            auto& mine = n[omp_get_thread_num()];
            i64 depth = 0;
            int since = 0;
            Sweep::over(
                all,
                [](Sweep& W, const Molecules& M, size_t i) {
                    for (int k = 0; k < M.blocks(i); ++k) W.add(M[i][k].first, M[i][k].second, M.copies[i]);
                },
                [&](int x, int in, int out) {
                    if (depth) mine[Lasting::level(depth)] += x - since;
                    if (depth >= DEEP && x > since) {
                        if (deep[c].empty() || deep[c].back().second < since) deep[c].push_back({since, x});
                        deep[c].back().second = x;
                    }
                    depth += in - out, since = x;
                });
        });
        for (auto& x : n)
            for (int k = 0; k < Lasting::N; ++k) bases[k] += x[k];
        return std::accumulate(bases.begin() + Lasting::level(DEEP), bases.end(), 0.0);
    }
    // Real introns by the right bases of their reads, as the main ones have them. A few of these can have a wrong base
    // next to them in every read, where the sample differs from the genome
    void reads(const vector<Table>& T) {
        vector<const Junction*> X;
        for (auto& t : T)
            for (auto& x : t)
                if (x.main && x.told) X.push_back(&x);
        std::sort(X.begin(), X.end(), [](const Junction* a, const Junction* b) { return a->key < b->key; });
        Kinds other;
        clean.a = usual[0], other.a = usual[1];
        other.prepare();
        for (int round = 0; round < 100; ++round) {
            clean.prepare();
            Kinds::Sums sum{};
            double odd = 1, all = 1 / Laws::ODD;
            for (const Junction* x : X) {
                const auto& kinds = x->kinds;
                const double f = 1 / (1 + (1 - unlike) / unlike * std::exp(clean.log_(kinds) - other.log_(kinds)));
                odd += f, ++all;
                for (int k = 0; k <= Kinds::N; ++k) sum[k][kinds[k]] += 1 - f;
            }
            const double before = unlike;
            unlike = odd / all;
            clean.fit(sum, usual[0], 1 / Laws::ODD);
            if (std::fabs(std::log(unlike / before)) < 1e-3) break;
        }
        LOG("the reads of %.2f%% of the main introns look like those of mistakes", 100 * unlike);
    }
    // Covered pieces that main introns join make up a gene. Which introns are of genes with sites of their own?
    void foreign(vector<Table>& T, const vector<Junction*>& M, const vector<vector<Block>>& deep,
                 const vector<Likeness::Both::Main>& like, vector<double>& real, bool all) {
        vector<int> first{0}, up;
        for (auto& d : deep) first.push_back(first.back() + d.size());
        up.resize(first.back());
        std::iota(up.begin(), up.end(), 0);
        auto root = [&](int x) {
            while (up[x] != x) x = up[x] = up[up[x]];
            return x;
        };
        auto piece = [&](int c, int x) {  // that covers this base
            auto& d = deep[c];
            const auto it = std::upper_bound(d.begin(), d.end(), Block(x, INT32_MAX));
            return it != d.begin() && std::prev(it)->second > x ? first[c] + int(it - d.begin()) - 1 : -1;
        };
        auto gene = [&](int c, const Junction& x, int side) {
            const int p = piece(c, side ? x.right : x.left - 1);
            return p < 0 ? -1 : root(p);
        };
        for (int t = 0; t < (int)T.size(); ++t)
            for (auto& x : T[t])
                if (x.main)
                    if (const int a = gene(t / 2, x, 0), b = gene(t / 2, x, 1); a >= 0 && b >= 0)
                        up[std::max(a, b)] = std::min(a, b);
        vector<u8> own(up.size(), all);
        if (!all) {
            std::unordered_map<const Junction*, int> of;
            for (int t = 0; t < (int)T.size(); ++t)
                for (auto& x : T[t])
                    if (x.main) of[&x] = gene(t / 2, x, 0);
            vector<int> g;
            for (auto* x : M) g.push_back(of[x]);
            const auto n = both.foreign(like, g, own, real);
            LOG("%zu of %zu genes have splice sites of their own", n[0], n[1]);
        }
        for (int t = 0; t < (int)T.size(); ++t)
            for (auto& x : T[t])
                for (int side : {0, 1})
                    if (const int g = gene(t / 2, x, side); g >= 0 && own[g]) x.own = true;
    }
    void look(const Sample& S, vector<Table>& T, int threads) {
        size_t known = 0, mains = 0;
        each_of(T.size(), threads, [&](size_t t) {
            for (auto& x : T[t]) {
                x.known = Likeness::read(S.G, t / 2, x.left, x.right, t % 2, x.sites);
                if (x.known) x.alike = Likeness::alike(S.G, t / 2, x.left, x.right);
                x.guided = S.guide.shows(t / 2, t % 2, Block(x.left, x.right));
            }
        });
        for (auto& t : T)
            for (auto& x : t) known += x.known;
        array<double, Likeness::AHEAD + 1> usually{};
        array<array<double, 4>, 4> next;  // how often a base follows another one in the middle of introns
        for (auto& x : next) x.fill(1);
        for (int t = 0; t < (int)T.size(); ++t)
            for (auto& x : T[t]) {
                const int to = (x.right - x.left) / 2;
                auto base = [&](int i) {  // so far behind its 5' site
                    const int b = S.G.base(t / 2, t % 2 ? x.right - 1 - i : x.left + i);
                    return b < 4 && t % 2 ? 3 - b : b;
                };
                const int a = base(to), b = base(to + 1);
                if (a < 4 && b < 4) ++next[a][b];
                if (x.main && x.known) ++mains, ++usually[x.alike];
                x.alike = Likeness::level(x.alike);
            }
        alike = Likeness::by_chance(usually, next);
        double tail[Likeness::ALIKE + 1] = {};
        for (int s = Likeness::ALIKE; s--;) tail[s] = tail[s + 1] + alike[s];
        vector<Likeness> part(threads);
        each_of(T.size(), threads, [&](size_t t) {
            for (auto& x : T[t]) {
                x.main = x.main && x.known && mains * tail[x.alike] >= 0.5;  // chance does not make one so alike
                if (x.known) part[omp_get_thread_num()].interior(S.G, t / 2, x.left, x.right, t % 2, x.main);
            }
        });
        for (auto& p : part) mainly.add(p);
        vector<Junction*> M;
        for (auto& t : T)
            for (auto& x : t)
                if (x.main) M.push_back(&x);
        std::sort(M.begin(), M.end(), [](const Junction* a, const Junction* b) { return a->key < b->key; });
        // They teach what real sites look like here, each as far as it is real itself; those with the same bases are
        // copies of one
        vector<Likeness::Both::Main> like;
        vector<int> same;  // the group of copies of each
        vector<double> group;
        {
            std::map<u64, pair<int, int>> copies;
            for (auto* x : M) ++copies.insert({x->sites.bases, {0, (int)copies.size()}}).first->second.first;
            for (auto* x : M) {
                const auto& c = copies[x->sites.bases];
                like.push_back({0, 0, 1.0 / c.first, Likeness::di5(x->sites), Likeness::di3(x->sites)});
                same.push_back(c.second);
            }
            group.resize(copies.size());
        }
        vector<double> real(M.size(), 0);
        double places = 0;
        for (auto* x : M) places += std::log(x->right - x->left) / M.size();
        both.expect(mainly.anywhere());
        mainly.expect(places), mainly.weigh();
        for (size_t i = 0; i < M.size(); ++i) like[i].like5 = mainly.five_(M[i]->sites, 0), like[i].like3 = mainly.three_(M[i]->sites, 0);
        vector<vector<Block>> deep;
        both.count(like, covered(S, threads, deep));
        for (int round = 0; round < 1000; ++round) {
            mainly.expect(places);
            for (size_t i = 0; i < M.size(); ++i) mainly.add(M[i]->sites, both.show * like[i].weight * real[i]);
            mainly.weigh();
            std::fill(group.begin(), group.end(), 0);
            for (size_t i = 0; i < M.size(); ++i) group[same[i]] += both.show * like[i].weight * real[i];
#pragma omp parallel for schedule(static) num_threads(threads)
            for (size_t i = 0; i < M.size(); ++i) {
                const double w = group[same[i]];
                like[i].like5 = mainly.five_(M[i]->sites, w), like[i].like3 = mainly.three_(M[i]->sites, w);
            }
            if (both.round(like, real) < 1e-3) break;
        }
        const bool strange = !M.empty() && both.strange(like, real);
        foreign(T, M, deep, like, real, strange);
        for (auto& x : like) x.weight *= both.show;
        both.learn(like, real);
        std::fill(group.begin(), group.end(), 0);
        for (size_t i = 0; i < M.size(); ++i) group[same[i]] += like[i].weight * real[i];
        for (size_t i = 0; i < M.size(); ++i) {
            Junction& x = *M[i];
            const double w = like[i].weight * real[i];
            x.taught = group[same[i]];
            x.like5 = like[i].like5, x.like3 = like[i].like3, x.main = real[i] >= 0.5;
            mainly.n += real[i], mainly.length[Likeness::bin(x.right - x.left)] += w;
            for (int k = 0; k < Kinds::N; ++k) seen[k] += w * Kinds::value(x.kinds[k]);
        }
        length = mainly.length;
        for (double& x : length) x += 1 / Laws::ODD / Likeness::LENGTHS, lengths += x;
        length = Likeness::smooth(length);
        // Before one is seen their places are in doubt as often as those of all molecules, and they have as many right
        // bases on both sides as the sample's rate of wrong ones, or chance, makes likely
        const double right[2] = {(1 - S.wrong) * (1 - S.wrong), 1.0 / 16};
        for (int k = 0; k < Kinds::N; ++k) {
            const int n = k % Kinds::ONE;
            for (int t : {0, 1})
                usual[t][k] = doubt[k / Kinds::ONE] * std::pow(right[t], n) * (n < Reads::RIGHT ? 1 - right[t] : 1);
        }
        reads(T);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (size_t t = 0; t < T.size(); ++t)
            for (auto& x : T[t])
                if (x.known && !x.main) x.like5 = mainly.five_(x.sites, 0), x.like3 = mainly.three_(x.sites, 0);
        LOG("%zu introns lie on the genome; %zu of them seem to be the main ones where they lie, and %.0f are; there could be "
            "%.1f gaps among them, so they teach with a weight of %.3f. Unlike the usual ones are %.2f%% of their 5' sites and "
            "%.2f%% of their 3' sites%s",
            known, M.size(), mainly.n, both.gaps, both.show, 100 * both.odd[0], 100 * both.odd[1],
            strange ? ": those of the whole sample are" : "");
    }
    // What does not change while the laws are learned, close together in memory
    struct Case {
        Junction* x;
        float u, v, clean;       // log likelihood of its reads, if it is real
        float ends, at5, at3, far;  // the same for its pairs of bases and how alike its ends are, its sites, its length
        float two5, two3;           // of the sites: their pairs of bases
        float doubt5, doubt3, stretch, astray;  // how much its sites and its length count, see Junction
        float odds = 0;                         // log odds that it is real
        int pair;
        u8 five, three, length, alike;
        bool known, told, once, own;
        Kinds::Counts kinds;
    };
    // What speaks for a real intron in its reads, its sites and its length
    Case weigh(Junction& x) const {
        Case c{};
        c.kinds = x.kinds;
        c.x = &x, c.u = std::log(x.all), c.v = x.v, c.clean = clean.log_(c.kinds);
        c.known = x.known, c.told = x.told, c.once = x.all == 1, c.own = x.own;
        doubts(c);
        if (!c.known) return c;
        c.five = Likeness::di5(x.sites), c.three = Likeness::di3(x.sites), c.length = Likeness::bin(x.right - x.left),
        c.alike = x.alike;
        const double own = x.taught * Likeness::kernel(0),
                     size = std::max(1e-3 * length[c.length], length[c.length] - own / lengths) * lengths / (lengths - own);
        const double five = std::log(both.five[c.five]), three = std::log(both.three[c.three]);
        c.ends = both.pairs(c.five, c.three, x.taught) - five - three + std::log(alike[x.alike]);
        c.at5 = std::log(both.usual(0, x.like5)), c.at3 = std::log(both.usual(1, x.like3));
        c.two5 = five, c.two3 = three;
        c.far = std::log(size);
        return c;
    }
    static void doubts(Case& c) {
        const Junction& x = *c.x;
        c.doubt5 = x.doubt5, c.doubt3 = x.doubt3, c.astray = x.astray;
        c.stretch = x.parent < 0 ? std::max(x.doubt5, x.doubt3) : 0;
    }
    struct Numbers {                // of reads that occur, as u and v
        double u, v;
        double real = 0, wrong = 0;  // how many introns with these are real, and mistakes
        double share = 0;            // how likely such an intron is real
    };
    struct Group {
        bool lone = false;          // none is beside
        vector<Case> c;             // those with the same numbers of reads one after the other
        vector<Numbers> alone;      // these numbers, if none is beside
        vector<Beside::Pair> pair;  // and if one is
        vector<int> at;             // where the latter are among those of all groups
    };
    struct Sums {
        double all = 0;  // log likelihood
        Kinds::Sums chance{};
        double odd = 0, n = 0;                      // mistakes whose reads look like those of real introns, and all
        array<double, 16> five{}, three{};          // mistakes: the pairs of bases at their own sites,
        array<double, 256> pair{};                  // and both of them
        array<double, Likeness::LENGTHS> length{};  // and the lengths, if none is beside
        array<double, Likeness::ALIKE> alike[2]{};  // how alike their ends are
        double seen[3] = {}, free[3] = {};          // of those with none beside and one read: how many are real
        void operator+=(const Sums& o) {
            auto add = [](auto& x, const auto& y) {
                for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
            };
            all += o.all, odd += o.odd, n += o.n;
            for (int k = 0; k <= Kinds::N; ++k) add(chance[k], o.chance[k]);
            add(five, o.five), add(three, o.three), add(pair, o.pair), add(length, o.length);
            for (int k : {0, 1}) add(alike[k], o.alike[k]);
            for (int k : {0, 1, 2}) seen[k] += o.seen[k], free[k] += o.free[k];
        }
    };
    struct Logs {  // of the laws for mistakes
        array<double, 16> five, three;
        array<double, 256> pair;
        array<double, Likeness::LENGTHS> length;
        array<double, Likeness::ALIKE> alike[2];
        explicit Logs(const Laws& L) {
            auto all = [](auto& x, const auto& y) {
                for (size_t i = 0; i < x.size(); ++i) x[i] = std::log(y[i]);
            };
            all(five, L.five), all(three, L.three), all(pair, L.pair), all(length, L.length);
            for (int k : {0, 1}) all(alike[k], L.alike[k]);
        }
    };
    static double likely(const array<double, 3>& w, double u, double v) {
        return 1 / (1 + std::exp(-w[0] - w[1] * u - w[2] * v));
    }
    // How likely each intron is real, by these laws
    static void judge(Group& G, size_t from, size_t to, const Laws& L, const Logs& l, int g, Sums& S, double* found) {
        const bool lone = G.lone;
        const auto& none = L.w[3 * BINS];
        const int first = G.c[from].pair;  // found: from this one on
        for (size_t i = from; i < to; ++i) {
            Case& x = G.c[i];
            const double noise = L.chance.log_(x.kinds), top = std::max((double)x.clean, noise), s = std::exp(x.clean - top),
                         t = std::exp(noise - top), r = (1 - L.odd[0]) * s + L.odd[0] * t,
                         m = (1 - L.odd[1 + lone]) * t + L.odd[1 + lone] * s;
            double p = lone ? G.alone[x.pair].share : G.pair[x.pair].share;
            // Beside a mistake it is real only if it would also be without that one: both can come from the same true
            // intron
            if (x.astray) p *= 1 - x.astray * (1 - likely(none, x.u, x.v));
            const double two = std::min(x.doubt5, x.doubt3);  // are both sites its own?
            const double wrong = x.known ? x.doubt5 * l.five[x.five] + x.doubt3 * l.three[x.three] +
                                               two * l.pair[x.five * 16 + x.three] + x.stretch * l.length[x.length] +
                                               l.alike[lone][x.alike]
                                         : 0,
                         right = x.ends + x.doubt5 * (x.two5 + (x.own ? 0 : x.at5)) +
                                 x.doubt3 * (x.two3 + (x.own ? 0 : x.at3)) + x.stretch * x.far,
                         A = p * r * std::exp(std::min(300.0, right - wrong)), B = (1 - p) * m, all = A + B, y = A / all,
                         w = B / all;
            x.odds = std::min(300.0, std::max(-300.0, std::log(p) - std::log(1 - p) + std::log(r) - std::log(m) + right - wrong));
            S.all += std::log(all) + top + wrong;
            if (!lone) S.all += G.pair[x.pair].all;
            found[2 * (x.pair - first)] += y, found[2 * (x.pair - first) + 1] += w;
            if (x.told) {
                const double f = y * L.odd[0] * t / r, h = w * L.odd[1 + lone] * s / m;
                for (int k = 0; k <= Kinds::N; ++k) S.chance[k][x.kinds[k]] += w - h + f;
                S.odd += h, S.n += w;
            }
            if (x.known)
                S.five[x.five] += w * x.doubt5, S.three[x.three] += w * x.doubt3,
                    S.pair[x.five * 16 + x.three] += w * two, S.length[x.length] += w * x.stretch,
                    S.alike[lone][x.alike] += w;
            if (lone && x.once) S.seen[g - 3 * BINS] += p, S.free[g - 3 * BINS] += p * (1 - p);
        }
    }
    struct Groups {
        vector<Group> g = vector<Group>(GROUPS);
        vector<Beside::Pair> any;  // numbers of reads that occur in any of those with a stronger one beside
        // the introns of each group in an order that does not depend on that of the chromosomes
        void sort() {
            typedef std::pair<int, int> Two;
            auto two = [](const Case& c) {
                return Two(Kinds::bin(c.x->all), Kinds::bin(c.x->over));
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
            vector<vector<Two>> v(GROUPS);
            vector<Two> all;
            for (int k = 0; k < GROUPS; ++k) {
                Group& G = g[k];
                G.lone = k >= 3 * BINS;
                if (!G.lone) {
                    for (auto& c : G.c) v[k].push_back(two(c));
                    unique(v[k]);
                    for (auto& c : G.c) c.pair = find(v[k], two(c));
                    G.pair = numbers(v[k]);
                    all.insert(all.end(), v[k].begin(), v[k].end());
                }
                std::sort(G.c.begin(), G.c.end(), [&](const Case& a, const Case& b) {
                    return G.lone ? std::tie(a.u, a.v, a.x->key) < std::tie(b.u, b.v, b.x->key)
                                  : std::tie(a.pair, a.x->key) < std::tie(b.pair, b.x->key);
                });
                for (auto& c : G.c) {
                    if (!G.lone) break;
                    if (G.alone.empty() || G.alone.back().u != c.u || G.alone.back().v != c.v) G.alone.push_back({c.u, c.v});
                    c.pair = G.alone.size() - 1;
                }
            }
            unique(all);
            any = numbers(all);
            for (int k = 0; k < 3 * BINS; ++k)
                for (auto& t : v[k]) g[k].at.push_back(find(all, t));
        }
    };
    double step(Groups& G, Laws& L, int threads) const {
        static constexpr size_t SIZE = 1 << 14;
        L.chance.prepare();
        const Logs logs(L);
        struct Job {
            int group;
            size_t from, to;
            Sums s;
            vector<double> found;  // by numbers of reads: real ones, and mistakes
        };
        vector<Job> job;
        for (int g = 0; g < GROUPS; ++g)
            for (size_t i = 0; i < G.g[g].c.size(); i += SIZE)
                job.push_back({g, i, std::min(i + SIZE, G.g[g].c.size()), {}, {}});
#pragma omp parallel num_threads(threads)
        {
#pragma omp for schedule(dynamic, 1)
            for (int g = 0; g < GROUPS; ++g) {
                Beside::odds(G.g[g].pair, L.w[g]);
                for (auto& x : G.g[g].alone) x.share = likely(L.w[g], x.u, x.v), x.real = x.wrong = 0;
            }
#pragma omp for schedule(dynamic, 1)
            for (size_t j = 0; j < job.size(); ++j) {
                Job& x = job[j];
                Group& g = G.g[x.group];
                x.found.assign(2 * (g.c[x.to - 1].pair - g.c[x.from].pair + 1), 0);
                judge(g, x.from, x.to, L, logs, x.group, x.s, x.found.data());
            }
        }
        const Laws first = before();
        Sums a;
        for (int k = 0; k < 16; ++k) a.five[k] = first.five[k] / Laws::ODD, a.three[k] = first.three[k] / Laws::ODD;
        for (int l : {0, 1})
            for (int k = 0; k < Likeness::ALIKE; ++k) a.alike[l][k] = first.alike[l][k] / Laws::ODD;
        for (auto& p : G.any) p.real = p.wrong = 0;
        for (auto& j : job) {
            a += j.s;
            Group& g = G.g[j.group];
            for (size_t i = 0, k = g.c[j.from].pair; 2 * i < j.found.size(); ++i, ++k) {
                const double real = j.found[2 * i], wrong = j.found[2 * i + 1];
                if (g.lone) {
                    g.alone[k].real += real, g.alone[k].wrong += wrong;
                } else {
                    g.pair[k].real += real, g.pair[k].wrong += wrong;
                    G.any[g.at[k]].real += real, G.any[g.at[k]].wrong += wrong;
                }
            }
        }
        Laws M = L;
        for (int k : {0, 1, 2}) {
            auto& W = M.w[3 * BINS + k];
            const double w = W[0];
            const auto& x = G.g[3 * BINS + k].alone;
            regress(
                x.size(),
                [&](size_t i) {
                    const double all = x[i].real + x[i].wrong;
                    return Point{x[i].u, x[i].v, x[i].real / all, all};
                },
                Laws::USUAL, W, threads);
            if (!genome) W[0] = w + std::min(1.0, std::max(-1.0, (once[k] - a.seen[k]) / (a.free[k] + 1e-9)));
        }
        Beside::fit(G.any, first.beside, M.beside, threads);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int g = 0; g < 3 * BINS; ++g) Beside::fit(G.g[g].pair, M.beside, M.w[g], 1);
        if (genome) M.chance.fit(a.chance, usual[1], 1 / Laws::ODD);
        for (int k : {1, 2}) M.odd[k] = (first.odd[k] / Laws::ODD + a.odd) / (1 / Laws::ODD + a.n);
        M.five = a.five, M.three = a.three;
        std::copy(a.alike, a.alike + 2, M.alike);
        M.part = Likeness::parts(L.part, L.length, a.length, 1 / Laws::ODD);
        bound(M);
        const double pairs = std::accumulate(a.pair.begin(), a.pair.end(), 0.0);
        for (int k = 0; k < 256; ++k) {
            const double by_chance = first.five[k / 16] * first.three[k % 16] / Laws::ODD;
            M.pair[k] = (a.pair[k] + by_chance * first.pair[k]) / (pairs * M.five[k / 16] * M.three[k % 16] + by_chance);
        }
        L = M;
        return a.all;
    }
    // Learns the laws and how likely every intron is real; order: those with more reads first. How many rounds did it take?
    int settle(vector<Table>& T, const vector<vector<int>>& order, int threads) {
        Groups G;
        // Where the sequence says nothing, only introns seen once are in question, and the counts tell how many are
        // real.
        double seen[3][4] = {};  // introns with none beside that are seen once, twice, three times
        size_t many[GROUPS] = {};
        auto open = [&](const Junction& x) {
            return x.parent >= 0 || (genome ? x.top5 < 0 || x.top3 < 0 : x.all == 1);
        };
        for (auto& t : T)
            for (auto& x : t) {
                const int k = (x.top5 >= 0) + (x.top3 >= 0);
                if (x.parent < 0) x.group += k;
                x.doubt5 = x.top5 < 0, x.doubt3 = x.top3 < 0;
                many[x.group] += open(x);
                if (x.parent < 0 && x.all < 4) ++seen[k][(int)x.all];
            }
        for (int g = 0; g < GROUPS; ++g) G.g[g].c.reserve(many[g]);
        for (auto& t : T)
            for (auto& x : t)
                if (open(x)) G.g[x.group].c.push_back(weigh(x));
        G.sort();
        const double fall = std::log((seen[0][2] + 1) / (seen[0][3] + 1)) / std::log(1.5);
        for (int k : {0, 1, 2}) once[k] = std::min(0.99 * seen[k][1], (seen[k][2] + 1) * std::pow(2, fall));
        auto each = [&](auto fn) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int g = 0; g < GROUPS; ++g)
                for (auto& c : G.g[g].c) fn(c);
        };
        // At first all stronger ones are taken for real, and mistakes look like all introns do: what is real must show it.
        // As many are real as make the sample likeliest
        Laws L = before(), all = L;
        clean.prepare();
        all.odd[0] = unlike, all.chance.a = usual[1];
        for (auto& w : all.w) w[0] = -99;
        each(doubts);
        step(G, all, threads);
        all.w = L.w, all.beside = L.beside;
        // How likely these laws make the sample, and are themselves; then they get better
        auto worth = [&](Laws& L) {
            const double l = genome ? before(L) : 0;
            return l + step(G, L, threads);
        };
        int rounds = 1;
        double most = -1e300;
        auto better = [&](double more) {  // than all before, by one unit of the logarithm at least
            Laws a = all;
            for (int k : {0, 1, 2}) a.w[3 * BINS + k][0] += more;
            const double l = worth(a), last = most;
            if (++rounds; l > most) most = l, L = a;
            return l > last + 1;
        };
        better(0);
        for (double more = better(-1) ? -2 : 1; better(more);) more *= 2;
        auto doubt = [&] {  // a site is real if a stronger intron that uses it is real; does this change for many?
            size_t changed = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+ : changed)
            for (int t = 0; t < (int)T.size(); ++t)
                for (int i : order[t]) {
                    auto& x = T[t][i];
                    auto wrong = [&](int j) {
                        return j < 0 ? 1.0 : 1 / (1 + std::exp((double)T[t][j].odds));
                    };
                    const double a = wrong(x.top5), b = wrong(x.top3), c = x.parent < 0 ? 0 : wrong(x.parent);
                    changed += ((a < 0.5) != (x.doubt5 < 0.5)) + ((b < 0.5) != (x.doubt3 < 0.5)) +
                               ((c < 0.5) != (x.astray < 0.5));
                    x.doubt5 = a, x.doubt3 = b, x.astray = c;
                    if (x.parent < 0 && x.top5 >= 0 && x.top3 >= 0) x.says(std::max(-300.0, std::log1p(-a) + std::log1p(-b) - std::log(a + b - a * b)));
                }
            return changed;
        };
        double before = -1e300;
        for (size_t changed = -1; rounds < 900;) {
            each(doubts);
            Laws a = L, b = L;
            const double la = worth(b);
            Laws c = b;
            step(G, c, threads);
            Laws d = ahead(a, b, c);
            const double ld = worth(d);
            rounds += 3;
            L = ld >= la ? d : c;
            each([](Case& c) { c.x->says(c.odds); });
            const size_t last = changed;
            if (genome) changed = doubt();
            if (std::abs(la - before) < 1 && changed >= last) break;
            before = la;
        }
        each(doubts);
        if (genome)
            for (int k = 0; k < Likeness::ALIKE; ++k) repeats[k] = alike[k] > 0 ? L.alike[1][k] / alike[k] : 1.0;
        noise = L.chance, noise.prepare();
        step(G, L, threads);
        each([](Case& c) { c.x->says(c.odds); });
        return rounds + 1;
    }
    // What is known about an intron, if an annotation teaches which ones are real
    struct Look {
        enum { ODDS, MANY, RATIO, PAIRS, SITE5, SITE3, ALIKE, GROUP, LENGTH, READS, RIGHT, NONE, ALL, SURE, DOUBT5, DOUBT3, ASTRAY, MAIN, N };
        typedef array<Short, N> Known;
    };
    Look::Known look(const Junction& x) const {
        Look::Known k;
        k.fill(0);
        k[Look::ODDS] = x.odds, k[Look::MANY] = std::log(x.all), k[Look::RATIO] = x.v;
        k[Look::GROUP] = x.group, k[Look::LENGTH] = std::log(x.right - x.left), k[Look::MAIN] = x.main;
        k[Look::DOUBT5] = x.doubt5, k[Look::DOUBT3] = x.doubt3, k[Look::ASTRAY] = x.astray;
        if (x.known)
            k[Look::PAIRS] = both.pairs(Likeness::di5(x.sites), Likeness::di3(x.sites), x.taught), k[Look::SITE5] = x.like5,
            k[Look::SITE3] = x.like3, k[Look::ALIKE] = x.alike;
        if (!x.told) return k;
        double all = 0, right = 0, none = 0, most = 0, sure = 0;  // of its reads, by the right bases beside it
        for (int i = 0; i < Kinds::N; ++i) {
            const double n = Kinds::value(x.kinds[i]);
            const int r = i % Kinds::ONE;
            all += n, right += n * r, none += n * !r, most += n * (r + 1 == Kinds::ONE), sure += n * (i < Kinds::ONE);
        }
        k[Look::READS] = clean.log_(x.kinds) - noise.log_(x.kinds);
        k[Look::RIGHT] = right / all, k[Look::NONE] = none / all, k[Look::ALL] = most / all, k[Look::SURE] = sure / all;
        return k;
    }
    // For each of these introns: does one with more reads overlap it?
    static vector<u8> weaker(const Table& t) {
        const int n = t.size();
        vector<int> left, right, by(n), from(n + 1), to(n + 1);  // the last two: how many begin, and end, there; Fenwick trees
        for (auto& x : t) left.push_back(x.left), right.push_back(x.right);
        std::sort(left.begin(), left.end()), std::sort(right.begin(), right.end());
        auto before = [](const vector<int>& v, int x) { return int(std::lower_bound(v.begin(), v.end(), x) - v.begin()); };
        auto add = [&](vector<int>& f, int i) {
            for (++i; i <= n; i += i & -i) ++f[i];
        };
        auto count = [](const vector<int>& f, int i) {  // of the first ones
            int s = 0;
            for (; i > 0; i -= i & -i) s += f[i];
            return s;
        };
        auto reads = [&](int i) { return t[i].all - t[i].moved; };  // without those that an annotation put there
        std::iota(by.begin(), by.end(), 0);
        std::sort(by.begin(), by.end(), [&](int a, int b) { return reads(a) > reads(b); });
        vector<u8> v(n);
        for (int a = 0, b = 0; a < n; a = b) {
            for (; b < n && reads(by[b]) == reads(by[a]); ++b) {
                auto& x = t[by[b]];
                v[by[b]] = count(from, before(left, x.right)) > count(to, before(right, x.left + 1));
            }
            for (int i = a; i < b; ++i) add(from, before(left, t[by[i]].left)), add(to, before(right, t[by[i]].right));
        }
        return v;
    }
    void taught(const Sample& S, vector<Table>& T, int threads) const {
        vector<Junction*> X;
        vector<Look::Known> x;
        vector<u8> parts;
        vector<Asked> asked;
        // An annotation that holds a gene has its main introns, and these overlap the others: so if none of it does, a weak one
        // is most often of a gene that it lacks, and a strong one can as well be of one that it holds
        vector<vector<u8>> less(T.size());
        each_of(T.size(), threads, [&](size_t t) { less[t] = weaker(T[t]); });
        for (int t = 0; t < (int)T.size(); ++t)
            for (size_t i = 0; i < T[t].size(); ++i) {
                Junction& j = T[t][i];
                X.push_back(&j), x.push_back(look(j));
                asked.push_back({j.guided, (u8)(S.guide.crossed(t / 2, t % 2, {j.left, j.right}) + 2 * less[t][i])});
                parts.push_back(part(S.chrom[t / 2], S.size[t / 2], j.left, j.right));
            }
        if (X.empty()) return;
        Held held;
        const vector<float> real = teach<Look::ODDS>(std::move(x), parts, asked, X.size(), held, threads);
        Sum before, after;
        for (size_t i = 0; i < X.size(); ++i) {
            if (!asked[i].known) before += X[i]->real, after += real[i];
            X[i]->blind = real[i], X[i]->real = asked[i].known ? held.after(real[i], asked[i]) : real[i];
        }
        LOG("the annotation holds %.2f%% of the real introns, and %.2f%% where others of it overlap them; of those that a stronger "
            "one overlaps %.2f%% and %.2f%%; of the mistakes %.4f as large shares; of those that it lacks %.0f are real, by what it "
            "teaches, and %.0f without it",
            100 * held.real({}), 100 * held.real({false, 1}), 100 * held.real({false, 2}), 100 * held.real({false, 3}),
            held.wrong({}) / held.real({}), (double)after, (double)before);
    }
    // Genes were copied without their introns, too. Where the genome lacks such a copy, reads of it, which are no reads of
    // a transcript, show the introns of the gene: in genomic DNA up to one for so many covered bases. It has as many reads as
    // these, or a multiple if there are more such copies: one in m * m * m has m times as many or more. Of the introns that
    // look real only those beyond this number must be so. The more reads they have, the more of them must: from the deepest
    // ones on there may be fewer and fewer for one such copy. Those do not count where an annotation put most of the reads.
    // And transcripts reach every depth up to that of the deepest one: where neither here nor deeper a single intron shows by
    // itself that it is real, none must be, whatever an annotation says
    static constexpr double COPY = 5e5;
    Lasting lasting(const vector<Table>& T) const {
        array<Sum, Lasting::N> real, none;  // and how likely, as a logarithm, it is that not a single one is real
        Sum all;
        for (auto& t : T)
            for (auto& x : t) {
                if (2 * x.moved >= x.all) continue;
                const int k = Lasting::level(x.all);
                real[k] += x.real, all += x.real, none[k] += std::log1p(-std::min(1 - 1e-6, (double)x.real));
            }
        array<double, Lasting::N> copy{};  // introns that come from copies, by the number of their reads
        for (int k = 1; k < Lasting::N; ++k)
            for (int j = 1; j <= k; ++j) {  // from places of this depth, if there are so many copies
                auto more = [&](int k) { return k < Lasting::N ? std::pow(std::min(1.0, Lasting::from(j) / Lasting::from(k)), 3) : 0; };
                copy[k] += bases[j] / COPY * (more(k) - more(k + 1));
            }
        // Before any is seen it is as likely that none of a group is of a transcript as that some are, and if some are, any
        // order of magnitude of their number is as likely as any other, up to that of all
        double orders = 0;
        for (int k = 1; k <= std::max(1L, std::lround(all)); ++k) orders += 1.0 / k;
        auto must = [&](double real, double copies) {
            if (!(real > 0) || !(copies > 0)) return real > 0 ? 1.0 : 0.0;
            const int n = std::max(1L, std::lround(real));  // one that can be of a transcript is weighed, too
            auto likely = [&](int k) { return k * std::log(copies) - log_gamma(k + 1.0); };  // so many are of copies
            const double top = likely(std::min(n, (int)copies));
            double some = 0, any = std::exp(likely(n) - top);
            for (int k = 0; k < n; ++k) {
                const double p = std::exp(likely(k) - top) / orders;
                some += p / n, any += p / (n - k);
            }
            return some / any;
        };
        Lasting L;
        double least = 0;
        const auto pool = falling(Lasting::N, [&](int k) { return pair<double, double>(copy[k], real[k]); });
        for (size_t i = 0; i < pool.size(); ++i) {
            least = std::max(least, must(pool[i].all, pool[i].n));
            std::fill(&L.share[pool[i].from], i + 1 < pool.size() ? &L.share[pool[i + 1].from] : L.share.end(), least);
        }
        double no = 0, most = 0;
        for (int k = Lasting::N - 1; k >= 0; --k) no += none[k], L.share[k] *= 1 - std::exp(no);
        for (float& x : L.share) x = most = std::max(most, (double)x);
        LOG("%.0f introns look real; up to %.0f of them can come from copies of genes: of those with 1, 10 and 100 molecules "
            "%.1f%%, %.1f%% and %.1f%% must be real",
            (double)all, std::accumulate(copy.begin(), copy.end(), 0.0), 100 * L(1), 100 * L(10), 100 * L(100));
        return L;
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
    // The numbers of each law. All but the first ones are shares, or above zero
    static vector<vector<double*>> numbers(Laws& L) {
        vector<vector<double*>> v;
        auto add = [&](auto& x) {
            v.emplace_back();
            for (double& t : x) v.back().push_back(&t);
        };
        for (auto& w : L.w) add(w);
        add(L.five), add(L.three), add(L.pair), add(L.alike[0]), add(L.alike[1]), add(L.part), add(L.odd), add(L.chance.a);
        return v;
    }
    // A step along the line of the last two, for each law by itself (squared extrapolation)
    static Laws ahead(Laws& a, Laws& b, Laws& c) {
        Laws L = c;
        const auto x = numbers(a), y = numbers(b), z = numbers(c), to = numbers(L);
        for (int k = 0; k < (int)x.size(); ++k) {
            auto at = [&](double t) { return k < GROUPS ? t : std::log(t); };
            double rr = 0, vv = 0;
            for (size_t i = 0; i < x[k].size(); ++i) {
                const double r = at(*y[k][i]) - at(*x[k][i]), v = at(*z[k][i]) - at(*y[k][i]) - r;
                rr += r * r, vv += v * v;
            }
            const double s = vv > 0 ? std::max(1.0, std::sqrt(rr / vv)) : 1;
            for (size_t i = 0; i < x[k].size(); ++i) {
                const double r = at(*y[k][i]) - at(*x[k][i]), v = at(*z[k][i]) - at(*y[k][i]) - r,
                             t = at(*x[k][i]) + 2 * s * r + s * s * v;
                *to[k][i] = k < GROUPS ? t : std::exp(std::max(-99.0, std::min(9.0, t)));
            }
        }
        Laws::norm(L.part);
        bound(L);
        return L;
    }

  public:
    void correct(Sample& S, int threads) {
        genome = !S.G.empty();
        const int n = S.read.size();
        for (auto& x : usual) x.fill(1.0 / Kinds::N);
        vector<Table> T(2 * n);
        {
            vector<vector<vector<Seen>>> part(2 * n);
            array<double, 3> many{1, 1, 1};
            pieces(S, threads, [&](int c, const Molecules& M) {
                vector<Seen> t[2];
                count(M, t);
                double m[3] = {};
                for (size_t i = 0; i < M.size(); ++i) m[M.doubt(i)] += M.copies[i];
#pragma omp critical(part)
                {
                    for (int s : {0, 1}) part[2 * c + s].push_back(std::move(t[s]));
                    for (int k : {0, 1, 2}) many[k] += m[k];
                }
            });
            doubt = many, Laws::norm(doubt);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int t = 0; t < 2 * n; ++t) T[t] = table(part[t]), relate(T[t], t % 2);
        }
        surround(S, T, threads);
        vector<vector<int>> order(2 * n);  // of the introns, those with more reads first
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int t = 0; t < 2 * n; ++t) {
            order[t].resize(T[t].size());
            std::iota(order[t].begin(), order[t].end(), 0);
            std::stable_sort(order[t].begin(), order[t].end(), [&](int a, int b) { return T[t][a].all > T[t][b].all; });
            u64 h = 0;
            for (char c : S.chrom[t / 2]) h = mix(h + (u8)c);
            for (auto& x : T[t]) {
                const Block b(x.left, x.right);
                x.key = mix(h + Molecules::content(&b, 1, 1, t % 2, S.size[t / 2]));
            }
        }
        if (genome) look(S, T, threads);
        const int rounds = settle(T, order, threads);
        if (genome) S.lasting = lasting(T);
        for (auto& t : T)
            for (auto& x : t) x.blind = x.real;
        if (!S.guide.empty()) taught(S, T, threads);
        for (auto& t : T)
            for (auto& x : t) x.lasting = S.lasting(x.all), x.real *= x.lasting, x.blind *= x.lasting;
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
        S.raw_introns = all, S.kept_introns = all - wrong;
        vector<vector<Trust>> fresh(2 * n);  // introns that only the ends of reads show
        if (genome) {
            tidy();
            vector<vector<Clues::Known>> known(2 * n);
            for (int t = 0; t < 2 * n; ++t) {
                known[t].reserve(T[t].size());
                for (auto& x : T[t]) known[t].push_back({x.left, x.right, x.to == -1 ? x.all : 0});
            }
            // of the reads of main introns so many have a wrong base among the first ones on both sides
            const double all = std::accumulate(seen.begin(), seen.end(), 1.0);
            double right = 0;
            for (int k = Kinds::ONE - 1; k < Kinds::N; k += Kinds::ONE) right += seen[k] + usual[0][k];
            const double wrong = 1 - std::pow(right / all, 0.5 / Reads::RIGHT);
            const Clues C(S, mainly, both, length, repeats, std::min(0.1, std::max(1e-3, wrong)), known, threads);
            for (int t = 0; t < 2 * n; ++t)
                for (auto& x : C.found[t]) {
                    const double some = S.lasting(x.ends), p = some * x.odds / (1 + x.odds);
                    if (p >= 0.5) fresh[t].push_back({x.left, x.right, (float)p, (float)x.ends, (float)p, false, (float)some});
                }
        }
        size_t onward = 0;
        vector<vector<array<int, 3>>> island(n);
        const bool owned = S.cells != nullptr;
        for (int c = 0; c < n; ++c) {
            vector<Trust> real[2];
            for (int s : {0, 1})
                for (auto& x : T[2 * c + s])
                    if (x.to == -1) real[s].push_back({x.left, x.right, (float)x.real, (float)x.all});
            for (int s : {0, 1}) real[s].insert(real[s].end(), fresh[2 * c + s].begin(), fresh[2 * c + s].end());
            std::unique_ptr<Onward> on;
            if (genome && S.G.size(c)) on.reset(new Onward(S.G, c, real));
            each_of(S.read[c].size(), threads, [&](size_t k) {
                Molecules M(owned), N(owned);
                S.read[c][k].open(M);
                size_t m = 0, d = 0, o = 0;
                correct(M, &T[2 * c], on.get(), N, m, d, o);
                S.read[c][k] = Coded(N);
                const auto v = islands(N);
#pragma omp critical(island)
                {
                    island[c].insert(island[c].end(), v.begin(), v.end());
                    moved += m, cuts += d, onward += o;
                }
            });
        }
        LOG("%zu introns, %zu of them mistakes (%d rounds); molecules corrected %zu "
            "times, divided %zu times; %zu go on beyond their alignment",
            all, wrong, rounds, moved, cuts, onward);
        gather(S.read, owned, threads);  // those that are alike now, once; and again by position
        divide(S, T, fresh, island, threads);
    }

  private:
    // The molecules with their introns where they belong, and divided where an intron is a mistake
    static void correct(const Molecules& M, const Table* T, const Onward* on, Molecules& N, size_t& moved, size_t& cuts,
                        size_t& onward) {
        vector<Block> b, longer;
        vector<int> to;  // the intron to which the one after each block moves; -1: it stays, -2: none
        for (size_t i = 0; i < M.size(); ++i) {
            const int n = M.blocks(i), cut = M.cut[i];
            b.assign(M[i], M[i] + n);
            auto put = [&](int from, int end) {  // some blocks of it; a part is no whole molecule
                Molecules::About x = M.about(i);
                x.cut = cut > from && cut < end ? cut - from : end - from, x.ends = 0;
                if (from || end < n) x.info &= ~8;
                N.part(M, i, &b[from], end - from, x);
            };
            int from = 0;
            int side = M.strand(i);
            if (side > 1 && n > 1 && on && M.ends[i]) {  // where it goes on may tell its strand, for its introns too
                int gap = cut;
                longer = b, on->extend(longer, gap, side, M.ends[i], M.tail.data() + M.at[i]);
            }
            if (side < 2 && n > 1) {
                const Table& t = T[side];
                to.assign(n, -1);
                for (int k = 0; k + 1 < n; ++k) {
                    if (k + 1 == cut) continue;
                    const Block v(b[k].second, b[k + 1].first);
                    const auto x = std::lower_bound(t.begin(), t.end(), v, [](const Junction& x, const Block& y) {
                        return std::tie(x.left, x.right) < std::tie(y.first, y.second);
                    });  // none that shows its strand by itself may have this one: then nothing speaks for it
                    to[k] = x != t.end() && Block(x->left, x->right) == v ? x->to : -2;
                }
                auto place = [&](int k) {
                    Block x = b[k];
                    if (k && to[k - 1] >= 0) x.first = t[to[k - 1]].right;
                    if (to[k] >= 0) x.second = t[to[k]].left;
                    return x;
                };
                for (bool again = true; again;) {  // an intron cannot move to where it leaves nothing of an exon
                    again = false;
                    vector<int> none;
                    for (int k = 0; k < n; ++k) {
                        const Block x = place(k);
                        if (x.first < x.second) continue;
                        if (k && to[k - 1] >= 0) none.push_back(k - 1);
                        if (to[k] >= 0) none.push_back(k);
                    }
                    for (int k : none) to[k] = -2, again = true;
                }
                vector<Block> fresh(n);
                for (int k = 0; k < n; ++k) fresh[k] = place(k), moved += to[k] >= 0;
                b.swap(fresh);
                for (int k = 1; k < n; ++k)
                    if (to[k - 1] == -2) put(from, k), from = k, ++cuts;
            }
            if (on && !from && M.ends[i]) {
                int strand = M.strand(i), gap = cut;
                longer = b;
                if (on->extend(longer, gap, strand, M.ends[i], &M.tail[M.at[i]])) {
                    Molecules::About x = M.about(i);
                    x.cut = gap, x.ends = 0, x.info = (x.info & ~3) | strand;
                    N.part(M, i, longer.data(), longer.size(), x);
                    onward += M.copies[i];
                    continue;
                }
            }
            put(from, n);
        }
    }
    // Pieces of the chromosomes that no molecule leaves
    static void divide(Sample& S, const vector<Table>& T, const vector<vector<Trust>>& fresh,
                       vector<vector<array<int, 3>>>& island, int threads) {
        const int n = S.read.size();
        struct Range {
            int from, to, segment;
        };
        vector<vector<Range>> range(n);
        vector<int> name(n);  // the chromosomes by name, so that their order in the file does not matter
        std::iota(name.begin(), name.end(), 0);
        std::sort(name.begin(), name.end(), [&](int a, int b) { return S.chrom[a] < S.chrom[b]; });
        for (int c : name) {
            int many = Molecules::SPLIT;
            for (auto& x : joined(island[c], Molecules::GAP)) {  // an exon may have a hole
                if (2 * many >= Molecules::SPLIT)
                    range[c].push_back({x[0], x[1], (int)S.segment.size()}), S.segment.emplace_back(), many = 0;
                Segment& g = S.segment.back();
                if (!g.different) g.chrom = c, g.from = x[0];
                g.to = x[1], g.different += x[2], many += x[2];
                range[c].back().to = x[1];
            }
        }
        struct Part {
            int segment, k;
            Coded code;
        };
        vector<Part> part, other;
        for (int c = 0; c < n; ++c) {
            each_of(S.read[c].size(), threads, [&](size_t k) {
                Coded& x = S.read[c][k];
                auto r = std::upper_bound(range[c].begin(), range[c].end(), x.from,
                                          [](int y, const Range& z) { return y < z.from; }) -
                         1;
                auto keep = [&](Coded&& code) {
                    Part p{r->segment, (int)k, std::move(code)};
#pragma omp critical(part)
                    part.push_back(std::move(p));
                };
                if (x.last < r->to) return keep(std::move(x));
                for (; r != range[c].end() && r->from <= x.last; ++r) {
                    Molecules M(S.cells != nullptr);
                    x.open(M, r->from, r->to - 1);
                    if (M.size()) keep(Coded(M));
                }
                x = Coded();
            });
            for (int s : {0, 1})
                for (auto& r : range[c]) {
                    const Table& t = T[2 * c + s];
                    for (auto x = std::lower_bound(t.begin(), t.end(), r.from,
                                                   [](const Junction& y, int z) { return y.left < z; });
                         x != t.end() && x->left < r.to; ++x)
                        if (x->to == -1)
                            S.segment[r.segment].trust[s].push_back(
                                {x->left, x->right, (float)x->real, (float)x->all, x->blind, x->own, x->lasting});
                    auto& v = S.segment[r.segment].trust[s];
                    for (auto& x : fresh[2 * c + s])
                        if (x.left >= r.from && x.left < r.to) v.push_back(x);
                    std::sort(v.begin(), v.end());
                }
        }
        // Other places of reads, corrected as well; elsewhere there is nothing. Which of them count once does not depend on
        // how many come at a time: they are alike before, and then begin at the same place
        gather(S.other, false, threads, [&](int c, int k, const Molecules& M) {
            Molecules N;
            size_t none = 0;
            correct(M.once(), &T[2 * c], nullptr, N, none, none, none);
            std::map<int, Molecules> in;
            for (size_t i = 0; i < N.size(); ++i) {
                const auto r = std::upper_bound(range[c].begin(), range[c].end(), N[i]->first,
                                                [](int y, const Range& z) { return y < z.from; });
                if (r == range[c].begin() || N[i]->first >= r[-1].to) continue;
                in[r[-1].segment].part(N, i, N[i], N.blocks(i), N.about(i), N.tails(i));
            }
            for (auto& x : in) {
                Part p{x.first, k, Coded(x.second, false)};
#pragma omp critical(part)
                other.push_back(std::move(p));
            }
        });
        vector<vector<Coded>>().swap(S.read), vector<vector<Coded>>().swap(S.other);
        for (auto* v : {&part, &other}) {
            std::sort(v->begin(), v->end(),
                      [](const Part& a, const Part& b) { return std::tie(a.segment, a.k) < std::tie(b.segment, b.k); });
            for (auto& p : *v) (v == &part ? S.segment[p.segment].part : S.segment[p.segment].other).push_back(std::move(p.code));
        }
    }
};

}  // namespace weft::rg
