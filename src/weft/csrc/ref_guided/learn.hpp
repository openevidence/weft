// Learns from the sample itself how likely a transcript is to be found again. Halves of the sample are examples: what
// is known about a transcript in one half, and whether the other half shows it too. Boosted trees on the evidence,
// started from the number of molecules that it gets; the number of trees is the one that predicts genes best that were
// held out.
#pragma once
#include <atomic>
#include "genes.hpp"

namespace weft::rg {

// The loops below take most of the time. They have no branches and call nothing, so that a compiler takes many numbers
// at once
static inline float number(u32 x) {
    float y;
    memcpy(&y, &x, 4);
    return y;
}
static inline u32 bits(float x) {
    u32 y;
    memcpy(&y, &x, 4);
    return y;
}
static inline float size(float x) {  // |x|, up to 80
    return number(std::min(bits(x) & 0x7fffffffu, 0x42a00000u));
}
static inline float power(float x) {                                // e^x
    const float k = (x * 1.44269504f + 12582912.0f) - 12582912.0f;  // rounds
    const float r = (x - k * 0.693359375f) + k * 2.12194440e-4f;
    float p = 1.9875691500e-4f * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f, p = p * r + 4.1665795894e-2f, p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f, p = p * r * r + r + 1.0f;
    return p * number((u32)((int)k + 127) << 23);
}
// Gradient and weight for log odds s of something that happens with probability y, as numbers of 16 bits
__attribute__((noinline)) static void gradient(const float* s, const float* y, int n, float scale, u32* g) {
    for (int i = 0; i < n; ++i) {
        const float e = power(-size(s[i])), q = 1 / (1 + e), p = 0.5f + std::copysign(q - 0.5f, s[i]);
        const int a = (int)((p - y[i]) * scale + 32768.5f) - 32768, b = (int)(e * q * q * scale + 0.5f);
        g[i] = ((u32)a << 16) + b;
    }
}
static inline i64 wide(u32 g) {  // 32 bits each, so that sums have room
    return ((int)g >> 16) * (1LL << 32) + (g & 0xffff);
}
// The loss for these, summed
__attribute__((noinline)) static double loss(const float* s, const float* y, int n) {
    i64 all = 0;
    for (int i = 0; i < n; ++i) {
        const float z = size(s[i]), e = power(-z), t = e / (2 + e), w = t * t;
        float l = 1.0f / 9 + w * (1.0f / 11 + w * (1.0f / 13));
        l = 2 * t * (1 + w * (1.0f / 3 + w * (1.0f / 5 + w * (1.0f / 7 + w * l))));  // log(1 + e)
        all += (int)((l + 0.5f * z + (0.5f - y[i]) * std::copysign(z, s[i])) * (1 << 24));
    }
    return (double)all / (1 << 24);
}
// Those with a bin up to this one keep these bits, others those
__attribute__((noinline)) static void keep(const u8* b, int n, u8 bin, u16 these, u16 those, u16* at) {
    for (int i = 0; i < n; ++i) at[i] &= b[i] <= bin ? these : those;
}

// Examples: what is known about each, in bins. A bin holds one value, or as many examples as any other
template <int M>
struct Examples_ {
    static constexpr int BINS = 64, FOLDS = 4;
    typedef array<u8, (M + 7) / 8 * 8> Row;
    typedef array<vector<u8>, M> Columns;
    struct Way {  // those from one division into halves, in order of the fold in which they are held out
        array<int, FOLDS + 1> at{};
        vector<int> number;
        Columns column;   // the bins
        vector<Row> row;  // the same bins, of examples
        vector<float> n;
    };
    array<vector<float>, M> cut;
    vector<Way> way;

    typedef array<Short, M> Known;
    // Molecules that a transcript gets, if equal ones are as likely copies of one as not: between all of them and those
    // that are different
    static float log2n(const Known& x) {
        using namespace evidence;
        return M == N ? (x[OWN] + (x[TAKES] + x[DISTINCT]) / 2) / std::log(2.0) : 0;
    }
    // Log odds before any tree is grown: a + k n, by something that is known about an example. This law counts as one
    // example. For molecules: an independent draw misses what was seen n times with probability 2^-n; and one molecule is
    // as likely a mistake as not, and every further one halves that, too. So what was seen once is found again in 1 of 4
    // cases, and what was seen twice in 9 of 16
    struct Start {
        double a = -std::log(3.0), k = std::log(9 / 7.0) + std::log(3.0);
        float (*n)(const Known&) = log2n;
    };
    const Start start;
    // Some of these, or others: what is known about each, and its part of the genome, if it is one of them
    template <class What, class Part, class Is>
    Way sorted(size_t n, What what, Part part, Is is) const {
        Way W;
        for (size_t i = 0; i < n; ++i)
            if (is(i)) ++W.at[part(i) % FOLDS + 1];
        for (int k = 0; k < FOLDS; ++k) W.at[k + 1] += W.at[k];
        const int m = W.at[FOLDS];
        W.number.resize(m), W.n.resize(m);
        auto next = W.at;
        for (size_t i = 0; i < n; ++i)
            if (is(i)) W.number[next[part(i) % FOLDS]++] = i;
        for (int k = 0; k < m; ++k) W.n[k] = start.n(what(W.number[k]));
        for (int f = 0; f < M; ++f) {
            W.column[f].resize(m);
            for (int k = 0; k < m; ++k)
                W.column[f][k] = std::lower_bound(cut[f].begin(), cut[f].end(), (float)what(W.number[k])[f]) - cut[f].begin();
        }
        return W;
    }
    Examples_(const vector<Known>& x, const vector<u8>& part, const vector<u8>& from, int ways, int th,
              const Start& s = Start())
        : way(ways), start(s) {
        (void)th;
        const size_t n = x.size();
#pragma omp parallel for schedule(dynamic, 1) num_threads(th)
        for (int f = 0; f < M; ++f) {
            vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = x[i][f];
            std::sort(v.begin(), v.end());
            vector<float> u = v;
            u.erase(std::unique(u.begin(), u.end()), u.end());
            if (u.size() > (size_t)BINS) {
                u.clear();
                for (int b = 1; b < BINS; ++b) u.push_back(v[n * b / BINS]);
                u.erase(std::unique(u.begin(), u.end()), u.end());
            } else if (!u.empty()) {
                u.pop_back();
            }
            cut[f] = vector<float>(u);
        }
#pragma omp parallel for schedule(dynamic, 1) num_threads(th)
        for (int w = 0; w < ways; ++w) {
            Way& W = way[w];
            W = sorted(n, [&](size_t i) -> const Known& { return x[i]; }, [&](size_t i) { return part[i]; },
                       [&](size_t i) { return from[i] == w; });
            W.row.assign(W.number.size(), Row{});
            for (int f = 0; f < M; ++f)
                for (size_t k = 0; k < W.row.size(); ++k) W.row[k][f] = W.column[f][k];
        }
    }
};
typedef Examples_<evidence::N> Examples;

template <int M>
class Learner_ {
    typedef Examples_<M> X_;
    typedef typename X_::Row Row;
    typedef typename X_::Way Way;
    static constexpr int BINS = X_::BINS, FOLDS = X_::FOLDS, LEAVES = 16, STEP = 10, PATIENCE = 2 * STEP, MOST = 1000;
    static constexpr double RATE = 0.2;
    typedef array<i64, M * BINS> Hist;
    struct Tree {
        struct Split {  // up to this bin to the left; the leaves on both sides, a bit each
            int f, bin;
            u16 left, right;
        };
        vector<Split> split;
        array<float, LEAVES> v{};
        void add(const typename X_::Columns& c, int from, int to, float* s) const {  // to the sums of some
            static constexpr int MANY = 1024;
            u16 at[MANY];
            for (; from < to; from += MANY, s += MANY) {
                const int n = std::min(MANY, to - from);
                std::fill(at, at + n, 0xffff);
                for (auto& q : split) keep(&c[q.f][from], n, q.bin, ~q.right, ~q.left, at);
                for (int i = 0; i < n; ++i) s[i] += v[std::countr_zero((unsigned)at[i])];
            }
        }
    };
    struct Model {
        double a = 0, k = 0;  // log odds by the number of molecules alone: a + k log2(molecules)
        vector<Tree> tree;
        vector<float> s;      // log odds so far, of all examples
        vector<u32> g;        // gradient and weight, 16 bits each; none for those that are held out
        vector<double> loss;  // of these, after every tree
    };
    const X_& X;
    vector<vector<float>> y;  // by division into halves
    vector<Model> model;
    int trees = 0;

    double held_out(int k) const {
        const Way& W = X.way[k / FOLDS];
        const int from = W.at[k % FOLDS];
        return loss(model[k].s.data() + from, y[k / FOLDS].data() + from, W.at[k % FOLDS + 1] - from);
    }
    static double scale(const Way& W) { return (double)(1 << 30) / std::max<size_t>(W.row.size(), 1 << 16); }
    void gradients(int k) {
        const Way& W = X.way[k / FOLDS];
        const float *y_ = y[k / FOLDS].data(), *s = model[k].s.data();
        u32* g = model[k].g.data();
        const int begin = W.at[k % FOLDS], end = W.at[k % FOLDS + 1];
        gradient(s, y_, begin, scale(W), g);
        gradient(s + end, y_ + end, W.at[FOLDS] - end, scale(W), g + end);
    }
    // Logistic regression for the start, without these
    void start(Model& m, const vector<float>& n, const vector<float>& y, int from, int to) const {
        const double a0 = X.start.a, k0 = X.start.k;
        auto all = [&](double a, double k) {
            Sum l;
            for (int i = from ? 0 : to; i < (int)n.size(); i = i + 1 == from ? to : i + 1) {
                const double s = a + k * n[i];
                l += std::min(1e6, std::log1p(std::exp(-std::fabs(s))) + (s > 0 ? (1 - y[i]) * s : -y[i] * s));
            }
            return l + ((a - a0) * (a - a0) + (k - k0) * (k - k0)) / 2;
        };
        m.a = a0, m.k = k0;
        double now_ = all(m.a, m.k);
        for (int round = 0; round < 100; ++round) {
            Sum g[2], h[3];
            for (int i = from ? 0 : to; i < (int)n.size(); i = i + 1 == from ? to : i + 1) {
                const double p = 1 / (1 + std::exp(-m.a - m.k * n[i])), q = p * (1 - p);
                g[0] += p - y[i], g[1] += (p - y[i]) * n[i];
                h[0] += q, h[1] += q * n[i], h[2] += q * n[i] * n[i];
            }
            const double ga = m.a - a0 + g[0], gk = m.k - k0 + g[1], haa = 1 + h[0], hak = h[1], hkk = 1 + h[2];
            const double det = haa * hkk - hak * hak, da = (hkk * ga - hak * gk) / det,
                         dk = (haa * gk - hak * ga) / det;
            double c = 1, l = all(m.a - da, m.k - dk);
            while (!(l < now_) && c > 1e-6) c /= 2, l = all(m.a - c * da, m.k - c * dk);
            if (!(l < now_)) break;
            const bool close = now_ - l < 1e-9 * now_;
            m.a -= c * da, m.k -= c * dk, now_ = l;
            if (close) break;
        }
    }
    // The next tree of the models of one division, which differ only in what is held out: first the sums of the gradients of
    // all four at once, of so many examples at a time, and then each model grows its own. The last one to end goes on
    struct Turn {
        struct alignas(32) Four {
            i64 v[FOLDS] = {};
        };
        vector<vector<Four>> part;
        array<Hist, FOLDS> sum;    // of the gradients, by bin
        std::atomic<int> left{0};  // parts, or models, that are not done yet
    };
    void turn(int w, int trees, Turn* t) {  // and those after it
        static constexpr int MANY = 1 << 14;
        const int n = X.way[w].row.size(), parts = n / MANY + 1;
        t->part.resize(parts), t->left = parts;
        for (int p = 0; p < parts; ++p)
#pragma omp task firstprivate(w, p, parts, n, trees, t)
        {
            sums(w, (i64)n * p / parts, (i64)n * (p + 1) / parts, t->part[p]);
            if (!--t->left) grow(w, trees, t);
        }
    }
    void sums(int w, int from, int to, vector<typename Turn::Four>& sum) const {
        const Way& W = X.way[w];
        const Model* m = &model[w * FOLDS];
        sum.assign(M * BINS, {});
        for (int i = from; i < to; ++i) {
            typename Turn::Four g;
            for (int k = 0; k < FOLDS; ++k) g.v[k] = wide(m[k].g[i]);
            for (int f = 0; f < M; ++f) {
                auto& s = sum[f * BINS + W.row[i][f]];
                for (int k = 0; k < FOLDS; ++k) s.v[k] += g.v[k];
            }
        }
    }
    void grow(int w, int trees, Turn* t) {
        for (int k = 0; k < FOLDS; ++k) {
            t->sum[k].fill(0);
            for (auto& s : t->part)
                for (int b = 0; b < M * BINS; ++b) t->sum[k][b] += s[b].v[k];
        }
        t->left = FOLDS;
        for (int k = 0; k < FOLDS; ++k)
#pragma omp task firstprivate(w, k, trees, t)
        {
            grow(w * FOLDS + k, t->sum[k]);
            if (!--t->left && trees > 1) turn(w, trees - 1, t);
        }
    }
    struct Rows {  // what a thread keeps from one tree to the next
        vector<int> row, other;
    };
    // More molecules at its weakest intron never speak against a transcript, nor does a larger share of different ones,
    // nor that it is known already
    static constexpr bool rises(int f) {
        return M == evidence::N && (f == evidence::OWN || f == evidence::DISTINCT || f == evidence::KNOWN);
    }
    // One tree on the gradients, leaf by leaf where it gains most. Both sides of a split keep at least the square root
    // of the information in the examples. Sums are integers, so their order does not matter.
    void grow(int k, const Hist& root) {
        const Way& W = X.way[k / FOLDS];
        Model& m = model[k];
        const int begin = W.at[k % FOLDS], end = W.at[k % FOLDS + 1], n = W.at[FOLDS] - (end - begin);
        const double scale_ = scale(W);
        auto& kept = Own::the<Rows>();
        vector<int>&row = kept.row, &other = kept.other;
        row.resize(n), other.resize(n);
        for (int i = 0; i < n; ++i) row[i] = i < begin ? i : i + (end - begin);
        struct Leaf {
            int from, to;
            Hist h;
            double gain = 0;
            int f = 0, bin = 0;
            double least = -1e9, most = 1e9;  // its value lies between these
            double value(double g, double h) const { return std::min(most, std::max(least, -g / (h + 1))); }
        };
        auto low = [](i64 v) {
            return (double)(u32)v;
        };
        auto high = [](i64 v) {
            return (double)((v - (i64)(u32)v) >> 32);
        };
        auto fill = [&](Leaf& l) {
            l.h.fill(0);
            for (int i = l.from; i < l.to; ++i) {
                __builtin_prefetch(&W.row[row[std::min(i + 16, l.to - 1)]]);
                const Row& b = W.row[row[i]];
                const i64 v = wide(m.g[row[i]]);
                for (int f = 0; f < M; ++f) l.h[f * BINS + b[f]] += v;
            }
        };
        double least = 0;
        auto total = [&](const Leaf& l) {
            i64 v = 0;
            for (int b = 0; b < BINS; ++b) v += l.h[b];
            return v;
        };
        auto best = [&](Leaf& l) {
            const i64 all = total(l);
            const double G = high(all) / scale_, H = low(all) / scale_;
            auto worth = [&](double g, double h) {
                const double v = l.value(g, h);
                return -v * (2 * g + (h + 1) * v);
            };
            const double whole = worth(G, H);
            l.gain = 0;
            for (int f = 0; f < M; ++f) {
                i64 v = 0;
                for (int b = 0; b + 1 < BINS; ++b) {
                    v += l.h[f * BINS + b];
                    const double gl = high(v) / scale_, hl = low(v) / scale_;
                    if (hl < least) continue;
                    if (H - hl < least) break;
                    if (rises(f) && l.value(gl, hl) > l.value(G - gl, H - hl)) continue;
                    const double q = worth(gl, hl) + worth(G - gl, H - hl) - whole;
                    if (q > l.gain + 1e-9) l.gain = q, l.f = f, l.bin = b;
                }
            }
        };
        Tree t;
        vector<std::unique_ptr<Leaf>> leaf;
        leaf.emplace_back(new Leaf{0, n, root});
        least = std::sqrt(low(total(*leaf[0])) / scale_);
        best(*leaf[0]);
        while ((int)leaf.size() < LEAVES) {
            int z = 0;
            for (int i = 1; i < (int)leaf.size(); ++i)
                if (leaf[i]->gain > leaf[z]->gain) z = i;
            Leaf& a = *leaf[z];
            if (a.gain <= 0) break;
            const u8* c = W.column[a.f].data();
            int l = a.from, r = 0;
            for (int i = a.from; i < a.to; ++i) {  // no branches: they could not be predicted
                const int x = row[i];
                const bool left = c[x] <= a.bin;
                row[l] = other[r] = x;
                l += left, r += !left;
            }
            std::copy(other.begin(), other.begin() + r, row.begin() + l);
            const int q = leaf.size();
            for (auto& s : t.split)
                for (u16* v : {&s.left, &s.right}) *v |= (*v >> z & 1) << q;
            t.split.push_back({a.f, a.bin, (u16)(1 << z), (u16)(1 << q)});
            std::unique_ptr<Leaf> b(new Leaf{l, a.to, {}});
            b->least = a.least, b->most = a.most, a.to = l;
            if (a.to - a.from < b->to - b->from) {
                b->h = a.h;
                fill(a);
                for (int i = 0; i < M * BINS; ++i) b->h[i] -= a.h[i];
            } else {
                fill(*b);
                for (int i = 0; i < M * BINS; ++i) a.h[i] -= b->h[i];
            }
            if (rises(a.f)) {
                const i64 x = total(a), y = total(*b);
                a.most = b->least =
                    (a.value(high(x) / scale_, low(x) / scale_) + b->value(high(y) / scale_, low(y) / scale_)) / 2;
            }
            best(a);
            best(*b);
            leaf.push_back(std::move(b));
        }
        for (int q = 0; q < (int)leaf.size(); ++q) {
            const i64 all = total(*leaf[q]);
            t.v[q] = RATE * leaf[q]->value(high(all) / scale_, low(all) / scale_);
            for (int i = leaf[q]->from; i < leaf[q]->to; ++i) m.s[row[i]] += t.v[q];
        }
        if (begin < end) t.add(W.column, begin, end, m.s.data() + begin);
        m.loss.push_back(held_out(k));
        m.tree.push_back(std::move(t));
        gradients(k);
    }

  public:
    explicit Learner_(const X_& X_) : X(X_) {}
    // Learns whether each example is found again, 0 to 1. The answers may depend on what has been learned so far: they
    // are asked for again after every few trees
    template <class Fn>
    void fit(vector<float>& found, int th, Fn answers) {
        (void)th;
        const int ways = X.way.size();
        y.resize(ways), model.resize(FOLDS * ways);
        for (int w = 0; w < ways; ++w) y[w].resize(X.way[w].number.size());
        auto ask = [&] {
            for (int w = 0; w < ways; ++w)
#pragma omp parallel for schedule(static) num_threads(th)
                for (size_t i = 0; i < y[w].size(); ++i) y[w][i] = found[X.way[w].number[i]];
        };
        ask();
#pragma omp parallel for schedule(dynamic, 1) num_threads(th)
        for (int k = 0; k < FOLDS * ways; ++k) {
            Model& m = model[k];
            const Way& W = X.way[k / FOLDS];
            const int n = W.at[FOLDS];
            start(m, W.n, y[k / FOLDS], W.at[k % FOLDS], W.at[k % FOLDS + 1]);
            m.s.resize(n), m.g.assign(n, 0);
            for (int i = 0; i < n; ++i) m.s[i] = m.a + m.k * W.n[i];
        }
        auto all = [&](int round) {  // the loss of all models
            double l = 0;
            for (auto& m : model) l += m.loss[round];
            return l;
        };
        vector<Turn> turns(ways);
        double before = 0, least = 0;
        for (int round = 0; round < MOST && round < trees + PATIENCE;) {
            const bool fresh = answers(round);
            if (fresh) ask();
#pragma omp parallel for schedule(dynamic, 1) num_threads(th)
            for (int k = 0; k < FOLDS * ways; ++k) model[k].loss.resize(round), model[k].loss.push_back(held_out(k)), gradients(k);
            double here = all(fresh ? round : trees);  // to new answers the trees so far may be no good
            if (!round) before = here;
            const int to = round + STEP;
#pragma omp parallel num_threads(th)
#pragma omp single
            for (int w = 0; w < ways; ++w)
#pragma omp task firstprivate(w)
                turn(w, STEP, &turns[w]);
            for (++round; round <= to; ++round)
                if (all(round) < here) here = all(round), trees = round;
            round = to, least = here;
        }
        const size_t n = std::max<size_t>(found.size(), 1);
        LOG("learned from %zu examples: %d trees; held-out loss %.4f, before %.4f", found.size(), trees, least / n,
            before / n);
    }
    void fit(vector<float>& found, int th) {
        fit(found, th, [](int) { return false; });
    }
    int size() const { return trees; }
    double base(int fold) const { return model[fold].a; }  // log odds before anything is known
    // Log odds of others, for each division into halves, by the models that did not see their part of the genome: adds
    // trees from .. to
    void unseen(const Way& T, int from, int to, vector<vector<float>>& s, int th) const {
        (void)th;
        static constexpr int MANY = 4096;
        const int ways = X.way.size(), n = T.number.size();
        s.resize(ways);
        for (auto& x : s) x.resize(n);
#pragma omp parallel for schedule(dynamic, 1) num_threads(th) collapse(2)
        for (int w = 0; w < ways; ++w)
            for (int a = 0; a < n; a += MANY)
                for (int k = 0; k < FOLDS; ++k) {
                    const Model& m = model[w * FOLDS + k];
                    const int b = std::max(a, T.at[k]), e = std::min({n, a + MANY, T.at[k + 1]});
                    if (b >= e) continue;
                    for (int i = b; !from && i < e; ++i) s[w][i] = m.a + m.k * T.n[i];
                    for (int r = from; r < to; ++r) m.tree[r].add(T.column, b, e, &s[w][b]);
                }
    }
    // the mean of the probabilities by all models
    void apply(const Way& T, vector<float>& p, int th) const {
        (void)th;
        static constexpr int MANY = 4096;
        const int n = T.number.size();
#pragma omp parallel for schedule(dynamic, 1) num_threads(th)
        for (int a = 0; a < n; a += MANY) {
            const int m = std::min(MANY, n - a);
            vector<float> s(m);
            vector<double> sum(m, 0);
            for (auto& x : model) {
                for (int i = 0; i < m; ++i) s[i] = x.a + x.k * T.n[a + i];
                for (int r = 0; r < trees; ++r) x.tree[r].add(T.column, a, a + m, s.data());
                for (int i = 0; i < m; ++i) sum[i] += 1 / (1 + std::exp(-(double)s[i]));
            }
            for (int i = 0; i < m; ++i) p[T.number[a + i]] = sum[i] / model.size();
        }
    }
};
typedef Learner_<evidence::N> Learner;

}  // namespace weft::rg
