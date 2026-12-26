// Learns from the sample itself how likely a transcript is to be found again. Halves of the sample are examples: what
// is known about a transcript in one half, and whether the other half shows it too. Boosted trees on the evidence,
// started from the number of molecules that it gets; the number of trees is the one that predicts genes best that were
// held out.
#pragma once
#include <atomic>
#include "paths.hpp"

namespace weft::rg {

// Genes that lie close together are held out together: the part of the genome that a transcript belongs to, the same
// for the mirror image of the chromosome
static u8 part(const string& chrom, int size, int start, int end) {
    u64 h = 1469598103934665603ULL;
    for (char c : chrom) h = (h ^ (u8)c) * 1099511628211ULL;
    return mix(mix(h + start / 1000000) + mix(h + (size - end) / 1000000) + SALT) & 255;
}
// a sum that does not depend on the order of its terms
struct Sum {
    __int128 v = 0;
    void operator+=(double x) { v += (__int128)std::llrint(x * (1LL << 40)); }
    operator double() const { return (double)v / (1LL << 40); }
};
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
        vector<Row> row;
        Columns column;  // the same bins
        vector<float> n;
    };
    array<vector<float>, M> cut;
    vector<Way> way;

    static float log2n(const array<float, M>& x) {
        return M == evidence::N ? x[evidence::TAKES] / std::log(2.0) : 0;
    }  // molecules
    Row bins(const array<float, M>& x) const {
        Row b{};
        for (int f = 0; f < M; ++f) b[f] = std::lower_bound(cut[f].begin(), cut[f].end(), x[f]) - cut[f].begin();
        return b;
    }
    Examples_(const vector<array<float, M>>& x, const vector<u8>& part, const vector<u8>& from, int ways, int th)
        : way(ways) {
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
            for (size_t i = 0; i < n; ++i)
                if (from[i] == w) ++W.at[part[i] % FOLDS + 1];
            for (int k = 0; k < FOLDS; ++k) W.at[k + 1] += W.at[k];
            const int m = W.at[FOLDS];
            W.number.resize(m), W.row.resize(m), W.n.resize(m);
            for (auto& c : W.column) c.resize(m);
            auto next = W.at;
            for (size_t i = 0; i < n; ++i) {
                if (from[i] != w) continue;
                const int k = next[part[i] % FOLDS]++;
                W.number[k] = i, W.row[k] = bins(x[i]), W.n[k] = log2n(x[i]);
                for (int f = 0; f < M; ++f) W.column[f][k] = W.row[k][f];
            }
        }
    }
};
typedef Examples_<evidence::N> Examples;

template <int M>
class Learner_ {
    typedef Examples_<M> X_;
    typedef typename X_::Row Row;
    typedef typename X_::Way Way;
    static constexpr int BINS = X_::BINS, FOLDS = X_::FOLDS, LEAVES = 16, PATIENCE = 20, MOST = 1000;
    static constexpr double RATE = 0.2;
    typedef array<i64, M * BINS> Hist;
    struct Tree {
        struct Split {  // up to this bin to the left; the leaves on both sides, a bit each
            int f, bin;
            u16 left, right;
        };
        vector<Split> split;
        array<float, LEAVES> v{};
        static_assert(LEAVES <= 16, "u16 leaf bitmask requires LEAVES <= 16");
        float value(const Row& b) const {
            u32 at = (1u << LEAVES) - 1u;
            for (auto& q : split) at &= ~(b[q.f] <= q.bin ? q.right : q.left);
            return v[at ? (unsigned)std::countr_zero(at) : 0u];
        }
        // adds it to the sums of many
        void add(const typename X_::Columns& c, int from, int to, float sign, float* s) const {
            static constexpr int MANY = 1024;
            u16 at[MANY];
            for (; from < to; from += MANY) {
                const int n = std::min(MANY, to - from);
                std::fill(at, at + n, (u16)((1u << LEAVES) - 1u));
                for (auto& q : split) keep(&c[q.f][from], n, q.bin, ~q.right, ~q.left, at);
                for (int i = 0; i < n; ++i) s[from + i] += sign * v[at[i] ? (unsigned)std::countr_zero(at[i]) : 0u];
            }
        }
    };
    struct Model {
        double a = 0, k = 0;  // log odds by the number of molecules alone: a + k log2(molecules)
        int n_train = 0;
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
    // Logistic regression on the number of molecules. An independent draw misses what was seen n times with probability
    // 2^-n: log odds 0 for one molecule and log 3 for two. That law counts as one example.
    static void start(Model& m, const vector<double>& n, const vector<double>& y) {
        const double k0 = std::log(3.0);
        auto all = [&](double a, double k) {
            Sum l;
            for (size_t i = 0; i < n.size(); ++i) {
                const double s = a + k * n[i];
                l += std::min(1e6, std::log1p(std::exp(-std::fabs(s))) + (s > 0 ? (1 - y[i]) * s : -y[i] * s));
            }
            return l + (0.01 * a * a + (k - k0) * (k - k0)) / 2;
        };
        m.a = 0, m.k = k0;
        double now_ = all(m.a, m.k);
        for (int round = 0; round < 100; ++round) {
            Sum g[2], h[3];
            for (size_t i = 0; i < n.size(); ++i) {
                const double p = 1 / (1 + std::exp(-m.a - m.k * n[i])), q = p * (1 - p);
                g[0] += p - y[i], g[1] += (p - y[i]) * n[i];
                h[0] += q, h[1] += q * n[i], h[2] += q * n[i] * n[i];
            }
            const double ga = 0.01 * m.a + g[0], gk = m.k - k0 + g[1], haa = 0.01 + h[0], hak = h[1], hkk = 1 + h[2];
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
    // The next tree of the models of one division, which differ only in what is held out
    struct Turn {
        array<Hist, FOLDS> sum;    // of the gradients, by bin
        std::atomic<int> left{0};  // models that have not grown it yet
    };
    void turn(int w, int trees, Turn* t) {  // and those after it: the last model to grow this one starts the next
        sums(w, t->sum);
        t->left = FOLDS;
        for (int k = 0; k < FOLDS; ++k)
#pragma omp task firstprivate(w, k, trees, t)
        {
            grow(w * FOLDS + k, t->sum[k]);
            if (!--t->left && trees > 1) turn(w, trees - 1, t);
        }
    }
    void sums(int w, array<Hist, FOLDS>& h) const {  // of all models at once
        struct alignas(32) Four {
            i64 v[FOLDS] = {};
        };
        const Way& W = X.way[w];
        const Model* m = &model[w * FOLDS];
        vector<Four> sum(M * BINS);
        for (int i = 0; i < (int)W.row.size(); ++i) {
            Four g;
            for (int k = 0; k < FOLDS; ++k) g.v[k] = wide(m[k].g[i]);
            for (int f = 0; f < M; ++f) {
                Four& s = sum[f * BINS + W.row[i][f]];
                for (int k = 0; k < FOLDS; ++k) s.v[k] += g.v[k];
            }
        }
        for (int k = 0; k < FOLDS; ++k)
            for (int b = 0; b < M * BINS; ++b) h[k][b] = sum[b].v[k];
    }
    // One tree on the gradients, leaf by leaf where it gains most. Both sides of a split keep at least the square root
    // of the information in the examples. Sums are integers, so their order does not matter.
    void grow(int k, const Hist& root) {
        const Way& W = X.way[k / FOLDS];
        Model& m = model[k];
        const int begin = W.at[k % FOLDS], end = W.at[k % FOLDS + 1], n = W.at[FOLDS] - (end - begin);
        const double scale_ = scale(W);
        static thread_local vector<int> row, other;
        row.resize(n), other.resize(n);
        for (int i = 0; i < n; ++i) row[i] = i < begin ? i : i + (end - begin);
        struct Leaf {
            int from, to;
            Hist h;
            double gain;
            int f, bin;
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
            l.gain = 0;
            for (int f = 0; f < M; ++f) {
                i64 v = 0;
                for (int b = 0; b + 1 < BINS; ++b) {
                    v += l.h[f * BINS + b];
                    const double gl = high(v) / scale_, hl = low(v) / scale_;
                    if (hl < least) continue;
                    if (H - hl < least) break;
                    const double q = gl * gl / (hl + 1) + (G - gl) * (G - gl) / (H - hl + 1) - G * G / (H + 1);
                    if (q > l.gain + 1e-9) l.gain = q, l.f = f, l.bin = b;
                }
            }
        };
        Tree t;
        vector<std::unique_ptr<Leaf>> leaf;
        leaf.emplace_back(new Leaf{0, n, root, 0, 0, 0});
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
            std::unique_ptr<Leaf> b(new Leaf{l, a.to, {}, 0, 0, 0});
            a.to = l;
            if (a.to - a.from < b->to - b->from) {
                b->h = a.h;
                fill(a);
                for (int i = 0; i < M * BINS; ++i) b->h[i] -= a.h[i];
            } else {
                fill(*b);
                for (int i = 0; i < M * BINS; ++i) a.h[i] -= b->h[i];
            }
            best(a);
            best(*b);
            leaf.push_back(std::move(b));
        }
        for (int q = 0; q < (int)leaf.size(); ++q) {
            const i64 all = total(*leaf[q]);
            t.v[q] = -RATE * high(all) / (low(all) + scale_);
            for (int i = leaf[q]->from; i < leaf[q]->to; ++i) m.s[row[i]] += t.v[q];
        }
        t.add(W.column, begin, end, 1, m.s.data());
        m.loss.push_back(held_out(k));
        m.tree.push_back(std::move(t));
        gradients(k);
    }

  public:
    explicit Learner_(const X_& X_) : X(X_) {}
    // learns whether each example is found again, 0 to 1; or goes on from what it has learned to other answers
    void fit(const vector<float>& found, int th) {
        (void)th;
        const bool first = model.empty();
        const int ways = X.way.size(), had = trees;
        if (first) y.resize(ways), model.resize(FOLDS * ways);
        for (int w = 0; w < ways; ++w) {
            y[w].resize(X.way[w].number.size());
            for (size_t i = 0; i < y[w].size(); ++i) y[w][i] = found[X.way[w].number[i]];
        }
#pragma omp parallel for schedule(dynamic, 1) num_threads(th)
        for (int k = 0; k < FOLDS * ways; ++k) {
            Model& m = model[k];
            const Way& W = X.way[k / FOLDS];
            const int n = W.at[FOLDS];
            if (first) {
                vector<double> a, b;
                for (int i = 0; i < n; ++i)
                    if (i < W.at[k % FOLDS] || i >= W.at[k % FOLDS + 1])
                        a.push_back(W.n[i]), b.push_back(y[k / FOLDS][i]);
                m.n_train = (int)a.size();
                start(m, a, b);
                m.s.resize(n), m.g.assign(n, 0);
                for (int i = 0; i < n; ++i) m.s[i] = m.a + m.k * W.n[i];
            }
            for (size_t r = had; r < m.tree.size(); ++r) m.tree[r].add(W.column, 0, n, -1, m.s.data());  // of no help
            m.tree.resize(had);
            m.loss.assign(had + 1, held_out(k));
            gradients(k);
        }
        vector<Turn> turns(ways);
        double least = 0, before = 0;
        for (auto& m : model) before += m.loss[had];
        least = before;
        for (int round = had; round < had + MOST && round < trees + PATIENCE;) {
            const int to = round + 10;
#pragma omp parallel num_threads(th)
#pragma omp single
            for (int w = 0; w < ways; ++w)
#pragma omp task firstprivate(w)
                turn(w, 10, &turns[w]);
            for (++round; round <= to; ++round) {
                double l = 0;
                for (auto& m : model) l += m.loss[round];
                if (l < least) least = l, trees = round;
            }
            round = to;
        }
        const size_t n = std::max<size_t>(found.size(), 1);
        LOG("learned from %zu examples: %d more trees; held-out loss %.4f, before %.4f", found.size(), trees - had,
            least / n, before / n);
    }
    int size() const { return trees; }
    bool has_train(int w, int part) const { return model[w * FOLDS + part % FOLDS].n_train > 0; }
    // log odds by the models that did not see this part of the genome, for each division into halves; trees from ..
    // size
    void unseen(const array<float, M>& x, int part, int from, float* s) const {
        const Row b = X.bins(x);
        for (int w = 0; w < (int)X.way.size(); ++w) {
            const Model& m = model[w * FOLDS + part % FOLDS];
            if (!from) s[w] = m.a + m.k * X.log2n(x);
            for (int r = from; r < trees; ++r) s[w] += m.tree[r].value(b);
        }
    }
    // the probability for every transcript
    void apply(const vector<Transcript*>& T, int th) const {
        (void)th;
        const size_t block = 4096;
#pragma omp parallel for schedule(dynamic, 1) num_threads(th)
        for (size_t from = 0; from < T.size(); from += block) {
            const int n = std::min(block, T.size() - from);
            typename X_::Columns c;
            for (auto& x : c) x.resize(n);
            for (int i = 0; i < n; ++i) {
                const Row b = X.bins(T[from + i]->x);
                for (int f = 0; f < M; ++f) c[f][i] = b[f];
            }
            vector<float> s(n);
            vector<double> p(n, 0);
            int used = 0;
            for (auto& m : model) {
                if (!m.n_train) continue;
                ++used;
                for (int i = 0; i < n; ++i) s[i] = m.a + m.k * X.log2n(T[from + i]->x);
                for (int r = 0; r < trees; ++r) m.tree[r].add(c, 0, n, 1, s.data());
                for (int i = 0; i < n; ++i) p[i] += 1 / (1 + std::exp(-(double)s[i]));
            }
            const double denom = used ? (double)used : (double)model.size();
            for (int i = 0; i < n; ++i) T[from + i]->p = p[i] / denom;
        }
    }
};
typedef Learner_<evidence::N> Learner;

}  // namespace weft::rg
