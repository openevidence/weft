// An annotation is a teacher: it holds a share of the real ones, no matter which, and few of the mistakes. So what those
// have in common that it holds tells what real ones look like in this sample, and with that how likely each of the
// others is real.
#pragma once
#include "learn.hpp"

namespace weft::rg {

struct Asked {  // what an annotation has to do with something that may be real
    bool known = false;   // it holds it
    u8 kind = 0;          // of which kind it is: the annotation holds another share of each
    bool part = false;    // it is a part of another one that it holds, as a broken molecule leaves it
    float held = 0;       // then the annotation holds this share of such parts
    u8 line = 0;          // what is known otherwise says too much or too little by the same for all with this number
};

// The shares of the real ones and of the mistakes that an annotation holds, of the mistakes never a larger one. How likely
// something is real is known otherwise, by log odds x, but these may say too much or too little: a + b x are right. Where
// more evidence makes no more of them annotated, all are real, and those that are missing there are missing in the
// annotation. It may lack genes, or all but one transcript of each, or all that skip an exon, so its share of every kind
// is another one, more or less than a common one. And where the evidence misleads, it does so for one sort of them more than
// for another, so each has a line of its own. If the annotation holds none of a sort, either it lacks them or they are
// mistakes: the share or the line moves, and that of both which has less to say against it
struct Held {
    static constexpr int KINDS = 8, LINES = 6;
    enum { REAL, LINE = REAL + KINDS, SLOPE = LINE + LINES, COMMON, WRONG, N };
    // log odds for the shares, of every kind relative to the common one, and that of the mistakes as one of the other; the
    // lines, and the logarithm of their slope
    array<double, N> law{};
    static constexpr double ODD = 0.01;  // before any is seen: so few mistakes are annotated, by chance
    Held() { law[WRONG] = std::log(ODD / (1 - ODD)); }
    static double share(double s) { return 1 / (1 + std::exp(-s)); }
    double line(double x, const Asked& q) const { return law[LINE + q.line] + std::exp(law[SLOPE]) * x; }
    double chance(double x, const Asked& q) const { return share(line(x, q)); }
    void straight() { std::fill(law.data() + LINE, law.data() + COMMON, 0.0); }  // the log odds are right from now on
    double real(const Asked& q) const { return share(law[COMMON] + law[REAL + q.kind]); }
    double wrong(const Asked& q) const { return q.part ? std::min((double)q.held, real(q)) : real(q) * share(law[WRONG]); }
    // How likely it is real, after it is known whether the annotation holds it
    double after(double p, const Asked& q) const {
        const double r = real(q), w = wrong(q), a = p * (q.known ? r : 1 - r), b = (1 - p) * (q.known ? w : 1 - w);
        return a + b > 0 ? a / (a + b) : p;
    }
    // The likeliest numbers: scoring steps, shorter ones where a whole one goes too far. Shares count as if one more thing
    // were known, half of which is annotated, and those of the kinds as if half of it were more often so than usual; that of
    // the mistakes as if one were found annotated among as many as it takes; the other numbers are as they are here at
    // first, give or take one. again: all but the share of the mistakes are known already. An annotation that holds mistakes
    // and real ones alike would not say where the line lies, and it would move a little every time
    void learn(const vector<float>& x, const vector<Asked>& q, bool again, int th) {  // of the first ones
        struct Slope {
            Sum value, g[N], h[N][N];
            void operator+=(const Slope& o) {
                value += o.value;
                for (int i = 0; i < N; ++i) {
                    g[i] += o.g[i];
                    for (int j = 0; j <= i; ++j) h[i][j] += o.h[i][j];
                }
            }
        };
        auto look = [&] {
            Slope s = sum<Slope>(x.size(), th, [&](size_t from, size_t to, Slope& s) {
                for (size_t k = from; k < to; ++k) {
                    const Asked& a = q[k];
                    const double p = chance(x[k], a), r = real(a), w = wrong(a),
                                 y = std::min(1 - 1e-9, std::max(1e-9, w + (r - w) * p)), line = (r - w) * p * (1 - p);
                    s.value += std::log(a.known ? y : 1 - y);
                    const int at[] = {REAL + a.kind, LINE + a.line, SLOPE, COMMON, WRONG};
                    const double held = (1 - r) * (r * p + (a.part && w < r ? 0 : w * (1 - p)));
                    const double d[] = {held, line, line * std::exp(law[SLOPE]) * x[k], held, a.part ? 0 : w * (1 - w / r) * (1 - p)};
                    for (int i = 0; i < 5; ++i) {
                        s.g[at[i]] += d[i] * (a.known ? 1 / y : -1 / (1 - y));
                        for (int j = 0; j <= i; ++j) s.h[at[i]][at[j]] += d[i] * d[j] / (y * (1 - y));
                    }
                }
            });
            for (int i = 0; i < N; ++i) {
                const double v = law[i], p = share(v), is = i == WRONG ? 1 : 0.5, all = i == WRONG ? 1 / ODD : 1;
                if (i < LINE || i >= COMMON)
                    s.value += is * std::log(p) + (all - is) * std::log(1 - p), s.g[i] += is - all * p, s.h[i][i] += all * p * (1 - p);
                else
                    s.value += -v * v / 2, s.g[i] += -v, s.h[i][i] += 1;
            }
            return s;
        };
        Slope s = look();
        for (int round = 0; round < 100; ++round) {
            // the step solves h step = g, by Cholesky's method
            double l[N][N], step[N];
            for (int i = 0; i < N; ++i)
                for (int j = 0; j <= i; ++j) {
                    const bool stay = again && j < WRONG;
                    double v = stay ? i == j : (double)s.h[i][j];
                    for (int k = 0; k < j; ++k) v -= l[i][k] * l[j][k];
                    l[i][j] = i == j ? std::sqrt(std::max(1e-12, v)) : v / l[j][j];
                }
            for (int i = 0; i < N; ++i) {
                step[i] = again && i < WRONG ? 0 : (double)s.g[i];
                for (int k = 0; k < i; ++k) step[i] -= l[i][k] * step[k];
                step[i] /= l[i][i];
            }
            for (int i = N - 1; i >= 0; --i) {
                for (int k = i + 1; k < N; ++k) step[i] -= l[k][i] * step[k];
                step[i] /= l[i][i];
            }
            const auto before = law;
            const double value = s.value;
            double far = 1;
            for (double v : step) far = std::min(far, 2 / std::max(1e-9, std::fabs(v)));
            for (int half = 0; half < 40; ++half, far /= 2) {
                for (int i = 0; i < N; ++i) law[i] = before[i] + far * step[i];
                s = look();
                if (s.value >= value) break;
            }
            if (s.value < value) { law = before; s = look(); break; }
            if (s.value - value < 1e-3) break;
        }
    }
};

// How likely each is real by what is known about it, but not whether the annotation holds it: by trees that have not seen
// its part of the genome. They start from log odds that are among the things known; and what they learn is asked again
// after every few of them. That one is missing in the annotation says something about its like as far as it holds the real
// ones of the kind; beyond this it stays as the start says. Only the first ones teach: those for which this is known
// without the annotation
template <int ODDS, size_t M>
static vector<float> teach(vector<array<Short, M>> x, const vector<u8>& part, const vector<Asked>& q, size_t teachers, Held& h,
                           int th) {
    typedef array<Short, M> Known;
    vector<float> real(teachers), first(teachers), sure(teachers);
    auto expect = [&](bool again) {
        h.learn(real, q, again, th);
        for (size_t i = 0; i < teachers; ++i) {
            real[i] = h.chance(real[i], q[i]);
            if (!again) first[i] = real[i];
            const double held = q[i].known ? 1 : h.real(q[i]);
            sure[i] = held * h.after(real[i], q[i]) + (1 - held) * h.after(first[i], q[i]);
        }
    };
    for (size_t i = 0; i < teachers; ++i) real[i] = x[i][ODDS];
    expect(false);
    for (size_t i = 0; i < x.size(); ++i) x[i][ODDS] = h.line(x[i][ODDS], q[i]);
    h.straight();
    const bool all = teachers == x.size();
    const typename Examples_<M>::Start start{0, 1, [](const Known& k) -> float { return k[ODDS]; }};
    const Examples_<M> X(all ? x : vector<Known>(x.begin(), x.begin() + teachers), part, vector<u8>(teachers, 0), 1, th, start);
    Learner_<M> learner(X);
    vector<vector<float>> s;
    int seen = 0;
    auto look_again = [&](int trees) {
        const auto& W = X.way[0];
        learner.unseen(W, seen, trees, s, th);
        for (size_t k = 0; k < teachers; ++k) real[W.number[k]] = s[0][k];
        seen = trees;
        expect(true);
    };
    learner.fit(sure, th, [&](int trees) {
        if (trees) look_again(trees);
        return trees > 0;
    });
    seen = 0, look_again(learner.size());
    if (all) return real;
    const auto W = X.sorted(x.size(), [&](size_t i) { return x[i]; }, [&](size_t i) { return part[i]; },
                            [&](size_t i) { return i >= teachers; });
    learner.unseen(W, 0, learner.size(), s, th);
    real.resize(x.size());
    for (size_t k = 0; k < W.number.size(); ++k) real[W.number[k]] = h.chance(s[0][k], q[W.number[k]]);
    return real;
}

}  // namespace weft::rg
