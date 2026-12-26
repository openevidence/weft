// Weights that are learned from many things: sums over these, and the likeliest weights if each of them is real with a
// known probability.
#pragma once
#include "base.hpp"

namespace weft::rg {

static constexpr size_t MANY = 4096;  // are taken together, so that a sum does not depend on the number of threads
// A sum over parts of n things
template <class T, class Fn>
static T sum(size_t n, int threads, Fn fn) {
    vector<T> part((n + MANY - 1) / MANY);
    auto one = [&](size_t k) { fn(k * MANY, std::min(n, (k + 1) * MANY), part[k]); };
    if (part.size() == 1)
        one(0);
    else
        each_of(part.size(), threads, one);
    T all{};
    for (auto& p : part) all += p;
    return all;
}

typedef array<double, 3> Weights;  // the log odds that something is real are w0 + w1 u + w2 v
struct Point {  // one of the things: is it real, and how much it weighs
    double u, v, real, weight;
};

// The likeliest step that keeps the last two weights above zero
static void solve(const double (&H)[3][3], const double (&q)[3], Weights& W) {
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
// The likeliest weights, where more of u or v never speaks against it. What is usual weighs as much as one thing, half
// of which is real. Newton's method, with shorter steps where a whole one goes too far
template <class At>
static void regress(size_t n, At at, const Weights& usual, Weights& W, int threads) {
    struct Place {
        double value = 0, q[3] = {}, H[3][3] = {};
        void operator+=(const Place& o) {
            value += o.value;
            for (int i = 0; i < 3; ++i) {
                q[i] += o.q[i];
                for (int j = 0; j < 3; ++j) H[i][j] += o.H[i][j];
            }
        }
    };
    auto look = [&](const Weights& w) {
        Place P = sum<Place>(n, threads, [&](size_t from, size_t to, Place& P) {
            for (size_t k = from; k < to; ++k) {
                const Point x = at(k);
                const double u = x.u, v = x.v, e = w[0] + w[1] * u + w[2] * v, z = std::exp(-std::fabs(e)),
                             p = e > 0 ? 1 / (1 + z) : z / (1 + z), d = x.weight * (x.real - p),
                             h = x.weight * p * (1 - p);
                P.value += x.weight * (x.real * e - std::max(0.0, e) - std::log1p(z));
                P.q[0] += d, P.q[1] += d * u, P.q[2] += d * v;
                P.H[0][0] += h, P.H[0][1] += h * u, P.H[0][2] += h * v, P.H[1][1] += h * u * u,
                    P.H[1][2] += h * u * v, P.H[2][2] += h * v * v;
            }
        });
        P.H[1][0] = P.H[0][1], P.H[2][0] = P.H[0][2], P.H[2][1] = P.H[1][2];
        const double p = 1 / (1 + std::exp(-w[0]));
        P.q[0] += 0.5 - p, P.H[0][0] += p * (1 - p);
        P.value += w[0] / 2 - std::max(0.0, w[0]) - std::log1p(std::exp(-std::fabs(w[0])));
        for (int i : {1, 2}) {
            const double d = usual[i] - w[i];
            P.q[i] += d, P.H[i][i] += 1, P.value -= d * d / 2;
        }
        return P;
    };
    Place P = look(W);
    for (int round = 0; round < 50; ++round) {
        Weights to = W;
        solve(P.H, P.q, to);
        Place Q = look(to);
        for (int half = 0; !(Q.value >= P.value) && half < 30; ++half) {
            for (int i = 0; i < 3; ++i) to[i] = (to[i] + W[i]) / 2;
            Q = look(to);
        }
        const double gain = Q.value - P.value;
        if (!(gain > 0)) break;
        W = to, P = Q;
        if (gain < 0.01) break;
    }
}

}  // namespace weft::rg
