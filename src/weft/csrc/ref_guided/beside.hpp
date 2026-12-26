// How many reads an intron has beside a stronger one with N reads. A mistake takes a share of the N, which varies from
// place to place (a gamma distribution), so its reads follow a negative binomial distribution. A real one has any
// number up to N, every order of magnitude is as likely as any other.
#pragma once
#include "base.hpp"

namespace weft::rg {

class Beside {
  public:
    // Logarithms: of the real introns for every place at which there can be mistakes, of the mean share of a mistake,
    // and of the shape of the distribution of the shares
    typedef array<double, 3> Law;
    struct Pair {
        double n, N;                 // reads of the intron, and of the stronger one
        double real = 0, wrong = 0;  // how many introns with such numbers are real, and mistakes
        double odds = 0, all = 0;    // log odds that such an intron is real; log likelihood of such numbers
    };
    static void odds(vector<Pair>& P, const Law& w) {
        const double r = std::exp(w[0]), e = std::exp(w[1]), k = std::exp(w[2]);
        for (auto& p : P) {
            const double m = e * p.N, t = std::log(k / (k + m));
            const double wrong = std::lgamma(p.n + k) - std::lgamma(k) - std::lgamma(p.n + 1) + k * t +
                                 p.n * std::log(m / (k + m)),
                         real = w[0] - std::log(p.n) - std::log(digamma(p.N + 1) - digamma(1));
            const double top = std::max(real, wrong);
            p.odds = real - wrong, p.real = p.wrong = 0;
            p.all = top + std::log(std::exp(real - top) + std::exp(wrong - top)) - std::log(r - std::expm1(k * t));
        }
    }
    // The likeliest law for these, if it is like the prior one unless they say otherwise: Newton's method, with shorter
    // steps where a whole one goes too far
    static void fit(const vector<Pair>& P, const Law& prior, Law& w) {
        Slope S = slope(P, w, prior);
        for (int round = 0; round < 20; ++round) {
            double H[3][3];
            for (int j = 0; j < 3; ++j) {
                Law v = w;
                v[j] += 1e-4;
                const Slope T = slope(P, v, prior);
                for (int i = 0; i < 3; ++i) H[i][j] = (S.g[i] - T.g[i]) / 1e-4;
            }
            double gain = 0;
            for (double more = 0; more < 1e9 * (1 + P.size()); more = std::max(1.0, 4 * more)) {
                Law d;
                if (!solve(H, more, S.g, d)) continue;
                Law v = w;
                for (int i = 0; i < 3; ++i) v[i] += std::min(1.0, std::max(-1.0, d[i]));
                bound(v);
                const Slope T = slope(P, v, prior);
                if (!(T.value > S.value)) continue;
                gain = T.value - S.value, w = v, S = T;
                break;
            }
            if (gain < 0.01) break;
        }
    }
    static void bound(Law& w) {
        w[0] = std::min(20.0, std::max(-20.0, w[0]));
        w[1] = std::min(0.0, std::max(-20.0, w[1]));
        w[2] = std::min(5.0, std::max(-5.0, w[2]));
    }

  private:
    struct Slope {
        double value = 0;
        Law g{};
    };
    static Slope slope(const vector<Pair>& P, const Law& w, const Law& prior) {
        Slope S;
        const double r = std::exp(w[0]), e = std::exp(w[1]), k = std::exp(w[2]), lk = std::lgamma(k), dk = digamma(k);
        for (auto& p : P) {
            const double m = e * p.N, a = k + m, t = std::log(k / a), z = std::exp(k * t), D = r - std::expm1(k * t),
                         all = p.real + p.wrong;
            S.value += p.real * w[0] + p.wrong * (std::lgamma(p.n + k) - lk + k * t + p.n * std::log(m / a)) -
                       all * std::log(D);
            S.g[0] += p.real - all * r / D;
            S.g[1] += k / a * (p.wrong * (p.n - m) - all * z / D * m);
            S.g[2] += k * (p.wrong * (digamma(p.n + k) - dk + t + 1 - (p.n + k) / a) + all * z / D * (t + m / a));
        }
        for (int i = 0; i < 3; ++i) S.value -= (w[i] - prior[i]) * (w[i] - prior[i]) / 2, S.g[i] -= w[i] - prior[i];
        return S;
    }
    static bool solve(const double (&H)[3][3], double more, const Law& g, Law& d) {
        double h[3][4];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) h[i][j] = (H[i][j] + H[j][i]) / 2 + (i == j) * more;
            h[i][3] = g[i];
        }
        for (int i = 0; i < 3; ++i) {
            if (!(h[i][i] > 1e-9)) return false;
            for (int j = i + 1; j < 3; ++j) {
                const double f = h[j][i] / h[i][i];
                for (int k = i; k < 4; ++k) h[j][k] -= f * h[i][k];
            }
        }
        for (int i = 2; i >= 0; --i) {
            d[i] = h[i][3];
            for (int j = i + 1; j < 3; ++j) d[i] -= h[i][j] * d[j];
            d[i] /= h[i][i];
        }
        return true;
    }
};

}  // namespace weft::rg
