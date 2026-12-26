// Some of all molecules do a thing at a place: by chance, or because transcripts do. The share that chance makes
// differs from place to place. How it is spread, at how many places there is more than chance, and how much more, is
// learned together from what all of them show.
#pragma once
#include "regress.hpp"

namespace weft::rg {

// Shares: a beta distribution, and what it says of so many of all molecules
struct Shares {
    double a = 1, b = 1, one = 0;
    double mean() const { return a / (a + b); }
    void set(double a_, double b_) {
        a = a_, b = b_, one = log_gamma(a + b) - log_gamma(a) - log_gamma(b);
    }
    double operator()(double some, double all) const {
        return one + log_gamma(some + a) + log_gamma(all - some + b) - log_gamma(all + a + b);
    }
    // sums over things: the slopes and the curvature of what this says about them, by the logarithms of a and b
    struct Slope {
        double a = 0, b = 0, aa = 0, ab = 0, bb = 0;
        void operator+=(const Slope& o) { a += o.a, b += o.b, aa += o.aa, ab += o.ab, bb += o.bb; }
    };
    void look(double some, double all, double weight, Slope& s) const {
        const double d = digamma(a + b) - digamma(all + a + b), t = trigamma(a + b) - trigamma(all + a + b);
        s.a += weight * (d + digamma(some + a) - digamma(a));
        s.b += weight * (d + digamma(all - some + b) - digamma(b));
        s.aa += weight * (t + trigamma(some + a) - trigamma(a)), s.ab += weight * t;
        s.bb += weight * (t + trigamma(all - some + b) - trigamma(b));
    }
    void go(const Slope& s) {  // to likelier ones: Newton's method, or uphill where that would lead down
        const double ga = a * s.a, gb = b * s.b, haa = a * a * s.aa + ga, hab = a * b * s.ab, hbb = b * b * s.bb + gb,
                     det = haa * hbb - hab * hab;
        double da = ga, db = gb;
        if (haa < 0 && det > 0) da = (hab * gb - hbb * ga) / det, db = (hab * ga - haa * gb) / det;
        const double far = std::max(1.0, std::max(std::fabs(da), std::fabs(db)));
        set(a * std::exp(da / far), b * std::exp(db / far));
    }
    void go_a(const Slope& s) {  // the same, but b stays
        const double g = a * s.a, h = a * a * s.aa + g;
        set(a * std::exp(std::clamp(h < 0 ? -g / h : g, -1.0, 1.0)), b);
    }
};

struct TwoKinds {
    double some = 0;      // log odds that there is more than chance at a place, before anything is known about it
    Shares more, chance;  // of the molecules that do it. Where there is more than chance, a power of the share tells
                          // how often it occurs: small ones more often than large ones, but these always at times
    double odds(double n, double all) const { return some + more(n, all) - chance(n, all); }
    // at(i) is how many do it at a place, and how many there are; p[i] becomes the probability that it is no chance.
    // Before any is seen, one of so many molecules does it by chance, and any share is as likely where there is more;
    // each of these weighs as much as one place
    template <class At>
    int learn(size_t n, At at, double usual, vector<double>& p, int th) {
        usual = std::max(2.0, usual);
        chance.set(1, usual - 1), p.assign(n, 0);
        struct All {
            double value = 0, more = 0;
            Shares::Slope yes, no;
            void operator+=(const All& o) { value += o.value, more += o.more, yes += o.yes, no += o.no; }
        };
        int round = 0;
        TwoKinds last = *this;
        for (double before = -1e300; round < 200; ++round) {
            All A = sum<All>(n, th, [&](size_t from, size_t to, All& A) {
                for (size_t i = from; i < to; ++i) {
                    const auto [k, all] = at(i);
                    const double c = chance(k, all), e = some + more(k, all) - c, q = p[i] = 1 / (1 + std::exp(-e));
                    A.value += c + std::max(0.0, e) + std::log1p(std::exp(-std::fabs(e))), A.more += q;
                    more.look(k, all, q, A.yes), chance.look(k, all, 1 - q, A.no);
                }
            });
            const double lse = some > 0 ? some + std::log1p(std::exp(-some)) : std::log1p(std::exp(some));
            A.value += std::log(more.a) - more.a + chance(1, usual) + some - (n + 2) * lse;
            A.yes.a += 1 / more.a - 1, A.yes.aa -= 1 / (more.a * more.a), chance.look(1, usual, 1, A.no);
            if (A.value < before) {  // that was too far: half way back
                some = (some + last.some) / 2, more.set(std::sqrt(more.a * last.more.a), 1);
                chance.set(std::sqrt(chance.a * last.chance.a), std::sqrt(chance.b * last.chance.b));
                continue;
            }
            if (A.value - before < 0.1) break;
            before = A.value, last = *this;
            some = std::log((A.more + 1) / (n - A.more + 1)), more.go_a(A.yes), chance.go(A.no);
        }
        return round;
    }
};

}  // namespace weft::rg
