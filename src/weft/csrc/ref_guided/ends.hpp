// Whole molecules show where transcripts begin and end. But many are broken, or were copied in part only, and end
// anywhere. So a place where some end while others pass is the end of a transcript only if more do than molecules break
// elsewhere. How often they break, how much that differs from place to place, and how many such ends there are is
// learned from the sample.
#pragma once
#include "borders.hpp"

namespace weft::rg {

class Ends {
    typedef Exons::Count Count;
    static constexpr int DEEP = 10;  // molecules: enough to show an end
    // logarithms: breaks per molecule and base; shape of the gamma distribution of this rate over places; ends of
    // transcripts per base
    struct Law {
        double rate = std::log(1e-3), shape = 0, ends = std::log(1e-4);
    };
    Law law[2];

    static double orders(double n) { return std::log(n + 0.5) + 0.5772; }  // sum of 1/m up to it
    // at the end of a transcript the share of the molecules may have any order of magnitude
    static double real(const Count& x) { return std::min(1 / orders(x.all), 1 / orders(1000)) / x.most; }
    static double prior(const Count& x, const Law& l) { return -std::expm1(-std::exp(l.ends) * x.length); }
    // the most molecules that break within WIDE bases, somewhere in the stretch
    static double broken(const Count& x, const Law& l) {
        const double k = std::exp(l.shape), z = k / (k + std::exp(l.rate) * Exons::WIDE * x.all),
                     places = std::max(1.0, x.length / Exons::WIDE);
        const double a = x.most > 0 ? beta_below(k, x.most, z) : 0, b = beta_below(k, x.most + 1, z);
        return std::max(1e-12, std::pow(b, places) - std::pow(a, places));
    }

  public:
    // chance that a molecule begins (0), or ends (1), within so many bases because it is broken
    double breaks(int side, double bases) const { return -std::expm1(-std::exp(law[side].rate) * bases); }
    // chance that a molecule is not broken on so many bases before its end, and after its beginning
    double unbroken(double before, double after) const {
        return std::exp(-std::exp(law[0].rate) * before - std::exp(law[1].rate) * after);
    }
    double odds(const Count& x) const {
        const Law& l = law[x.side];
        const double p = prior(x, l);
        return std::log(p * real(x)) - std::log((1 - p) * broken(x, l));
    }
    void learn(const vector<Count>& all, int th) {
        (void)th;
        // alike ones are counted together
        auto round_ = [](double x, int steps) {
            return x <= 2 * steps ? x : std::round(std::exp2(std::round(std::log2(x) * steps) / steps));
        };
        std::map<Count, double> bins;
        for (auto& x : all)
            if (x.all >= DEEP) bins[{x.side, round_(x.length, 4), round_(x.all, 8), round_(x.most, 16)}] += 1;
        for (int side : {0, 1}) {
            vector<pair<Count, double>> X;
            for (auto& x : bins)
                if (x.first.side == side) X.push_back(x);
            const int m = X.size();
            Law& l = law[side];
            const Law first = l;
            vector<double> q(m), y(m);
            auto fit = [&](const Law& a) {  // log likelihood of the places that are no ends, and of the prior
#pragma omp parallel for schedule(dynamic, 64) num_threads(th)
                for (int i = 0; i < m; ++i) y[i] = (1 - q[i]) * X[i].second * std::log(broken(X[i].first, a));
                double s = -0.5 * ((a.rate - first.rate) * (a.rate - first.rate) +
                                   (a.shape - first.shape) * (a.shape - first.shape));
                for (double z : y) s += z;
                return s;
            };
            double before = -1e300;
            int round = 0;
            for (; round < 200; ++round) {
                double sum = 0, found = 1, bases = std::exp(-first.ends);
                vector<double> a(m);
#pragma omp parallel for schedule(dynamic, 64) num_threads(th)
                for (int i = 0; i < m; ++i) a[i] = broken(X[i].first, l);
                for (int i = 0; i < m; ++i) {
                    const Count& x = X[i].first;
                    const double p = prior(x, l),
                                 u = x.most > 0 ? p * real(x) : p * (1 - std::min(1.0, orders(x.all) / orders(1000))),
                                 v = (1 - p) * a[i];
                    q[i] = u / (u + v);
                    sum += X[i].second * std::log(u + v);
                    const double z = std::exp(l.ends) * x.length;
                    found += X[i].second * q[i] * (z > 1e-9 ? z / -std::expm1(-z) : 1), bases += X[i].second * x.length;
                }
                if (sum - before < 1) break;
                before = sum;
                l.ends = std::log(found / bases);
                for (double Law::* w : {&Law::rate, &Law::shape}) {  // a step of Newton's method
                    const double h = 0.1;
                    Law up = l, down = l;
                    up.*w += h, down.*w -= h;
                    const double f = fit(l), g = fit(up), e = fit(down), slope = (g - e) / (2 * h),
                                 curve = (g - 2 * f + e) / (h * h);
                    double step = std::min(1.0, std::max(-1.0, curve < 0 ? -slope / curve : slope > 0 ? 1 : -1));
                    for (Law t = l; std::fabs(step) > 1e-3; step /= 2) {
                        t.*w = l.*w + step;
                        if (fit(t) >= f) {
                            l = t;
                            break;
                        }
                    }
                }
            }
            double some = 0, places = 0;
            for (int i = 0; i < m; ++i) some += q[i] * X[i].second, places += X[i].second;
            LOG("where transcripts %s inside exons: %.0f of %.0f places; molecules break every %.0f bases, shape %.2f "
                "(%d rounds)",
                side ? "end" : "begin", some, places, std::exp(-l.rate), std::exp(l.shape), round);
        }
    }
};

}  // namespace weft::rg
