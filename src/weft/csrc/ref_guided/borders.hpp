// Transcripts also begin and end within covered sequence, next to others, and holes in the coverage come by chance. A
// stretch between two splice sites is either an exon, where the depth varies by chance down to its least value, or a
// border: some molecules end there and others begin. Where the sample is deep, it teaches how much the depth varies
// along an exon, which lengths both have, and how many exons are coding: these have a reading frame without a stop
// codon all along, borders only by chance. So the reading frames also tell how often the library itself breaks the
// molecules of an exon at one place, or loses them there: the depth falls as at a border, but the frame goes on.
// Whole molecules tell where they begin and end themselves. By chance they do so because they are broken: how often, and
// how evenly from exon to exon, is learned, too, and more than that is a border.
#pragma once
#include "exons.hpp"
#include "regress.hpp"

namespace weft::rg {

// share of a beta distribution below x
static double beta_below(double a, double b, double x) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    if (x > (a + 1) / (a + b + 2)) return 1 - beta_below(b, a, 1 - x);
    const double front =
        std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log1p(-x)) / a;
    double c = 1, d = 1 / std::max(1e-300, 1 - (a + b) * x / (a + 1)), f = d;
    for (int m = 1; m < 10000; ++m) {
        const double m2 = 2 * m, u = m * (b - m) * x / ((a + m2 - 1) * (a + m2)),
                     v = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1));
        auto turn = [&](double k) {
            d = 1 + k * d, c = 1 + k / c;
            if (std::fabs(d) < 1e-300) d = 1e-300;
            if (std::fabs(c) < 1e-300) c = 1e-300;
            d = 1 / d;
            f *= d * c;
        };
        turn(u), turn(v);
        if (std::fabs(d * c - 1) < 1e-9) break;
    }
    return front * f;
}

class Borders {
    typedef Exons::Stretch Stretch;
    static constexpr int DEEP = 10;  // molecules: enough to show a border
    double spread = 0, reach = 0;  // logarithms: variance of the depth between places far apart in an exon, relative to
                                   // its square, and the distance over which it stays the same
    // For an intact exon there are 1 - exp(-breaks length) broken ones, and at such a share of them some molecules go
    // on
    double breaks = 1e-4, through = 0.5;
    // Whole molecules break at any base. How often they do so in an exon has a gamma distribution: the logarithms of its
    // mean, for one base, and of its shape. For those that begin (0) and that end (1) there
    struct Loss {
        double rate = std::log(1e-3), even = 0;
    } loss[2];
    Lengths exon[4], coding[4], border[4], touching[4];  // by the kinds of the splice sites at both ends
    // What one more exon, and one more border, adds to these: its length is like those of the others, a normal
    // distribution of the logarithm. So a border may have any length, but no exon has a million bases
    array<double, 128> more[2];
    void others() {
        for (int k : {0, 1}) {
            // before any is seen: exons of 150 bases, within a factor of 3; borders of 5000, within one of 10
            double n = 1, m = 4 * std::log2(k ? 5000 : 150), v = 4 * std::log2(k ? 10 : 3);
            v = v * v + m * m;
            for (auto& l : k ? border : exon)
                for (auto& x : l.h) n += x.second, m += x.second * x.first, v += x.second * x.first * x.first;
            m /= n, v = std::max(1.0, v / n - m * m);
            for (int b = 0; b < (int)more[k].size(); ++b)
                more[k][b] = std::max(1e-100, std::exp(-(b - m) * (b - m) / (2 * v)) / std::sqrt(2 * M_PI * v));
        }
    }
    double exons(const Stretch& x) const { return exon[x.type].at(x.length) + more[0][Lengths::bin(x.length)]; }
    double borders(const Stretch& x) const { return border[x.type].at(x.length) + more[1][Lengths::bin(x.length)]; }

    // log of the shape of the gamma distribution of the depth within that distance, and its derivative by reach
    double shape(double length, double* by_reach = nullptr) const {
        const double x = length * std::exp(-reach), v = -std::expm1(-x);
        if (by_reach) *by_reach = x * std::exp(-x) / v;
        return -spread - std::log(v);
    }
    // Probability of the least depth in an exon. The depth is a gamma-Poisson process: it falls below m where a
    // molecule ends that was one of m
    static double by_chance(const Stretch& x, double length, double log_shape) {
        const double c = x.depth, m = x.least, k = std::exp(log_shape), z = k / (k + c), windows = x.length / length;
        const double at = std::exp(std::lgamma(m + k) - std::lgamma(k) - std::lgamma(m + 1) + k * std::log(z) +
                                   m * std::log1p(-z)),
                     next = at * (m + k) / (m + 1) * (1 - z), below = beta_below(k, m + 1, z);
        auto above = [&](double p, double rate) {  // the depth is always greater
            p = std::max(1e-300, 1 - p);
            return p * std::exp(-windows * rate / p);
        };
        const double upper = m > 0 ? above(below - at, m * at) : 1, lower = m < c ? above(below, (m + 1) * next) : 0;
        return std::max(1e-12, upper - lower);
    }
    static double by_chance(const Stretch& x, double length, const Borders& b) {
        return x.depth > 0 ? by_chance(x, length, b.shape(x.length)) : 1;
    }
    // Probability that so many of the n whole molecules at one end of an exon come to the other one: their share has a
    // beta distribution, with the mean and the variance that the breaks make
    static double arrive(double n, double m, double length, const Loss& l) {
        const double k = std::exp(l.even), t = std::exp(l.rate) * length / k, e = std::pow(1 + t, -k),
                     v = std::max(1e-12, std::pow(1 + 2 * t, -k) - e * e), s = std::max(1e-3, e * (1 - e) / v - 1),
                     a = std::max(1e-9, e * s), b = std::max(1e-9, (1 - e) * s);
        return std::max(1e-12, std::exp(log_gamma(n + 1) - log_gamma(m + 1) - log_gamma(n - m + 1) + log_gamma(m + a) +
                                        log_gamma(n - m + b) - log_gamma(n + a + b) + log_gamma(a + b) - log_gamma(a) -
                                        log_gamma(b)));
    }
    array<double, 2> arrive(const Stretch& x) const {  // those that begin are missing at its begin, those that end at its end
        array<double, 2> p{1, 1};
        for (int k : {0, 1})
            if (x.whole[!k] > 0) p[k] = arrive(x.whole[!k], x.pass, x.length, loss[k]);
        return p;
    }
    static double orders(double depth) { return std::log(depth + 0.5) + 0.5772; }  // sum of 1/m up to it
    // Where two transcripts touch, some molecules go on from one to the other: the share of them may have any order of
    // magnitude down to 1/1000. Here: the probability that one is seen
    static double seen(double depth) { return std::min(1.0, orders(depth) / orders(1000)); }
    double touching_at(const Stretch& x) const {
        return (touching[x.type].at(x.length) + 0.5) / (border[x.type].at(x.length) + 1);
    }
    // probability that so many of them do if at such a share of places some do
    static double go_on(double depth, double least, double share) {
        const double some = share * seen(depth);
        return least > 0 ? some / (least * orders(depth)) : 1 - some;
    }
    double broken(double length) const { return -std::expm1(-breaks * length); }
    double coding_at(const Stretch& x) const {
        return (coding[x.type].at(x.length) + 0.5) / (exon[x.type].at(x.length) + 1);
    }
    double frame_exon(const Stretch& x) const {
        if (!x.chance) return 1;
        const double c = coding_at(x);
        return x.open ? c + (1 - c) * x.chance : (1 - c) * (1 - x.chance);
    }
    static double frame_border(const Stretch& x) { return !x.chance ? 1 : x.open ? x.chance : 1 - x.chance; }
    double as_exon(const Stretch& x) const { return frame_exon(x) * exons(x); }
    double as_broken(const Stretch& x) const {
        return as_exon(x) * broken(x.length) * (x.depth > 0 ? go_on(x.depth, x.least, through) : 1);
    }
    double as_border(const Stretch& x) const {
        return std::max(1e-12, frame_border(x)) * (x.depth > 0 ? go_on(x.depth, x.least, touching_at(x)) : 1) * borders(x);
    }
    // What the whole molecules say of one place where more of them begin (0), or end (1), or some do this and others that,
    // relative to an exon without such a place. Share: how often some molecules go on
    struct Ways : array<double, 3> {
        double all() const { return ((*this)[0] + (*this)[1] + (*this)[2]) / 3; }
        double at(int side) const { return side < 0 ? all() : (*this)[side]; }
    };
    static Ways ways(const Stretch& x, const array<double, 2>& p, double share) {
        double r[2] = {1, 1};
        for (int k : {0, 1})
            if (x.whole[!k] > 0) r[k] = go_on(x.whole[!k], x.pass, share) / p[k];
        return {{r[0], r[1], r[0] * r[1]}};
    }

  public:
    // log odds that it is a border, where transcripts end (0) or begin (1), or either
    double odds(const Stretch& x, double length, int side = -1) const {
        const auto p = arrive(x);
        const int k = side < 0 ? -1 : !side;
        return std::log(as_border(x) * ways(x, p, touching_at(x)).at(k) /
                        (as_exon(x) * by_chance(x, length, *this) + as_broken(x) * ways(x, p, through).at(k)));
    }
    void learn(const vector<Stretch>& all, double length, int th) {
        (void)th;
        vector<Stretch> X;
        for (auto& x : all)
            if (x.deep() >= DEEP) X.push_back(x);
        std::sort(X.begin(), X.end());  // so that sums do not depend on the order of the chromosomes
        const int m = X.size();
        spread = std::log(0.05), reach = std::log(length);
        const double prior[2] = {spread, reach}, usual = breaks;
        vector<double> p(m, 0.5), a(m), up(m), down(m), q(m), intact(m), whole(m, 0.5);
        vector<Ways> way[2] = {vector<Ways>(m), vector<Ways>(m)};  // of exons with such a place, and of borders
        for (auto& x : X) {
            const int bin = Lengths::bin(x.length);
            border[x.type].h[bin] += 1, touching[x.type].h[bin] += 0.5;
            if (x.goes_on()) exon[x.type].h[bin] += 1, coding[x.type].h[bin] += 0.5;  // one with a hole may be none
        }
        others();
        double before = -1e300, last[2] = {spread, reach};
        const Loss usual_loss;
        Loss last_loss[2];
        vector<array<double, 2>> alone(m);  // probability that whole molecules begin, and end, there by chance only
        const double h = 0.2;
        int round = 0, halved = 0;
        for (; round < 200; ++round) {
#pragma omp parallel for schedule(dynamic, 256) num_threads(th)
            for (int i = 0; i < m; ++i) {
                a[i] = by_chance(X[i], length, *this);
                const auto r = arrive(X[i]);
                way[0][i] = ways(X[i], r, through), way[1][i] = ways(X[i], r, touching_at(X[i]));
            }
            // broken ones, how many there should be, and those with molecules that go on: as if one had been seen
            double sum = 0, broke = 1, meant = breaks / usual, some = 0.5;
            Lengths e[4], c[4], b[4], t[4];
            for (int i = 0; i < m; ++i) {
                const auto& x = X[i];
                const double u = a[i] * as_exon(x), r = as_broken(x) * way[0][i].all(), v = as_border(x) * way[1][i].all(), all = u + r + v,
                             w = coding_at(x), k = broken(x.length);
                q[i] = v / all, intact[i] = u / all;
                for (int k : {0, 1}) alone[i][k] = intact[i] + (r / all) * way[0][i][!k] / (3 * way[0][i].all()) + q[i] * way[1][i][!k] / (3 * way[1][i].all());
                sum += std::log(all) - std::log((1 + k) * exons(x) + borders(x));
                const double f = seen(x.deep());
                broke += r / all, meant += (u + r) / all * k / (1 + k);
                some += r / all * (x.goes_on() ? 1 : through * (1 - f) / (1 - through * f));
                // what exons look like is learned from the intact ones
                const int bin = Lengths::bin(x.length);
                e[x.type].h[bin] += intact[i], b[x.type].h[bin] += q[i];
                c[x.type].h[bin] += intact[i] * (!x.chance ? w : x.open ? w / (w + (1 - w) * x.chance) : 0);
                const double g = touching_at(x), s = seen(x.deep());
                t[x.type].h[bin] += q[i] * (x.goes_on() ? 1 : g * (1 - s) / (1 - g * s));
            }
            if (sum < before - 1 && ++halved < 10) {  // too large a step
                spread = (spread + last[0]) / 2, reach = (reach + last[1]) / 2;
                for (int k : {0, 1})
                    loss[k] = {(loss[k].rate + last_loss[k].rate) / 2, (loss[k].even + last_loss[k].even) / 2};
                continue;
            }
            const bool done = sum - before < 1;
            before = sum, halved = 0;
            p = q, whole = intact, breaks *= broke / meant, through = some / broke;
            for (int k = 0; k < 4; ++k) exon[k] = e[k], coding[k] = c[k], border[k] = b[k], touching[k] = t[k];
            others();
            if (done) break;
            // how the depth varies: a step of Newton's method
#pragma omp parallel for schedule(dynamic, 256) num_threads(th)
            for (int i = 0; i < m; ++i) {
                const double k = shape(X[i].length);
                up[i] = X[i].depth > 0 ? by_chance(X[i], length, k + h) : 1, down[i] = X[i].depth > 0 ? by_chance(X[i], length, k - h) : 1;
            }
            double g[2] = {prior[0] - spread, prior[1] - reach}, d[3] = {1, 0, 1};
            for (int i = 0; i < m; ++i) {
                double r;
                shape(X[i].length, &r);
                const double x = std::log(down[i]), y = std::log(a[i]), z = std::log(up[i]), w = whole[i];
                const double slope = w * (z - x) / (2 * h), curve = -w * std::min(0.0, (z - 2 * y + x) / (h * h));
                g[0] -= slope, g[1] += slope * r;
                d[0] += curve, d[1] -= curve * r, d[2] += curve * r * r;
            }
            const double det = d[0] * d[2] - d[1] * d[1];
            last[0] = spread, last[1] = reach;
            spread += std::min(1.0, std::max(-1.0, (d[2] * g[0] - d[1] * g[1]) / det));
            reach += std::min(1.0, std::max(-1.0, (d[0] * g[1] - d[1] * g[0]) / det));
            // and how whole molecules break, in the same way
            struct Slope {
                double g[2][2] = {}, d[2][2] = {};
                void operator+=(const Slope& o) {
                    for (int k : {0, 1})
                        for (int z : {0, 1}) g[k][z] += o.g[k][z], d[k][z] += o.d[k][z];
                }
            };
            const Slope s = rg::sum<Slope>(m, th, [&](size_t from, size_t to, Slope& s) {
                for (size_t i = from; i < to; ++i)
                    for (int k : {0, 1}) {
                        const Stretch& x = X[i];
                        const double n = x.whole[!k], w = alone[i][k];
                        if (!(n > 0)) continue;
                        const double y = std::log(arrive(n, x.pass, x.length, loss[k]));
                        for (int z : {0, 1}) {
                            Loss l[2] = {loss[k], loss[k]};
                            for (int e : {0, 1}) (z ? l[e].even : l[e].rate) += e ? h : -h;
                            const double low = std::log(arrive(n, x.pass, x.length, l[0])), high = std::log(arrive(n, x.pass, x.length, l[1]));
                            s.g[k][z] += w * (high - low) / (2 * h), s.d[k][z] -= w * std::min(0.0, (high - 2 * y + low) / (h * h));
                        }
                    }
            });
            for (int k : {0, 1}) {
                last_loss[k] = loss[k];
                loss[k].rate += std::clamp((usual_loss.rate - loss[k].rate + s.g[k][0]) / (1 + s.d[k][0]), -1.0, 1.0);
                loss[k].even += std::clamp((usual_loss.even - loss[k].even + s.g[k][1]) / (1 + s.d[k][1]), -1.0, 1.0);
            }
        }
        double some = 0;
        for (double x : p) some += x;
        LOG("%zu stretches between splice sites, of %d deep ones %.0f are borders (%d rounds)", all.size(), m, some,
            round);
        auto of = [&](double l) {
            return 100 * broken(l) / (1 + broken(l));
        };
        LOG("the library breaks %.2f%% of the exons with 100 bases, %.2f%% of those with 1000; some molecules go on in "
            "%.0f%% of these",
            of(100), of(1000), 100 * through);
        auto part = [&](double l) {
            return coding[0].at(l) / (exon[0].at(l) + 1e-9);
        };
        auto touch = [&](double l) {
            return touching[0].at(l) / (border[0].at(l) + 1e-9);
        };
        LOG("shape of the depth in exons of 100 bases %.1f, 300 %.1f, 1000 %.1f; coding %.2f %.2f %.2f; borders of "
            "300, 1000, 3000, 10000 that touch %.2f %.2f %.2f %.2f",
            std::exp(shape(100)), std::exp(shape(300)), std::exp(shape(1000)), part(100), part(300), part(1000),
            touch(300), touch(1000), touch(3000), touch(10000));
        LOG("whole molecules begin inside an exon by chance once in %.0f bases, with a shape of %.1f from exon to exon; and end "
            "once in %.0f, with %.1f",
            std::exp(-loss[0].rate), std::exp(loss[0].even), std::exp(-loss[1].rate), std::exp(loss[1].even));
    }
};

}  // namespace weft::rg
