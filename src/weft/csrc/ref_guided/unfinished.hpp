// Not every molecule is like its transcript: some keep an intron that would have been spliced. What only such molecules show
// is no transcript.
#pragma once
#include "genes.hpp"

namespace weft::rg {

// Molecules that keep an intron can be unfinished ones. How many are is not the same everywhere: introns differ, and so do
// genes. So the other introns of its gene tell how many to expect at one: the more molecules keep these, the more keep it
class Unfinished {
    static constexpr double USUAL = 0.01;  // of the molecules, before any is seen: as if one intron had shown it
    struct Step {
        double most;   // up to this mean share at the others
        double share;  // so many are expected
    };
    vector<Step> step;  // from the largest one on
    double all = 0;     // where there are no others
    // The mean share of molecules that keep one of the others; -1 if there are none
    static double others(const Gene& g, float share) {
        const double n = (double)g.keep.size() - (share >= 0);
        return n > 0 ? std::max(0.0, std::accumulate(g.keep.begin(), g.keep.end(), 0.0) - std::max(0.0f, share)) / n : -1;
    }

  public:
    explicit Unfinished(const vector<const Gene*>& G) {
        vector<pair<double, double>> v{{0, USUAL}};  // of each main intron: the share at the others, and its own
        Sum sum;
        double n = 1;
        for (auto* g : G)
            for (float x : g->keep) {
                const double y = others(*g, x);
                if (y >= 0) v.push_back({-y, x});
                sum += x, ++n;
            }
        all = (sum + USUAL) / n;
        std::sort(v.begin(), v.end());  // of those that are alike in the first the one with the least share comes first: so they stay together
        for (auto& p : falling(v.size(), [&](int k) { return pair<double, double>(v[k].second, 1); })) step.push_back({-v[p.from].first, p.n / p.all});
        LOG("%.2f%% of the molecules keep a main intron, on average over %.0f of them; %.2f%% where none keeps another one of its gene, and up to %.2f%% elsewhere",
            100 * all, n - 1, 100 * step.back().share, 100 * step[0].share);
    }
    // The share of the molecules of a transcript that are none of these, at the intron where it is least
    double finished(const Transcript& t) const {
        double least = 1;
        for (int k = t.keep; k < t.keep + t.keeps; ++k) {
            const auto& x = t.home->kept[k];
            const double y = others(*t.home, x.share);
            const auto s = std::partition_point(step.begin() + 1, step.end(), [&](const Step& s) { return s.most >= y; });
            const double share = y < 0 ? all : s[-1].share;
            least = std::min(least, 1 - x.times * share / (1 - share));
        }
        return std::max(0.0, least);
    }
};

}  // namespace weft::rg
