// Molecules that do not tell their strand lie on either one. Where genes of both strands lie, the introns of these tell
// together with the depth how many are of the one and of the other: neither gets those that the other one must have.
#pragma once
#include "sweep.hpp"

namespace weft::rg {

class Sides {
    struct Step {
        int from;
        float many, all;  // from here to the next one: so many molecules must be of a strand; so many can be on average
    };
    vector<Step> step[2];

    static auto at(const vector<Step>& v, int x) {  // the one with this place
        return std::upper_bound(v.begin(), v.end(), x, [](int y, const Step& z) { return y < z.from; }) - 1;
    }
    // Of so many molecules, those that go on where the depth falls to this. A gene may end there, and what is left can be of
    // another one: the deeper it fell, the likelier
    static double onward(double n, double depth) { return depth < n ? depth * depth / n : n; }
    // Between two splice sites of a strand there are as many molecules as introns bring to the first one, as far as they go
    // on; or as many as introns take away at the second one, seen from there. Others pass a site: those that are left over
    // there. If only one side has any left, they can be too many by chance or because the depth changes along a gene: only
    // those count that are more than the ones that did not pass
    template <class From>
    static vector<Step> look(From& M, const vector<Trust> (&all)[2], int strand, bool& untold) {
        struct Site {
            int at;
            double come = 0, leave = 0;
        };
        struct Low {
            int from;
            double depth, before;  // the least one from the first site on, or up to the second one; bases before it
        };
        struct Gap {  // what lies after a site
            vector<Low> down, up, other;  // and at the sites of the other strand, where the depth changes
            double in = 0, out = 0;  // molecules at both of its ends
            double through() const { return up.empty() ? 0 : up[0].depth; }
        };
        vector<Site> site{{INT32_MIN}};
        {
            std::map<int, Site> s;
            for (auto& x : all[strand]) {
                const double n = (double)x.reads * x.real;
                s[x.right].come += n, s[x.left].leave += n;
            }
            for (auto& x : s) site.push_back({x.first, x.second.come, x.second.leave});
        }
        vector<int> others;
        for (auto& x : all[!strand]) others.push_back(x.left), others.push_back(x.right);
        std::sort(others.begin(), others.end());
        const int n = site.size();
        vector<Gap> gap(n);
        int g = 0, since = INT32_MIN;
        size_t next = 0;
        double depth = 0, bases = 0;
        auto run = [&](int to) {  // of equal depth
            while (since < to) {
                for (; next < others.size() && others[next] <= since; ++next)
                    if (others[next] == since) gap[g].other.push_back({since, depth, bases});
                const int end = std::min({to, g + 1 < n ? site[g + 1].at : to, next < others.size() ? others[next] : to});
                auto &down = gap[g].down, &up = gap[g].up;
                Low x{since, depth, bases};
                if (down.empty() || depth < down.back().depth) down.push_back(x);
                for (; !up.empty() && up.back().depth >= depth; up.pop_back()) x.from = up.back().from, x.before = up.back().before;
                up.push_back(x), bases += depth * ((double)end - since), since = end;
                g += g + 1 < n && since == site[g + 1].at;
            }
        };
        Sweep::over(
            M,
            [&](Sweep& W, const Molecules& m, size_t i) {
                if (m.strand(i) == 1 - strand) return;
                untold |= m.strand(i) == 2;
                for (int k = 0; k < m.blocks(i); ++k) W.add(m[i][k].first, m[i][k].second, m.copies[i]);
            },
            [&](int x, int in, int out) { run(x), depth += in - out; });
        for (int k = 1; k < n; ++k)
            gap[k].in = std::max(0.0, onward(gap[k - 1].in, gap[k - 1].through()) - site[k].leave) + site[k].come;
        for (int k = n - 1; k > 0; --k)
            gap[k - 1].out = std::max(0.0, onward(gap[k].out, gap[k].through()) - site[k].come) + site[k].leave;
        vector<Step> v;
        double before = 0;
        auto put = [&](int from, double many, double sum) {
            if (!v.empty()) v.back().all = (sum - before) / ((double)from - v.back().from);
            v.push_back({from, (float)many, 0}), before = sum;
        };
        for (int k = 0; k < n; ++k) {
            const auto &down = gap[k].down, &up = gap[k].up;
            const double in = gap[k].in, out = gap[k].out, both = std::min(onward(in, gap[k].through()), onward(out, gap[k].through())),
                         left = in - (site[k].come > 0 ? 0 : site[k].leave),
                         right = k + 1 < n ? out - (site[k + 1].leave > 0 ? 0 : site[k + 1].come) : 0;
            vector<Low> at(gap[k].other);
            const size_t sites = at.size();
            for (auto* w : {&down, &up}) at.insert(at.end(), w->begin(), w->end());
            std::inplace_merge(at.begin() + sites, at.begin() + sites + down.size(), at.end(), [](const Low& a, const Low& b) { return a.from < b.from; });
            std::inplace_merge(at.begin(), at.begin() + sites, at.end(), [](const Low& a, const Low& b) { return a.from < b.from; });
            size_t i = 0, j = 0, z = 0;
            for (size_t a = 0; a < at.size(); ++a) {
                if (a && at[a].from == at[a - 1].from) continue;
                for (; i < down.size() && down[i].from <= at[a].from;) ++i;
                for (; j < up.size() && up[j].from <= at[a].from;) ++j;
                const double many = std::max({both, 0.0, onward(left, i ? down[i - 1].depth : 0), onward(right, j ? up[j - 1].depth : 0)});
                const bool other = z < sites && gap[k].other[z].from == at[a].from;
                for (; z < sites && gap[k].other[z].from == at[a].from;) ++z;
                // small changes do not matter
                if (a && !other && (many > 0) == (v.back().many > 0) && std::fabs(many - v.back().many) < many / 8) continue;
                put(at[a].from, many, at[a].before);
            }
        }
        if (since > INT32_MIN) put(since, 0, bases);
        v.shrink_to_fit();
        return v;
    }

    // How many of these molecules can be of a strand. Where it is a matter of chance, it falls the same way every time, and
    // for the mirror image of all the other way round
    array<u32, 2> count(const Molecules& M, size_t i, int D, int chromosome) const {
        const u32 n = M.copies[i];
        const Block* b = M[i];
        const int k = M.blocks(i), lo = b[0].first, hi = b[k - 1].second;
        // the least number along it; if it runs a few bases past a splice site, this says nothing about what is there
        const int off = std::min(D, (hi - lo - 1) / 2);
        double must[2] = {INFINITY, INFINITY}, can[2] = {INFINITY, INFINITY};
        for (int j = 0; j < k; ++j) {
            const int from = std::max(b[j].first, lo + off), to = std::min(b[j].second, hi - off);
            if (from >= to) continue;
            for (int s : {0, 1})
                for (auto x = at(step[s], from); x != step[s].end() && x->from < to; ++x)
                    must[s] = std::min(must[s], (double)x->many), can[s] = std::min(can[s], (double)x->all);
        }
        const double both = must[0] + must[1];
        if (!(both > 0) || !std::isfinite(both)) return {n, n};
        const u64 left = mix(lo), right = mix(chromosome - hi), inner = mix(b[0].second - lo) + mix(hi - b[k - 1].first);
        double by = (mix(left + right + inner) >> 11) * 0x1p-53;
        if (left > right) by = 1 - by;
        // the depth changes along a gene: only if there are more than twice as many as it takes, the rest can be of either one
        auto others = [&](int s) { return std::min(n, (u32)(n * must[!s] / std::max(both, can[!s] - both) + (s ? by : 1 - by))); };
        return {n - others(0), n - others(1)};
    }

  public:
    // Works out for the molecules of a segment how many can be of each strand
    static void tell(Segment& G, int D, int chromosome, bool owned) {
        if (G.trust[0].empty() || G.trust[1].empty()) return;
        Sides both;
        {
            Source M(G);
            bool untold = false;
            both.step[0] = look(M, G.trust, 0, untold);
            if (!untold) return;
            both.step[1] = look(M, G.trust, 1, untold);
        }
        for (auto& x : G.part) {
            Molecules M(owned);
            x.open(M);
            for (size_t i = 0; i < M.size(); ++i)
                if (M.strand(i) == 2) M.of[i] = both.count(M, i, D, chromosome);
            x = Coded(M, false);
        }
    }
};

}  // namespace weft::rg
