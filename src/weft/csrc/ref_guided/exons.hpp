// One strand of one chromosome, as a given share of the molecules shows it: introns, stretches of exon between splice
// sites, holes in the coverage, and every molecule as a path over these stretches. Positions run in the direction of
// transcription: on the reverse strand they are negative.
#pragma once
#include "sample.hpp"

namespace weft::rg {

struct View {  // all molecules (way < 0), or one side of a division into halves
    int way = -1, side = 0;
};
struct Intron {
    int left, right;       // the exon before it ends at left, the exon after it starts at right
    float n = 0;           // NH-weighted molecules
    int single = 0;        // of these, placed uniquely
    int distinct = 0;      // different molecules
    int reach = 0;         // the longest shorter side of a read across it
    float nl = 0, nr = 0;  // molecules in all introns that share its left site, its right site
    int kl = 0, kr = 0;    // how many introns these are
    float real = 1;        // probability that it is real
};

struct Paths {  // paths over the nodes of a graph and how many molecules take them
    vector<int> node;
    vector<u32> first{0};
    vector<float> w, v;  // and how many of these are whole molecules
    size_t size() const { return w.size(); }
    int length(size_t i) const { return first[i + 1] - first[i]; }
    const int* operator[](size_t i) const { return &node[first[i]]; }
    template <class It>
    void add(It a, It b, float n, float whole = 0) {
        node.insert(node.end(), a, b);
        first.push_back(node.size());
        w.push_back(n), v.push_back(whole);
    }
    bool less(size_t a, size_t b) const {
        return std::lexicographical_compare((*this)[a], (*this)[a] + length(a), (*this)[b], (*this)[b] + length(b));
    }
};
class Tally {  // counts equal paths
    Paths P;
    vector<u32> slot = vector<u32>(1024, 0);  // 1 + number of the path, by its hash
    static u64 hash(const int* p, int n) {
        u64 h = n;
        for (int i = 0; i < n; ++i) h = mix(h ^ (u32)p[i]);
        return h;
    }

  public:
    void add(const vector<int>& p, bool whole, float fw = 1.0f) {
        const int n = p.size();
        size_t i = hash(p.data(), n) & (slot.size() - 1);
        for (; slot[i]; i = (i + 1) & (slot.size() - 1)) {
            const u32 k = slot[i] - 1;
            if (P.length(k) == n && std::equal(p.begin(), p.end(), P[k])) {
                P.w[k] += fw, P.v[k] += whole ? fw : 0.0f;
                return;
            }
        }
        P.add(p.begin(), p.end(), fw, whole ? fw : 0.0f);
        slot[i] = P.size();
        if (2 * P.size() < slot.size()) return;
        slot.assign(2 * slot.size(), 0);
        for (u32 k = 0; k < P.size(); ++k) {
            size_t j = hash(P[k], P.length(k)) & (slot.size() - 1);
            while (slot[j]) j = (j + 1) & (slot.size() - 1);
            slot[j] = k + 1;
        }
    }
    Paths sorted() const {
        vector<u32> order(P.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](u32 a, u32 b) { return P.less(a, b); });
        Paths Q;
        Q.node.reserve(P.node.size()), Q.first.reserve(P.first.size()), Q.w.reserve(P.size());
        for (u32 k : order) Q.add(P[k], P[k] + P.length(k), P.w[k], P.v[k]);
        return Q;
    }
};

class Exons {
  public:
    struct Node {
        int lo, hi;
        float first, last;  // molecules at its first and at its last base
        u8 starts, ends;  // kinds of splice sites at its borders (bit 1: an exon can end there, bit 2: start there); 0
                          // if the coverage begins or ends
        float least = 0;  // least depth inside, and where
        int at = 0;
        int hole = 0;                               // bases without coverage that were bridged
        float border = -99;                         // log odds that transcripts end or begin there
        float side[2] = {-99, -99};                 // that some end, for which the depth must fall; and that some begin
        int before = INT32_MAX, after = INT32_MIN;  // where those end that end here, and where the others begin
    };
    const Cfg& cf;
    const Fragments& F;
    const Sample& S;
    const int strand;
    const View view;
    // A place inside a stretch where whole molecules begin (0) or end (1), while others pass
    struct Site {
        float odds = -99;  // log odds that transcripts begin, or end, there
        int at = 0;
        float n = 0;              // molecules that do
        float all = 0, pass = 0;  // all that begin, or end, in the stretch or pass through it; and those that pass
    };
    struct Count {  // what the sample shows about such a place
        int side;
        double length, all, most;  // bases of the stretch; molecules; most ends in WIDE bases
        bool operator<(const Count& o) const {
            return std::tie(side, length, all, most) < std::tie(o.side, o.length, o.all, o.most);
        }
    };
    static constexpr int WIDE = 21;  // bases: the ends of the molecules of one transcript lie so close together
    static constexpr int START = -1, STOP = INT32_MAX;  // stand in a path before a start and after an end
    vector<Intron> J;                                   // sorted by left and right end
    vector<Node> N;                                     // the stretches
    Paths P;                                            // molecules over several stretches
    vector<array<float, 2>>
        inside;                   // molecules within one stretch, fragments and whole ones; only for the whole sample
    vector<array<Site, 2>> site;  // of every stretch, if there are whole molecules
    vector<array<float, 2>>
        breaks;  // chance that one that reaches the stretch begins, or ends, there because it is broken
    float breaks_at[2] = {1, 1};  // and at a given place

    Exons(const Cfg& c, const Sample& s, const Fragments& f, int strand_, View v)
        : cf(c), F(f), S(s), strand(strand_), view(v) {
        introns();
        if (!J.empty()) divide(), apart();
    }
    // a stretch between two splice sites, with the holes in it
    struct Stretch {
        int type;  // 2: no exon starts at its begin; 1: no exon ends at its end
        double length, depth, least;
        bool open = false;  // it has a reading frame without a stop codon
        double chance = 0;  // of that, in a sequence of the same composition; 0 if the sequence is not known
        bool operator<(const Stretch& o) const {
            return std::tie(type, length, depth, least, open, chance) <
                   std::tie(o.type, o.length, o.depth, o.least, o.open, o.chance);
        }
    };
    vector<Stretch> stretches() const {
        vector<Stretch> v;
        string s;
        for (size_t i = 0; i < N.size(); ++i)
            if (N[i].starts && N[i].ends) v.push_back(stretch(i, i, s));
        holes([&](size_t i, size_t j) { v.push_back(stretch(i, j, s)); });
        return v;
    }
    // An exon that may be a border is one, a border that may be an exon with a hole is one: transcripts of both kinds
    // are considered, unless one of them has a probability below 0.1
    static constexpr double SURE = 2.197;
    template <class B>
    void bridge(const B& borders) {
        string s;
        auto judge = [&](Node& n, size_t i, size_t j) {
            const Stretch all = stretch(i, j, s);
            n.border = borders.odds(all, S.length);
            for (int k : {0, 1}) {
                Stretch x = all;
                x.depth = std::max(1.0f, k ? N[j].last : N[i].first);
                n.side[k] = borders.odds(x, S.length);
            }
        };
        for (size_t i = 0; i < N.size(); ++i) {
            auto& n = N[i];
            if (!n.starts || !n.ends) continue;
            judge(n, i, i);
            n.before = std::max(n.lo + 1, std::min(n.at, n.before)),
            n.after = std::min(n.hi - 1, std::max(n.at, n.after));
        }
        vector<u8> gone(N.size(), 0);
        holes([&](size_t i, size_t j) {
            Node n = N[i];
            judge(n, i, j);
            if (n.border > SURE || n.before < INT32_MAX || N[j].after > INT32_MIN) return;  // or a gene lies there
            n.least = 0;
            n.before = n.hi, n.after = N[j].lo;
            for (size_t z = i + 1; z <= j; ++z) {
                n.hole += N[z].lo - n.hi;
                n.hi = N[z].hi;
                gone[z] = 1;
            }
            n.ends = N[j].ends, n.last = N[j].last;
            N[i] = n;
        });
        size_t w = 0;
        for (size_t i = 0; i < N.size(); ++i)
            if (!gone[i]) N[w++] = N[i];
        N.resize(w);
    }
    // Every molecule as a path. Two mates become one path if there is exactly one way of plausible length between them.
    void walk() {
        if (N.empty()) return;
        steps();
        if (view.way < 0) inside.assign(N.size(), {0, 0});
        vector<vector<int>> v;  // the paths of one molecule: several if parts of it are not in the graph
        size_t k = 0;
        auto fresh = [&] {
            if (k == v.size()) v.push_back({});
            v[k++].clear();
        };
        vector<int> mid;
        struct Mean {
            double sum = 0, n = 0;
        };
        vector<array<Mean, 2>> far(N.size());  // where molecules of several stretches begin and end
        for (size_t i = 0; i < F.size(); ++i) {
            if (!mine(i)) continue;
            int n = 0, end = 0, start = 0;  // number of parts, the gap between them
            int from = 0, till = 0;         // where the molecule begins and ends
            size_t second = 0;              // first path of the second part
            k = 0;
            parts(i, [&](const Block* b, int m) {
                if (n++)
                    second = k, start = b[0].first;
                else
                    end = b[m - 1].second;
                fresh();
                for (int z = 0; z < m; ++z) {
                    const Block t = trim(b[z], z == 0, z + 1 == m);
                    if (n == 1 && !z) from = t.first;
                    till = t.second;
                    if (z && intron(b[z - 1].second, b[z].first) < 0) fresh();
                    int x = t.first < t.second ? node(t.first) : -1;
                    if (x < 0) {
                        fresh();
                        continue;
                    }
                    for (; x < (int)N.size() && N[x].lo < t.second; ++x)
                        if (v[k - 1].empty() || v[k - 1].back() != x) v[k - 1].push_back(x);
                }
            });
            if (n == 2 && !v[second - 1].empty() && !v[second].empty()) {
                auto &x = v[second - 1], &y = v[second];
                if (x.back() == y.front()) {
                    x.insert(x.end(), y.begin() + 1, y.end());
                    y.clear();
                } else if (x.back() < y.front() && way(x.back(), y.front(), end, start, mid)) {
                    x.insert(x.end(), mid.begin(), mid.end());
                    x.insert(x.end(), y.begin(), y.end());
                    y.clear();
                }
            }
            int u = -1, w = -1;
            for (size_t z = 0; z < k; ++z)
                if (!v[z].empty()) u = u < 0 ? v[z].front() : u, w = v[z].back();
            if (u != w) {
                if (from >= N[u].lo) far[u][0].sum += from, ++far[u][0].n;
                if (till <= N[w].hi) far[w][1].sum += till, ++far[w][1].n;
            }
            if (F.whole(i) && k == 1 && v[0].size() > 1) {  // where it begins and ends is told by the others
                const float fw = F.weight(i);
                read.add(v[0].begin(), v[0].end(), fw);
                ends.push_back({from, till});
                continue;
            }
            const float fw = F.weight(i);
            for (size_t z = 0; z < k; ++z) {
                if (v[z].size() > 1)
                    tally.add(v[z], F.whole(i), fw);
                else if (v[z].size() == 1 && view.way < 0 && (from < N[v[z][0]].before || till > N[v[z][0]].after))
                    inside[v[z][0]][F.whole(i)] += fw;  // one between two exons of the stretch is of neither
            }
        }
        // a transcript goes at least as far as its molecules on average
        for (size_t u = 0; u < N.size(); ++u) {
            auto& x = N[u];
            const auto &a = far[u][0], &b = far[u][1];
            if (x.border < -SURE || x.hole) continue;
            if (a.n > 0) x.after = std::min(x.after, std::max(x.lo + 1, (int)std::ceil(a.sum / a.n)));
            if (b.n > 0) x.before = std::max(x.before, std::min(x.hi - 1, (int)std::floor(b.sum / b.n)));
        }
        sites();
    }
    vector<Count> counts() const {
        vector<Count> c;
        for (size_t u = 0; u < site.size(); ++u)
            for (int s : {0, 1})
                if (site[u][s].pass > 0) c.push_back({s, (double)N[u].hi - N[u].lo, site[u][s].all, site[u][s].n});
        return c;
    }
    // The paths of whole molecules, with the starts and ends of transcripts where they begin or end there
    template <class E>
    void finish(const E& law) {
        for (int s : {0, 1}) breaks_at[s] = law.breaks(s, WIDE);
        for (auto& n : N) breaks.push_back({(float)law.breaks(0, n.hi - n.lo), (float)law.breaks(1, n.hi - n.lo)});
        for (size_t u = 0; u < site.size(); ++u)
            for (int s : {0, 1}) {
                auto& x = site[u][s];
                x.odds = x.pass > 0 && x.n > 0 ? law.odds({s, (double)N[u].hi - N[u].lo, x.all, x.n}) : -99;
            }
        vector<int> q;
        for (size_t i = 0; i < read.size(); ++i) {
            const int* p = read[i];
            const int m = read.length(i);
            const Site &a = site[p[0]][0], &b = site[p[m - 1]][1];
            q.clear();
            if (a.odds > -SURE && std::abs(ends[i].first - a.at) <= WIDE / 2) q.push_back(START);
            q.insert(q.end(), p, p + m);
            if (b.odds > -SURE && std::abs(ends[i].second - b.at) <= WIDE / 2) q.push_back(STOP);
            tally.add(q, true, read.w[i]);
        }
        read = Paths(), ends.clear();
        P = tally.sorted();
        tally = Tally();
    }
    int intron(int l, int r) const {
        auto it = std::lower_bound(J.begin(), J.end(), Block(l, r),
                                   [](const Intron& q, const Block& k) { return Block(q.left, q.right) < k; });
        return it != J.end() && it->left == l && it->right == r ? (int)(it - J.begin()) : -1;
    }
    template <class Fn>
    void introns_at(int x, Fn fn) const {  // that use the splice site x
        for (auto it = std::lower_bound(J.begin(), J.end(), x, [](const Intron& q, int y) { return q.left < y; });
             it != J.end() && it->left == x; ++it)
            fn(*it);
        for (auto it = std::lower_bound(right.begin(), right.end(), x, [&](int j, int y) { return J[j].right < y; });
             it != right.end() && J[*it].right == x; ++it)
            fn(J[*it]);
    }

  private:
    static constexpr int GAP = 2048;  // bases: what lies in a longer hole is no exon
    Tally tally;
    Paths read;  // whole molecules, and where they begin and end
    vector<Block> ends;
    // where most of the molecules begin that begin in a stretch, and where most end
    void sites() {
        if (!read.size()) return;
        site.assign(N.size(), {});
        vector<Block> v[2];  // stretch and place
        for (size_t i = 0; i < read.size(); ++i) {
            const int m = read.length(i);
            for (int z = 0; z < m; ++z)
                for (int s : {0, 1})
                    if (z != (s ? m - 1 : 0)) ++site[read[i][z]][s].pass;
            v[0].push_back({read[i][0], ends[i].first}), v[1].push_back({read[i][m - 1], ends[i].second});
        }
        for (int s : {0, 1}) {
            for (auto& x : site) x[s].all = x[s].pass;
            auto& w = v[s];
            std::sort(w.begin(), w.end());
            for (size_t i = 0, j; i < w.size(); i = j) {
                for (j = i; j < w.size() && w[j].first == w[i].first; ++j) {}
                auto& x = site[w[i].first][s];
                x.all += j - i;
                for (size_t a = i, b = i; a < j; ++a) {
                    while (b < j && w[b].second < w[a].second + WIDE) ++b;
                    if (b - a > x.n) x.n = b - a, x.at = w[a + (b - a) / 2].second;
                }
            }
        }
    }
    vector<int> right;    // introns by their right end
    vector<int> cuts;     // all splice sites
    vector<u8> kind;      // their kinds, as in Node
    vector<int> to;       // the stretch after an intron, or -1
    vector<Block> leave;  // introns that leave a stretch, as a range of J
    struct State {
        int node, from;
        double length;
    };
    mutable vector<State> reached;
    mutable int near_cut = 0, near_node = 0;  // where the last search ended: the next one ends close by

    bool in(size_t i) const { return view.way < 0 || F.side(i, view.way) == view.side; }
    bool mine(size_t i) const { return (F.strand(i) == strand || F.strand(i) == 2) && in(i); }
    // the parts of a molecule, two if its mates do not overlap, as blocks in the direction of transcription
    template <class Fn>
    void parts(size_t i, Fn fn) const {
        const Block *a = &F.block[F.first[i]], *c = a + F.cut[i], *b = &F.block[0] + F.first[i + 1];
        if (!strand) {
            fn(a, (int)(c - a));
            if (c < b) fn(c, (int)(b - c));
            return;
        }
        Block few[16];
        vector<Block> many;
        auto turn = [&](const Block* x, const Block* y) {
            const int n = y - x;
            Block* r = few;
            if (n > 16) many.resize(n), r = many.data();
            for (int z = 0; z < n; ++z) r[z] = {-y[-1 - z].second, -y[-1 - z].first};
            fn((const Block*)r, n);
        };
        if (c < b) turn(c, b);
        turn(a, c);
    }
    // the first element of a sorted array that lies beyond x, looked for around the place of the last search
    template <class T, class Fn>
    static int beyond(const vector<T>& v, int x, int& near, Fn at) {
        const int n = v.size();
        int lo = 0, hi = n, step = 1;
        if (near < n && at(v[near]) <= x) {
            lo = near + 1;
            while (lo + step < n && at(v[lo + step]) <= x) lo += step + 1, step *= 2;
            hi = std::min(n, lo + step + 1);
        } else {
            hi = std::min(near, n);
            while (hi - step >= 0 && at(v[hi - step]) > x) hi -= step, step *= 2;
            lo = std::max(0, hi - step);
        }
        while (lo < hi) {
            const int m = (lo + hi) / 2;
            if (at(v[m]) <= x)
                lo = m + 1;
            else
                hi = m;
        }
        return near = lo;
    }
    int next_cut(int x) const {
        return beyond(cuts, x, near_cut, [](int c) { return c; });
    }
    int node(int x) const {
        const int k = beyond(N, x, near_node, [](const Node& n) { return n.lo; }) - 1;
        return k >= 0 && x < N[k].hi ? k : -1;
    }
    void introns() {
        struct Seen {
            int l, r;
            u32 key;
            int reach;
            bool several;
            float w;
            bool operator<(const Seen& o) const {
                return std::tie(l, r, key, reach, several) < std::tie(o.l, o.r, o.key, o.reach, o.several);
            }
        };
        vector<Seen> v;
        for (size_t i = 0; i < F.size(); ++i) {
            if (F.strand(i) != strand || !in(i)) continue;
            const size_t o = v.size();
            parts(i, [&](const Block* b, int m) {
                int all = 0, before = 0;
                for (int z = 0; z < m; ++z) all += b[z].second - b[z].first;
                for (int z = 0; z + 1 < m; ++z) {
                    before += b[z].second - b[z].first;
                    v.push_back({b[z].second, b[z + 1].first, F.key[i], std::min(before, all - before), F.several(i), F.weight(i)});
                }
            });
            if (v.size() < o + 2) continue;
            std::sort(v.begin() + o, v.end());  // both mates can show the same intron of the molecule
            size_t w = o;
            for (size_t z = o; z < v.size(); ++z)
                if (w > o && v[w - 1].l == v[z].l && v[w - 1].r == v[z].r)
                    v[w - 1].reach = std::max(v[w - 1].reach, v[z].reach);
                else
                    v[w++] = v[z];
            v.resize(w);
        }
        std::sort(v.begin(), v.end());
        for (size_t i = 0; i < v.size();) {
            Intron q{v[i].l, v[i].r};
            size_t j = i;
            for (; j < v.size() && v[j].l == v[i].l && v[j].r == v[i].r; ++j) {
                q.n += v[j].w;
                q.single += !v[j].several;
                q.distinct += j == i || v[j].key != v[j - 1].key;
                q.reach = std::max(q.reach, v[j].reach);
            }
            if (!S.trust.empty()) {
                const auto& t = S.trust[2 * (&F - &S.F[0]) + strand];
                const Trust k = strand ? Trust{-q.right, -q.left, 0, 0} : Trust{q.left, q.right, 0, 0};
                const auto it = std::lower_bound(t.begin(), t.end(), k);
                if (it != t.end() && it->left == k.left && it->right == k.right) q.real = it->real;
            }
            J.push_back(q);
            i = j;
        }
        const int n = J.size();
        right.resize(n);
        std::iota(right.begin(), right.end(), 0);
        std::sort(right.begin(), right.end(),
                  [&](int a, int b) { return J[a].right != J[b].right ? J[a].right < J[b].right : a < b; });
        for (int i = 0, j; i < n; i = j) {
            float s = 0;
            for (j = i; j < n && J[j].left == J[i].left; ++j) s += J[j].n;
            for (int z = i; z < j; ++z) J[z].nl = s, J[z].kl = j - i;
        }
        for (int i = 0, j; i < n; i = j) {
            float s = 0;
            for (j = i; j < n && J[right[j]].right == J[right[i]].right; ++j) s += J[right[j]].n;
            for (int z = i; z < j; ++z) J[right[z]].nr = s, J[right[z]].kr = j - i;
        }
    }
    // a read that runs a few bases past a splice site says nothing about what is there
    Block trim(Block b, bool open_left, bool open_right) const {
        if (open_left) {
            const int c = next_cut(b.first);
            if (c < (int)cuts.size() && cuts[c] - b.first < cf.D && cuts[c] < b.second && (kind[c] & 2))
                b.first = cuts[c];
        }
        if (open_right) {
            const int c = next_cut(b.second - 1) - 1;
            if (c >= 0 && b.second - cuts[c] < cf.D && cuts[c] > b.first && (kind[c] & 1)) b.second = cuts[c];
        }
        return b;
    }
    // Where genes without introns lie in the same covered sequence, the exons beside them end, or begin, before them
    void apart() {
        for (auto& g : S.alone[&F - &S.F[0]]) {
            if (g.p < 0.5 || g.track == !strand) continue;
            const int lo = strand ? -g.hi : g.lo, hi = strand ? -g.lo : g.hi;
            const int before = strand ? -g.after : g.before, after = strand ? -g.before : g.after;
            for (size_t i = std::upper_bound(N.begin(), N.end(), lo, [](int x, const Node& n) { return x < n.hi; }) -
                            N.begin();
                 i < N.size() && N[i].lo < hi; ++i) {
                auto& n = N[i];
                const bool left = n.starts && n.lo < lo, right = n.ends && n.hi > hi;  // is it beside the gene?
                if (left && (right || !n.ends)) n.before = std::min(n.before, before);
                if (right && (left || !n.starts)) n.after = std::max(n.after, after);
                if (left && !n.ends) n.hi = std::max(n.lo + 1, std::min(n.hi, before));
                if (right && !n.starts) n.lo = std::min(n.hi - 1, std::max(n.lo, after));
            }
        }
    }
    void divide() {  // the covered sequence at its splice sites
        for (auto& j : J) cuts.push_back(j.left), cuts.push_back(j.right);
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        kind.assign(cuts.size(), 0);
        auto at = [&](int x) -> u8& {
            return kind[std::lower_bound(cuts.begin(), cuts.end(), x) - cuts.begin()];
        };
        for (auto& j : J) at(j.left) |= 1, at(j.right) |= 2;
        vector<Block> B;
        int low = INT32_MAX;
        for (size_t i = 0; i < F.size(); ++i) {
            if (!mine(i)) continue;
            parts(i, [&](const Block* b, int m) {
                for (int z = 0; z < m; ++z) {
                    const Block t = trim(b[z], z == 0, z + 1 == m);
                    if (t.first < t.second) B.push_back(t), low = std::min(low, t.first);
                }
            });
        }
        radix(B, low);
        size_t k = 0;
        for (size_t i = 0; i < B.size();) {
            const int s = B[i].first;
            int e = B[i++].second;
            while (i < B.size() && B[i].first <= e) e = std::max(e, B[i++].second);
            while (k < cuts.size() && cuts[k] < s) ++k;
            int x = s;
            u8 from = k < cuts.size() && cuts[k] == s ? kind[k++] : 0;
            for (; k < cuts.size() && cuts[k] < e; ++k) {
                N.push_back({x, cuts[k], 0, 0, from, kind[k]});
                x = cuts[k];
                from = kind[k];
            }
            N.push_back({x, e, 0, 0, from, k < cuts.size() && cuts[k] == e ? kind[k] : (u8)0});
        }
        vector<Block> gap;
        for (size_t i = 0; i < F.size(); ++i) {
            if (!mine(i) || F.cut[i] == F.first[i + 1] - F.first[i]) continue;
            int n = 0, end = 0;
            parts(i, [&](const Block* b, int m) {
                if (n++ && b[0].first > end) {
                    int u = node(end - 1);
                    const int v = node(b[0].first);
                    while (u >= 0 && u < v && N[u].hi == N[u + 1].lo) ++u;
                    if (u >= 0 && u == v) gap.push_back({end, b[0].first});
                }
                end = b[m - 1].second;
            });
        }
        // a block lies on a run of stretches, and covers whole all but its first and its last
        vector<int> run(N.size() + 1, 0);
        for (auto& b : B) {
            const int u = node(b.first), v = node(b.second - 1);
            ++run[u], --run[v + 1];
            if (b.first > N[u].lo) --N[u].first;
            if (b.second < N[v].hi) --N[v].last;
        }
        int n = 0;
        for (size_t i = 0; i < N.size(); ++i) {
            n += run[i];
            N[i].first += n;
            N[i].last += n;
        }
        profile(B, gap, low);
    }
    // the least depth in every stretch; the gap between two mates in one exon counts as covered
    void profile(const vector<Block>& B, vector<Block>& gap, int low) {
        radix(gap, low);
        vector<int> end;
        end.reserve(B.size() + gap.size());
        for (auto& b : B) end.push_back(b.second);
        for (auto& b : gap) end.push_back(b.second);
        radix(end, low);
        size_t i = 0, g = 0, k = 0;
        int c = 0;
        auto to = [&](int x) {  // the depth at x
            for (; i < B.size() && B[i].first <= x; ++i) ++c;
            for (; g < gap.size() && gap[g].first <= x; ++g) ++c;
            for (; k < end.size() && end[k] <= x; ++k) --c;
        };
        for (auto& x : N) {
            to(x.lo);
            x.least = c, x.at = x.lo;
            while (true) {
                int p = x.hi;
                if (i < B.size()) p = std::min(p, B[i].first);
                if (g < gap.size()) p = std::min(p, gap[g].first);
                if (k < end.size()) p = std::min(p, end[k]);
                if (p >= x.hi) break;
                to(p);
                if (c < x.least) x.least = c, x.at = p;
            }
        }
    }
    Stretch stretch(size_t i, size_t j, string& s) const {
        Stretch x{2 * !(N[i].starts & 2) + !(N[j].ends & 1), (double)N[j].hi - N[i].lo,
                  std::max({1.0f, N[i].first, N[j].last}),
                  i < j ? 0.0 : std::max(1.0f, std::min({N[i].least, N[i].first, N[i].last}))};
        int gap = 0;
        for (size_t z = i; z < j; ++z) gap = std::max(gap, N[z + 1].lo - N[z].hi);
        s.clear();
        if (gap < GAP && !S.G.empty() && S.G.read(&F - &S.F[0], strand, N[i].lo, N[j].hi, s))
            x.open = open_frame(s, x.chance);
        return x;
    }
    // from a stretch that starts at a splice site and loses its coverage to the next one that ends at a splice site,
    // without a site in between
    template <class Fn>
    void holes(Fn fn) const {
        for (size_t i = 0; i < N.size(); ++i) {
            if (!(N[i].starts & 2) || N[i].ends) continue;
            size_t j = i;
            while (j + 1 < N.size() && !N[j].ends && !N[j + 1].starts) ++j;
            if (j > i && (N[j].ends & 1)) fn(i, j);
            i = j;
        }
    }
    void steps() {
        to.assign(J.size(), -1);
        leave.assign(N.size(), {0, 0});
        for (int i = 0, j; i < (int)J.size(); i = j) {
            for (j = i; j < (int)J.size() && J[j].left == J[i].left; ++j) {
                const int v = node(J[j].right);
                if (v >= 0 && N[v].lo == J[j].right) to[j] = v;
            }
            const int u = node(J[i].left - 1);
            if (u >= 0 && N[u].hi == J[i].left) leave[u] = {i, j};
        }
    }
    // the stretches between base x of stretch u and base y of stretch v, if there is one way only
    bool way(int u, int v, int x, int y, vector<int>& mid) const {
        auto& q = reached;
        q.clear();
        q.push_back({u, -1, (double)N[u].hi - x});
        int found = -1;
        for (size_t i = 0; i < q.size(); ++i) {
            if (q.size() > 2000) return false;  // too many ways to look at
            const State s = q[i];
            bool two = false;
            auto step = [&](int z) {
                if (z == v) {
                    if (s.length + y - N[v].lo > S.longest) return;
                    two = found >= 0;
                    found = (int)i;
                } else if (z < v && s.length + N[z].hi - N[z].lo <= S.longest) {
                    q.push_back({z, (int)i, s.length + N[z].hi - N[z].lo});
                }
            };
            if (s.node + 1 < (int)N.size() && N[s.node].hi == N[s.node + 1].lo) step(s.node + 1);
            for (int j = leave[s.node].first; j < leave[s.node].second && !two; ++j)
                if (to[j] >= 0) step(to[j]);
            if (two) return false;
        }
        if (found < 0) return false;
        mid.clear();
        for (int z = found; q[z].from >= 0; z = q[z].from) mid.push_back(q[z].node);
        std::reverse(mid.begin(), mid.end());
        return true;
    }
};

}  // namespace weft::rg
