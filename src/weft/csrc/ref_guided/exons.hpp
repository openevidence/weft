// One strand of one chromosome, as a given share of the molecules shows it: introns, stretches of exon between splice
// sites, holes in the coverage, and every molecule as a path over these stretches. Positions run in the direction of
// transcription: on the reverse strand they are negative.
#pragma once
#include "sweep.hpp"

namespace weft::rg {

struct View {  // all molecules (way < 0), or one side of a division into halves
    int way = -1, side = 0;
};
struct Intron {
    int left, right;       // the exon before it ends at left, the exon after it starts at right
    int n = 0;             // molecules
    int placed = 0;        // of these, those that are not here or elsewhere, as likely as not
    int distinct = 0;      // different molecules
    int reach = 0;         // the longest shorter side of a read across it
    float nl = 0, nr = 0;  // molecules in all introns that share its left site, its right site
    int kl = 0, kr = 0;    // how many introns these are
    float real = 1;        // probability that it is real
    float blind = 1;       // the same if no annotation were given
    float lasting = 1;     // see Trust
    bool own = false;
};

struct Paths {  // paths over the nodes of a graph and how many molecules take them
    vector<int> node;
    vector<u32> first{0};
    vector<float> w, v;  // and how many of these are whole molecules
    vector<array<float, 2>> share;  // how much of the fragments and of the whole ones is of this place: they can fit in others
    size_t size() const { return w.size(); }
    int length(size_t i) const { return first[i + 1] - first[i]; }
    const int* operator[](size_t i) const { return &node[first[i]]; }
    template <class It>
    void add(It a, It b, float n, float whole, array<float, 2> part) {
        node.insert(node.end(), a, b);
        first.push_back(node.size());
        w.push_back(n), v.push_back(whole), share.push_back(part);
    }
    // the same with the numbers of another one
    template <class It>
    void add(It a, It b, const Paths& o, size_t i) {
        add(a, b, o.w[i], o.v[i], o.share[i]);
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
    void add(const vector<int>& p, float many, float share, bool whole) {  // so many molecules
        const int n = p.size();
        size_t i = hash(p.data(), n) & (slot.size() - 1);
        for (; slot[i]; i = (i + 1) & (slot.size() - 1)) {
            const u32 k = slot[i] - 1;
            if (P.length(k) == n && std::equal(p.begin(), p.end(), P[k])) {
                P.w[k] += many, P.v[k] += whole * many, P.share[k][whole] += share;
                return;
            }
        }
        P.add(p.begin(), p.end(), many, whole * many, {whole ? 0 : share, whole ? share : 0});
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
        for (u32 k : order) Q.add(P[k], P[k] + P.length(k), P, k);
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
        float thin = 0;  // the same without the whole molecules
        float whole[2] = {0, 0}, pass = 0;  // of these: at its first base, at its last one, and those that go from there to there
        int hole = 0;                               // bases without coverage that were bridged
        int bare = 0, widest = 0;                   // between the stretch before it and this one: bases without coverage,
                                                    // and the longest row of them
        float border = -99;                         // log odds that transcripts end or begin there
        float side[2] = {-99, -99};                 // that some end, for which the depth must fall; and that some begin
        int before = INT32_MAX, after = INT32_MIN;  // where those end that end here, and where the others begin
    };
    const Cfg& cf;
    const Segment& G;
    Source* F;           // its molecules, while they are needed
    const Molecules* M;  // the part of them that is open
    const Sample& S;
    const int strand;
    const View view;
    static constexpr float NONE = 99;  // log odds without a doubt: no other molecule comes by
    // A place inside a stretch where whole molecules begin (0) or end (1), while others pass
    struct Site {
        float odds = -99;  // log odds that transcripts begin, or end, there
        int at = 0;               // the place, or that of most of them if there are several
        float n = 0;              // molecules that do
        float all = 0, pass = 0;  // all that begin, or end, in the stretch or pass through it; and those that pass
        int at2 = 0;              // the place where most of the others do that begin, or end, in the stretch
        float n2 = 0;
        float none = NONE;        // log odds that transcripts do so where the annotation says it, if no molecule does
        float most = 0;           // molecules at the place where most of them do, if that is more than by chance
    };
    struct Count {  // what the sample shows about such a place
        int side, chrom, strand, at;
        double length, all, pass, most;  // bases of the stretch; molecules, see Site; most ends in WIDE bases
        bool first;                      // no other place in the stretch has more
        double times;                    // the whole sample has so many times the molecules
        bool own;                        // the gene is one of its own kind, see Trust
        bool known = false;              // the annotation says that transcripts do so there; then
        double near = 0, bases = 0;      // the molecules that do so beside it, on so many bases
    };
    struct Known {  // such a place
        int at, stretch;
        float n, near, bases;  // molecules that begin, or end, there, and beside it on so many bases of the stretch
        float odds;            // log odds that transcripts do so in this sample
        bool operator<(const Known& o) const { return at < o.at; }
    };
    static constexpr int WIDE = 21;  // bases: the ends of the molecules of one transcript lie so close together
    static constexpr int BESIDE = 5 * WIDE;  // on both sides of a place: molecules that begin or end here do so by chance
    static constexpr int START = -1, STOP = INT32_MAX;  // stand in a path before a start and after an end
    vector<Intron> J;                                   // sorted by left and right end
    vector<Node> N;                                     // the stretches
    Paths P;                                            // molecules over several stretches
    vector<array<Site, 2>> site;  // of every stretch, if there are whole molecules
    vector<Known> known[2];       // by position
    vector<array<float, 2>>
        breaks;  // chance that one that reaches the stretch begins, or ends, there because it is broken
    float breaks_at[2] = {1, 1};  // and at a given place

    Exons(const Cfg& c, const Sample& s, const Segment& g, Source& f, int strand_, View v)
        : cf(c), G(g), F(&f), S(s), strand(strand_), view(v) {
        introns();
        if (!J.empty()) divide(), apart();
    }
    // a stretch between two splice sites, with the holes in it
    struct Stretch {
        int type;  // 2: no exon starts at its begin; 1: no exon ends at its end
        double length, depth, least;  // the depths are those of pairs and short reads; 0 if there are none
        double whole[2], pass;        // whole molecules at its begin, at its end, and those that pass through it
        bool open = false;            // it has a reading frame without a stop codon
        double chance = 0;  // of that, in a sequence of the same composition; 0 if the sequence is not known
        bool operator<(const Stretch& o) const {
            return std::tie(type, length, depth, least, whole[0], whole[1], pass, open, chance) <
                   std::tie(o.type, o.length, o.depth, o.least, o.whole[0], o.whole[1], o.pass, o.open, o.chance);
        }
        double deep() const { return std::max({depth, whole[0], whole[1]}); }
        bool goes_on() const { return least > 0 || pass > 0; }  // some molecules do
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
            n.border = borders.odds(all, S.piece);
            for (int k : {0, 1}) {
                Stretch x = all;
                x.depth = std::min(x.depth, std::max(1.0, (double)(k ? N[j].last - N[j].whole[1] : N[i].first - N[i].whole[0])));
                n.side[k] = borders.odds(x, S.piece, k);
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
                n.hole += N[z].bare;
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
        each([&](size_t i, double many) {
            const float share = many / M->places[i];
            int n = 0, end = 0, start = 0;  // number of parts, the gap between them
            int from = 0, till = 0;         // where the molecule begins and ends
            size_t second = 0;              // first path of the second part
            bool beyond = false;            // some of it is in no stretch at a splice site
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
                        beyond = true;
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
            if (u >= 0 && (u != w || beyond)) {
                if (from >= N[u].lo) far[u][0].sum += many * from, far[u][0].n += many;
                if (till <= N[w].hi) far[w][1].sum += many * till, far[w][1].n += many;
            }
            if (M->whole(i) && k == 1 && v[0].size() > 1) {  // where it begins and ends is told by the others
                read.add(v[0].begin(), v[0].end(), many, many, {0, share});
                ends.push_back({from, till});
                return;
            }
            for (size_t z = 0; z < k; ++z) {
                if (v[z].size() > 1) tally.add(v[z], many, share, M->whole(i));
            }
        });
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
                if (const Site& x = site[u][s]; x.n > 0) {
                    c.push_back(count(u, s, x));
                    if (!(x.pass > 0)) continue;
                    c.push_back(c.back());
                    c.back().at = x.at2, c.back().most = x.n2, c.back().first = false;
                }
        for (int s : {0, 1})
            for (auto& k : known[s])
                if (site[k.stretch][s].pass > 0) c.push_back(count(k, s));
        return c;
    }
    Count count(const Known& k, int s) const {
        Count c = count(k.stretch, s, site[k.stretch][s]);
        c.at = k.at, c.most = k.n, c.first = false, c.known = true, c.near = k.near, c.bases = k.bases;
        return c;
    }
    Count count(size_t u, int s, const Site& x) const {
        bool own = false;
        for (int site : {N[u].lo, N[u].hi}) introns_at(site, [&](const Intron& q) { own |= q.own; });
        return {s,      G.chrom, strand, x.at, (double)N[u].hi - N[u].lo, x.all,
                x.pass, x.n,     true,   view.way < 0 ? 1.0 : 2.0,        own};
    }
    // The paths of whole molecules, with the starts and ends of transcripts where they begin or end there
    template <class E>
    void finish(const E& law) {
        for (int s : {0, 1}) breaks_at[s] = law.breaks(s, WIDE);
        for (auto& n : N) breaks.push_back({(float)law.breaks(0, n.hi - n.lo), (float)law.breaks(1, n.hi - n.lo)});
        for (int s : {0, 1})
            for (auto& k : known[s]) k.odds = site[k.stretch][s].pass > 0 ? law.odds(count(k, s), S) : NONE;
        auto odds = [&](size_t u, int s, const Site& x) {  // what is said of a place that the annotation knows holds for it
            double o = x.pass > 0 && x.n > 0 ? law.odds(count(u, s, x), S) : -99;
            for (auto k = std::lower_bound(known[s].begin(), known[s].end(), Known{x.at - WIDE / 2, 0, 0, 0, 0, 0});
                 o > -99 && k != known[s].end() && k->at <= x.at + WIDE / 2; ++k)
                if (k->stretch == (int)u) o = std::max(o, (double)k->odds);
            return (float)o;
        };
        for (size_t u = 0; u < site.size(); ++u)
            for (int s : {0, 1}) {
                auto& x = site[u][s];
                x.odds = odds(u, s, x);
                if (!S.guide.empty() && x.pass > 0) x.none = law.odds(count({0, (int)u, 0, 0, 0, 0}, s), S);
                if (view.way < 0 && x.n > 0 && (x.pass > 0 ? (double)x.odds : law.odds(count(u, s, x), S)) > 0) x.most = x.n;
            }
        // Several transcripts can begin, or end, in one stretch, each at a place of its own: the next place is where most
        // of the molecules do that do so at none before it
        vector<array<bool, 2>> there(read.size(), {false, false});
        vector<End> w;
        for (int s : {0, 1}) {
            w.clear();
            for (size_t i = 0; i < read.size(); ++i) {
                const End x = end(i, s);
                if (site[x.stretch][s].odds > -SURE) w.push_back(x);
            }
            std::sort(w.begin(), w.end());
            for (size_t i = 0, j; i < w.size(); i = j) {
                const int u = w[i].stretch;
                for (j = i; j < w.size() && w[j].stretch == u; ++j) {}
                Site x = site[u][s];
                for (size_t to = j; x.odds > -SURE;) {
                    size_t k = i;
                    for (size_t z = i; z < to; ++z)
                        if (std::abs(w[z].at - x.at) <= WIDE / 2)
                            there[w[z].read][s] = true;
                        else
                            w[k++] = w[z];
                    if (k == to) break;
                    to = k, x.n = 0;
                    densest(w, i, to, x);
                    x.odds = odds(u, s, x);
                    if (x.odds > -SURE) site[u][s].n += x.n;
                }
            }
        }
        vector<int> q;
        for (size_t i = 0; i < read.size(); ++i) {
            const int* p = read[i];
            q.clear();
            if (there[i][0]) q.push_back(START);
            q.insert(q.end(), p, p + read.length(i));
            if (there[i][1]) q.push_back(STOP);
            tally.add(q, read.w[i], read.share[i][1], true);
        }
        read = Paths(), ends.clear();
        P = tally.sorted();
        tally = Tally();
    }
    // Do transcripts begin (0), or end (1), in stretch u, at the place that the annotation tells or where most molecules
    // do? Log odds, and how many molecules show it
    pair<float, float> known_at(int s, int at, int u) const {
        if (site.empty()) return {NONE, 0};
        const auto& x = site[u][s];
        const Known* k = told(s, at, u);
        return std::max(k ? pair<float, float>(k->odds, k->n) : pair<float, float>(x.none, 0), pair<float, float>(x.odds, x.n));
    }
    const Known* told(int s, int at, int u) const {  // this place, if the annotation tells it and stretch u is there
        auto k = std::lower_bound(known[s].begin(), known[s].end(), Known{at, 0, 0, 0, 0, 0});
        while (k != known[s].end() && k->at == at && k->stretch != u) ++k;
        return k != known[s].end() && k->at == at ? &*k : nullptr;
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
    Tally tally;
    Paths read;  // whole molecules, and where they begin and end
    vector<Block> ends;
    struct End {  // of a whole molecule
        int stretch, at;
        float n;
        int read;
        bool operator<(const End& o) const { return std::tie(stretch, at, n) < std::tie(o.stretch, o.at, o.n); }
    };
    End end(size_t i, int s) const {
        return {read[i][s ? read.length(i) - 1 : 0], s ? ends[i].second : ends[i].first, read.w[i], (int)i};
    }
    // the place where most of these begin, or end
    static void densest(const vector<End>& w, size_t from, size_t to, Site& x) {
        float n = 0;
        for (size_t a = from, b = from; a < to; n -= w[a++].n) {
            for (; b < to && w[b].at < w[a].at + WIDE; ++b) n += w[b].n;
            if (n <= x.n) continue;
            x.n = n;
            size_t k = a;  // the one in the middle
            for (float left = std::floor(n / 2); left >= w[k].n; ++k) left -= w[k].n;
            x.at = w[k].at;
        }
    }
    // the molecules of a stretch that begin, or end, at a place that the annotation knows, and beside it
    Known count_at(const vector<End>& w, int at, int u) const {
        Known k{at, u, 0, 0, 0, 0};
        const int from = std::max(N[u].lo, at - WIDE / 2 - BESIDE), to = std::min(N[u].hi, at + WIDE / 2 + BESIDE);
        for (auto z = std::lower_bound(w.begin(), w.end(), End{u, from, -1, 0}); z != w.end() && z->stretch == u && z->at <= to; ++z)
            (std::abs(z->at - at) <= WIDE / 2 ? k.n : k.near) += z->n;
        k.bases = std::max(0, at - WIDE / 2 - from) + std::max(0, to - at - WIDE / 2);
        return k;
    }
    // where most of the molecules begin that begin in a stretch, and where most end
    void sites() {
        if (!read.size()) return;
        site.assign(N.size(), {});
        vector<End> v[2], rest;
        for (size_t i = 0; i < read.size(); ++i)
            for (int s : {0, 1}) {
                const int m = read.length(i);
                for (int z = 0; z < m; ++z)
                    if (z != (s ? m - 1 : 0)) site[read[i][z]][s].pass += read.w[i];
                v[s].push_back(end(i, s));
            }
        for (int s : {0, 1}) {
            for (auto& x : site) x[s].all = x[s].pass;
            auto& w = v[s];
            std::sort(w.begin(), w.end());
            for (size_t i = 0, j; i < w.size(); i = j) {
                auto& x = site[w[i].stretch][s];
                for (j = i; j < w.size() && w[j].stretch == w[i].stretch; ++j) x.all += w[j].n;
                densest(w, i, j, x);
                rest.clear();
                for (size_t z = i; z < j; ++z)
                    if (std::abs(w[z].at - x.at) > WIDE / 2) rest.push_back(w[z]);
                Site y;
                densest(rest, 0, rest.size(), y);
                x.at2 = y.at, x.n2 = y.n;
            }
            if (S.guide.empty()) continue;
            const auto& edge = S.guide.on(G.chrom, strand).edge[s];
            for (auto e = std::lower_bound(edge.begin(), edge.end(), pair<int, int>(N[0].lo, INT32_MIN));
                 e != edge.end() && e->first <= N.back().hi; ++e) {
                const int at = e->first;
                if (!known[s].empty() && known[s].back().at == at) continue;
                // In the stretch where it lies; and in one that opens, or closes, a few bases from there: the molecules
                // that go on over its splice site leave no others with these bases
                int u = node(at - s);
                if (u >= 0) known[s].push_back(count_at(w, at, u));
                for (u = s ? node_before(at) : node_before(at) + 1;
                     u >= 0 && u < (int)N.size() && (s ? at - N[u].hi : N[u].lo - at) <= WIDE / 2; u += s ? -1 : 1)
                    if (s ? N[u].hi < at : N[u].lo > at) known[s].push_back(count_at(w, at, u));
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

    template <class Fn>
    void each(Fn fn) {  // of the molecules that may be of this strand, in this view
        F->each([&](const Molecules& m, size_t i) {
            M = &m;
            if (const int n = mine(m, i)) fn(i, n);
        });
    }
    int mine(const Molecules& m, size_t i) const {  // so many of its copies are
        return view.way < 0 || m.side(i, view.way) == view.side ? m.of[i][strand] : 0;
    }
    // the parts of a molecule, two if its mates do not overlap, as blocks in the direction of transcription
    template <class Fn>
    void parts(size_t i, Fn fn) const {
        const Block *a = (*M)[i], *c = a + M->cut[i], *b = a + M->blocks(i);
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
    int node_before(int x) const {  // the last one that does not open beyond x
        return beyond(N, x, near_node, [](const Node& n) { return n.lo; }) - 1;
    }
    int node(int x) const {
        const int k = node_before(x);
        return k >= 0 && x < N[k].hi ? k : -1;
    }
    void introns() {
        struct Seen {
            int l, r, reach;
            bool operator<(const Seen& o) const { return std::tie(l, r, reach) < std::tie(o.l, o.r, o.reach); }
        };
        vector<Seen> one;  // those of a molecule
        size_t many = 1 << 12;
        auto together = [&] {
            std::sort(J.begin(), J.end(),
                      [](const Intron& a, const Intron& b) { return std::tie(a.left, a.right) < std::tie(b.left, b.right); });
            size_t w = 0;
            for (auto& x : J)
                if (w && J[w - 1].left == x.left && J[w - 1].right == x.right) {
                    Intron& y = J[w - 1];
                    y.n += x.n, y.placed += x.placed, y.distinct += x.distinct, y.reach = std::max(y.reach, x.reach);
                } else {
                    J[w++] = x;
                }
            J.resize(w);
        };
        each([&](size_t i, int n) {
            if (M->strand(i) != strand) return;
            one.clear();
            parts(i, [&](const Block* b, int m) {
                int all = 0, before = 0;
                for (int z = 0; z < m; ++z) all += b[z].second - b[z].first;
                for (int z = 0; z + 1 < m; ++z) {
                    before += b[z].second - b[z].first;
                    one.push_back({b[z].second, b[z + 1].first, std::min(before, all - before)});
                }
            });
            if (one.size() > 1) std::sort(one.begin(), one.end());  // both mates can show the same intron
            for (size_t z = 0; z < one.size(); ++z)
                if (z + 1 == one.size() || one[z].l != one[z + 1].l || one[z].r != one[z + 1].r)
                    J.push_back({one[z].l, one[z].r, n, M->adrift(i) ? 0 : n, M->different(i), one[z].reach});
            if (J.size() > many) together(), many = std::max<size_t>(1 << 12, 2 * J.size());
        });
        together();
        J.shrink_to_fit();
        for (auto& q : J) {
            const auto& t = G.trust[strand];
            const Trust k = strand ? Trust{-q.right, -q.left, 0, 0} : Trust{q.left, q.right, 0, 0};
            const auto it = std::lower_bound(t.begin(), t.end(), k);
            if (it != t.end() && it->left == k.left && it->right == k.right)
                q.real = it->real, q.blind = it->blind, q.lasting = it->lasting, q.own = it->own;
            if (!q.placed) q.real /= 2, q.blind /= 2;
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
        for (auto& g : G.alone) {
            if (g.p < 0.5 || g.track == !strand || g.track == 3) continue;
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
        auto blocks = [&](Sweep& W, const Molecules& m, size_t i) {
            M = &m;
            const int many = mine(m, i);
            if (!many) return;
            parts(i, [&](const Block* b, int k) {
                for (int z = 0; z < k; ++z) {
                    const Block t = trim(b[z], z == 0, z + 1 == k);
                    if (t.first < t.second) W.add(strand ? -t.second : t.first, strand ? -t.first : t.second, many);
                }
            });
        };
        // The stretches along the chromosome; those that lie at no splice site are only gaps between the others
        const int n = cuts.size();
        auto cut = [&](int k) {
            return strand ? -cuts[n - 1 - k] : cuts[k];
        };
        auto type = [&](int k) {
            return strand ? kind[n - 1 - k] : kind[k];
        };
        int depth = 0, from = 0, first = 0, end = 0, k = 0;
        u8 left = 0;
        int bare = 0, widest = 0;  // since the last one
        auto add = [&](int to, u8 right) {
            const int gap = N.empty() ? 0 : from - end;
            bare += gap, widest = std::max(widest, gap), end = to;
            if (!left && !right) return;
            N.push_back({from, to, (float)first, (float)depth, left, right});
            N.back().bare = bare, N.back().widest = widest, bare = widest = 0;
        };
        Sweep::over(*F, blocks, [&](int x, int in, int out) {
            const int after = depth + in - out;
            for (; k < n && cut(k) < x; ++k)
                if (depth) add(cut(k), type(k)), from = cut(k), left = type(k), first = depth;
            const u8 here = k < n && cut(k) == x ? type(k) : 0;
            if (depth && (!after || here)) add(x, here);
            if (after && (!depth || here)) from = x, left = here, first = after;
            depth = after, k += here > 0;
        });
        N.shrink_to_fit();
        if (strand) {
            std::reverse(N.begin(), N.end());
            for (auto& x : N) {
                std::swap(x.lo, x.hi), std::swap(x.first, x.last), std::swap(x.starts, x.ends);
                x.lo = -x.lo, x.hi = -x.hi;
            }
            for (size_t i = N.size(); i-- > 1;) N[i].bare = N[i - 1].bare, N[i].widest = N[i - 1].widest;
        }
        // Whole molecules at both ends of every stretch
        bool some = false, others = false;  // are there any? And others?
        if (S.whole) each([&](size_t i, float many) {
            (M->whole(i) ? some : others) = true;
            if (!M->whole(i)) return;
            parts(i, [&](const Block* b, int k) {
                for (int z = 0; z < k; ++z) {
                    const Block t = trim(b[z], z == 0, z + 1 == k);
                    for (int x = t.first < t.second ? node(t.first) : -1; x >= 0 && x < (int)N.size() && N[x].lo < t.second; ++x) {
                        const bool from = t.first <= N[x].lo, to = t.second >= N[x].hi;
                        N[x].whole[0] += from * many, N[x].whole[1] += to * many, N[x].pass += (from && to) * many;
                    }
                }
            });
        });
        least(blocks, &Node::least, true);
        if (some && others) least(blocks, &Node::thin, false);
        for (auto& x : N)
            if (!some) x.thin = x.least;
    }
    // The least depth in every stretch, of all molecules or without the whole ones; the gap between two mates in one of them
    // counts as covered
    template <class Fn>
    void least(Fn blocks, float Node::*to, bool all) {
        for (auto& x : N) x.*to = INFINITY;
        size_t j = 0;
        int since = 0, depth = 0;
        auto run = [&](int a, int b) {  // of equal depth
            while (j < N.size() && a < b) {
                Node& x = N[strand ? N.size() - 1 - j : j];
                const int lo = strand ? -x.hi : x.lo, hi = strand ? -x.lo : x.hi;
                if (lo >= b) return;
                const int s = std::max(a, lo), e = std::min(b, hi);
                if (s < e && (strand ? depth <= x.*to : depth < x.*to)) {
                    x.*to = depth;
                    if (all) x.at = strand ? -e : s;
                }
                j += e == hi || hi <= a, a = std::max(a, e);
            }
        };
        Sweep::over(
            *F,
            [&](Sweep& W, const Molecules& m, size_t i) {
                if (!all && m.whole(i)) return;
                blocks(W, m, i);
                const int many = m.gap(i) ? mine(m, i) : 0;
                if (!many) return;
                int parts_ = 0, last = 0;
                parts(i, [&](const Block* b, int k) {
                    if (parts_++ && b[0].first > last) {
                        int u = node(last - 1);
                        const int v = node(b[0].first);
                        while (u >= 0 && u < v && N[u].hi == N[u + 1].lo) ++u;
                        if (u >= 0 && u == v)
                            W.add(strand ? -b[0].first : last, strand ? -last : b[0].first, many);
                    }
                    last = b[k - 1].second;
                });
            },
            [&](int x, int in, int out) {
                if (depth || !all) run(since, x);
                depth += in - out, since = x;
            });
    }
    Stretch stretch(size_t i, size_t j, string& s) const {
        const Node &a = N[i], &b = N[j];
        const float first = a.first - a.whole[0], last = b.last - b.whole[1];
        Stretch x{2 * !(a.starts & 2) + !(b.ends & 1), (double)b.hi - a.lo, std::max(first, last),
                  i < j ? 0 : std::min({a.thin, first, last}), {a.whole[0], b.whole[1]}, i < j ? 0 : a.pass};
        s.clear();
        if (!S.G.empty() && S.G.read(G.chrom, strand, N[i].lo, N[j].hi, s))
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
            int gap = 0;
            for (size_t z = i; z < j; ++z) gap = std::max(gap, N[z + 1].widest);
            if (j > i && (N[j].ends & 1) && gap < Molecules::GAP) fn(i, j);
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
