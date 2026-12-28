// Transcripts as paths: molecules that agree with a path vote on how it goes on, longer agreements override shorter
// ones. For every transcript, what the molecules say about it is put down as evidence.
#pragma once
#include "genes.hpp"

namespace weft::rg {

struct Draft {  // a transcript while its gene is worked on
    vector<Block> exon;
    vector<int> intron;  // as numbers in the exon graph
    vector<Block> path;  // runs of neighbouring stretches of the locus, first and last
    Evidence x;
    bool piece = false;          // of a path
    double seed = 0, depth = 0;  // molecules on its seed; mean over its introns of those that agree with it all along
    double length = 0;
    float part = 1;      // least share of the molecules at a place
    float around = 0;    // and how many molecules there are at that place
    float real = 1;      // probability that all its introns are real, and the ends at which it was cut
    float blind = 1;     // what of this would be left if the annotation did not hold it
    float strength = 0;  // molecules
    float fit = 0;       // molecules that agree with it all along and end where it does
    float kept = 0;              // see Transcript, and Gene
    vector<Gene::Kept> keeps;
    float whole = 0, full = 0;           // molecules, see Transcript
    bool begins = false, stops = false;  // where whole molecules begin, or end, while others pass
    bool foreign = false;                // see Transcript
    bool told = false;                   // only the annotation suggests it
    bool helped = false;                 // without the annotation one of its introns would be taken for a mistake
    double shown = 1;                    // then the probability that they show it nevertheless
    double needed = 1;                   // see Transcript
    int said[2] = {0, 0};                // see there; and so many molecules begin, or end, there
    float many[2] = {0, 0};
};

// Concentration of the Ewens sampling law that expects T kinds among C + 1 molecules: the number of molecules that a
// longer context needs before its votes outweigh the shorter one
static double diversity(double C, int T) {
    double lo = -14, hi = 30;
    for (int i = 0; i < 40; ++i) {
        const double m = (lo + hi) / 2, a = std::exp(m);
        (a * (digamma(a + C + 1) - digamma(a)) < T ? lo : hi) = m;
    }
    return std::exp((lo + hi) / 2);
}

// Paths of molecules by their first stretch, as a trie: sorted paths with cumulative weights; a position in the trie is
// a range of the sorted list and a depth
struct Trie {
    Paths q;
    vector<double> cw{0};
    vector<pair<int, int>> at;  // at[node] = range of paths that start there
    void build(Paths&& sorted, int n) {
        q = std::move(sorted);
        for (float w : q.w) cw.push_back(cw.back() + w);
        at.assign(n, {0, 0});
        for (int i = 0; i < (int)q.size();) {
            int j = i;
            while (j < (int)q.size() && q[j][0] == q[i][0]) ++j;
            at[q[i][0]] = {i, j};
            i = j;
        }
    }
    int val(int i, int d) const { return d < q.length(i) ? q[i][d] : -1; }
    int bound(int lo, int hi, int d, int x) const {  // first path with more than x at depth d
        while (lo < hi) {
            const int m = (lo + hi) / 2;
            if (val(m, d) <= x)
                lo = m + 1;
            else
                hi = m;
        }
        return lo;
    }
};

class Locus {  // the transcripts of one connected part of an exon graph
  public:
    vector<Draft> T;
    vector<Gene::Spliced> spliced;
    vector<float> unfinished;  // see Gene
    // nodes: its stretches in order; paths: molecules over them
    Locus(const Exons& e, vector<int>&& nodes, Paths&& paths) : E(&e), Q(std::move(paths)), id(std::move(nodes)), n(id.size()) {
        for (int i : id) breaks.push_back(i < 0 ? array<float, 2>{e.breaks_at[0], e.breaks_at[1]} : e.breaks[i]);
    }
    void solve() {
        init();
        splicing();
        vector<int> order(step.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return step[a].n != step[b].n ? step[a].n > step[b].n : a < b; });
        for (int e : order) {
            const Step& s = step[e];
            const bool end = !real(s.u) || !real(s.v);
            if (!(s.intron < 0 ? passed[s.u] : used[e]))
                grow({s.u, s.v}, s.n, end ? site(s.u, s.v).all : std::max(node(s.u).last, node(s.v).first),
                     s.intron < 0 ? node(s.v).lo : NOWHERE);
        }
        // molecules that no transcript explains yet
        order.clear();
        for (int f = 0; f < (int)Q.size(); ++f)
            if (Q.length(f) > 2) order.push_back(f);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return Q.w[a] != Q.w[b] ? Q.w[a] > Q.w[b] : a < b; });
        for (int f : order) {
            const vector<int> q(Q[f], Q[f] + Q.length(f));
            if (!told(introns(runs(q)), node(q[0]).lo, node(q.back()).hi)) grow(q, Q.w[f], Q.w[f], NOWHERE);
        }
        cut();
        annotated();
        for (auto& t : T) look_up(t);
        compare();
        take();
    }
    Gene kept() const {
        Gene G;
        G.chrom = E->G.chrom, G.strand = E->strand, G.segment = &E->G - &E->S.segment[0], G.keep = unfinished;
        G.node.reserve(n);
        for (int i = 0; i < n; ++i) G.node.push_back({node(i).lo, node(i).hi});
        G.spliced = spliced;
        size_t runs = 0;
        for (auto& t : T) runs += t.path.size();
        G.run.reserve(runs), G.T.reserve(T.size());
        for (auto& t : T) {
            Transcript k;
            k.x = t.x, k.run = G.run.size(), k.runs = t.path.size();
            k.lo = E->strand ? -t.exon.back().second : t.exon[0].first;
            k.hi = E->strand ? -t.exon[0].first : t.exon.back().second;
            k.depth = t.depth, k.length = t.length, k.real = t.real, k.kept = t.kept, k.whole = t.whole, k.full = t.full;
            k.keep = G.kept.size(), k.keeps = t.keeps.size(), G.kept.insert(G.kept.end(), t.keeps.begin(), t.keeps.end());
            k.begins = t.begins, k.stops = t.stops, k.foreign = t.foreign, k.told = t.told, k.helped = t.helped;
            k.blind = t.blind, k.shown = t.shown, k.needed = t.needed;
            std::copy(t.said, t.said + 2, k.said);
            G.run.insert(G.run.end(), t.path.begin(), t.path.end());
            G.T.push_back(k);
        }
        return G;
    }

  private:
    void take() {  // what every transcript gets if the molecules are divided among all of them
        Division D(n, breaks);
        for (auto& t : T) D.add(t.path.data(), t.path.size(), t.begins, t.stops, E->S.places(t.length));
        for (size_t f = 0; f < Q.size(); ++f) D.count(Q[f], Q.length(f), Q.w[f] - Q.v[f], Q.v[f]);
        D.solve(1, E->S.wholes, 100);
        const vector<double> needed = D.needed([&](int r) { return T[r].x[evidence::KNOWN] != 0; });
        for (size_t r = 0; r < T.size(); ++r) {
            T[r].needed = needed[r];
            const double n = D.part[0][r] + D.part[1][r];
            T[r].x[evidence::TAKES] = lg(n), T[r].whole = D.part[1][r], T[r].full = D.full[r];
            // whole molecules with all its introns: one is as likely a mistake as not, and every further one halves that
            if (T[r].told) T[r].shown *= 1 - std::exp2(-D.complete[r]);
            if (T[r].x[evidence::KNOWN] == 0 && n < SOME) T[r].shown = 0;  // others explain all that suggests it
        }
    }
    static constexpr int NOWHERE = INT32_MIN;
    typedef vector<Block> Runs;  // a path: runs of neighbouring stretches, that is exons, each by its first and last
    struct Step {
        int u, v, intron;  // intron: -1 for a step within an exon; or the number of a start or an end
        double n;
        int from, to;  // the molecules that take it, in eat
    };
    // One half of a path, from its seed to its end, in a numbering of the stretches in which paths go up
    struct Arm {
        Runs run;
        double cost = 0;                 // -log of the probability of all its choices
        vector<pair<int, double>> hole;  // stretches with a bridged hole, and the same from there on
    };
    struct Path {
        Runs run;
        Arm arm[2];       // down and up
        double n, depth;  // the seed: molecules, and depth of the place
        int past;         // the splice site that it reads past
        // Of the annotation, not from the votes: where it begins and ends; log odds that it does so in this sample, and
        // the molecules that do
        bool told = false;
        int ends[2];
        pair<float, float> known[2];
    };
    // The locus in the direction of transcription and against it. What a path did at a stretch is kept: another one
    // that has come the same way, as far as any molecule reaches back, goes on in the same way.
    struct Side {
        Trie trie;
        vector<int> begin;               // steps ahead of a stretch: next[begin[u]] ..
        vector<pair<int, double>> next;  // to where, and how many molecules
        vector<u8> joins;                // several steps lead to it
        struct Mark {
            int path = -1, run = 0, reach = 0;  // reach: stretches back to the start of the longest molecule
            double cost = 0;                    // of its choices from here on
        };
        vector<Mark> mark;
    };
    const Exons* E;
    Paths Q;  // different paths of molecules
    vector<array<float, 2>> breaks;  // chance that a whole molecule begins, or ends, in a stretch because it is broken
    vector<int> id;
    int n, longest = 0;  // stretches of the locus, and of the longest molecule
    vector<Step> step;   // sorted by u and v
    vector<int> out;     // steps from a stretch: out[u] .. out[u + 1]
    Side side[2];
    vector<double> pass, pass_share,
        thin;                    // molecules that go on to the next stretch, as a share of the depth there; depth
    vector<int> holes, holed;    // stretches where transcripts can end; bases of holes before a stretch
    vector<pair<int, int>> eat;  // molecule, and where in its path
    vector<vector<int>> found;   // introns of the accepted transcripts
    std::unordered_map<int, vector<pair<int, int>>> by;  // where an intron occurs in them
    vector<u8> used, passed;  // introns, and steps within exons, that lie on an accepted transcript
    vector<Path> whole;
    std::map<vector<int>, int> known;  // the transcript with these introns
    // the first and the last node of the locus stand for the starts and ends of transcripts that whole molecules show
    bool real(int i) const { return id[i] >= 0; }
    const Exons::Node& node(int i) const {
        static const Exons::Node none[2] = {{INT32_MIN / 2, INT32_MIN / 2, 0, 0, 0, 0},
                                            {INT32_MAX / 2, INT32_MAX / 2, 0, 0, 0, 0}};
        return real(i) ? E->N[id[i]] : none[i > 0];
    }
    const Exons::Site& site(int u, int v) const {
        return real(u) ? E->site[id[u]][1] : E->site[id[v]][0];
    }  // of a step
    // a start or an end as a number, beyond those of the introns; and where the exons beside a step meet it
    int code(int u, int v) const { return E->J.size() + (real(u) ? 2 * id[u] + 1 : 2 * id[v]); }
    int from(int c) const { return c < (int)E->J.size() ? E->J[c].right : E->N[(c - E->J.size()) / 2].lo; }
    int till(int c) const { return c < (int)E->J.size() ? E->J[c].left : E->N[(c - E->J.size()) / 2].hi; }
    bool adjacent(int u, int v) const { return node(u).hi == node(v).lo; }
    // can a transcript end inside this stretch?
    bool open(int i) const { return node(i).border > -Exons::SURE; }
    int turn(int d, int u) const { return d ? n - 1 - u : u; }

    void init() {
        struct Take {
            int u, v, f, i;
        };
        vector<Take> t;
        t.reserve(Q.node.size());
        for (int f = 0; f < (int)Q.size(); ++f) {
            longest = std::max(longest, Q.length(f));
            for (int i = 0; i + 1 < Q.length(f); ++i) t.push_back({Q[f][i], Q[f][i + 1], f, i});
        }
        std::sort(t.begin(), t.end(), [](const Take& a, const Take& b) {
            return std::tie(a.u, a.v, a.f, a.i) < std::tie(b.u, b.v, b.f, b.i);
        });
        eat.reserve(t.size());
        out.assign(n + 1, 0);
        pass.assign(n, 1e18), pass_share.assign(n, 1), thin.assign(n, 0), holed.assign(n + 1, 0);
        for (int i = 0; i < n; ++i) {
            thin[i] = node(i).hole ? std::min(node(i).first, node(i).last) : node(i).least;
            holed[i + 1] = holed[i] + node(i).hole;
            if (open(i)) holes.push_back(i);
        }
        for (size_t i = 0; i < t.size();) {
            const int u = t[i].u, v = t[i].v, from = i;
            double s = 0;
            for (; i < t.size() && t[i].u == u && t[i].v == v; ++i) {
                s += Q.w[t[i].f];
                eat.push_back({t[i].f, t[i].i});
            }
            ++out[u + 1];
            const bool on = adjacent(u, v);
            if (on) pass[u] = s, pass_share[u] = s / std::max(node(u).last, node(v).first);
            const bool end = !real(u) || !real(v);
            step.push_back({u, v, on ? -1 : end ? code(u, v) : E->intron(node(u).hi, node(v).lo), s, from, (int)i});
            if (on || end) continue;
            const double near = std::max({s, (double)node(u).last, (double)node(v).first});
            // the other sample has any depth; an annotated intron was shown by others already
            const Intron& J = E->J[step.back().intron];
            const Block at = E->strand ? Block(-J.right, -J.left) : Block(J.left, J.right);
            const bool shown = E->S.guide.shows(E->G.chrom, E->strand, at);
            const double p = shown ? 1 : J.real * visible((s + 0.5) / (near + 0.5));
            const double sure = shown ? 1 : 1 - std::exp2(-std::sqrt(s * std::max(1, J.distinct)));
            spliced.push_back({u, v, (float)p, (float)s, (float)near, (float)sure});
        }
        for (int i = 0; i < n; ++i) out[i + 1] += out[i];
        used.assign(step.size(), 0);
        passed.assign(n, 0);
        for (int d = 0; d < 2; ++d) {
            Side& X = side[d];
            vector<int> into(n, 0);
            X.begin.assign(n + 1, 0), X.joins.assign(n, 0), X.mark.assign(n, {}), X.next.resize(step.size());
            for (auto& s : step) ++X.begin[turn(d, d ? s.v : s.u) + 1], ++into[turn(d, d ? s.u : s.v)];
            for (int i = 0; i < n; ++i) X.begin[i + 1] += X.begin[i], X.joins[i] = into[i] > 1;
            vector<int> at(X.begin.begin(), X.begin.end() - 1);
            for (auto& s : step) X.next[at[turn(d, d ? s.v : s.u)]++] = {turn(d, d ? s.u : s.v), s.n};
        }
        // the same paths backwards
        Paths r;
        r.node.reserve(Q.node.size());
        vector<int> q;
        for (size_t f = 0; f < Q.size(); ++f) {
            q.clear();
            for (int i = Q.length(f); i-- > 0;) q.push_back(turn(1, Q[f][i]));
            r.add(q.begin(), q.end(), Q, f);
        }
        vector<int> order(Q.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return r.less(a, b); });
        Paths s;
        s.node.reserve(r.node.size());
        for (int f : order) s.add(r[f], r[f] + r.length(f), r, f);
        side[0].trie.build(Paths(Q), n);
        side[1].trie.build(std::move(s), n);
    }
    // molecules that go on from a stretch to the next one without a splice
    double on(int u) const { return u >= 0 && u + 1 < n && pass[u] < 1e17 ? pass[u] : 0; }
    // the strongest intron that begins, or ends, at a splice site
    const Intron* strongest(int site, bool begins) const {
        const Intron* s = nullptr;
        E->introns_at(site, [&](const Intron& x) {
            if ((begins ? x.left : x.right) == site && (!s || x.n > s->n)) s = &x;
        });
        return s;
    }
    int at(int x) const {  // the stretch with this base
        int lo = 0, hi = n;
        while (hi - lo > 1) {
            const int m = (lo + hi) / 2;
            (node(m).lo <= x ? lo : hi) = m;
        }
        return lo;
    }
    // The share of the molecules at both sites of a main intron that keep it; -1 if it is none
    double keep(const Intron& x) const {
        if (strongest(x.left, true) != &x || strongest(x.right, false) != &x) return -1;
        const double a = on(at(x.left - 1)), b = on(at(x.right) - 1);
        return x.nl > a && x.nr > b ? (a + b) / (a + b + x.nl + x.nr) : -1;
    }
    void splicing() {
        for (auto& s : step) {
            const double x = s.intron < 0 || !real(s.u) || !real(s.v) ? -1 : keep(E->J[s.intron]);
            if (x >= 0) unfinished.push_back(x);
        }
    }
    int find(int u, int v) const {
        for (int e = out[u]; e < out[u + 1]; ++e)
            if (step[e].v == v) return e;
        return -1;
    }
    Runs runs(const vector<int>& q) const {
        Runs r{{q[0], q[0]}};
        for (size_t i = 1; i < q.size(); ++i)
            if (adjacent(q[i - 1], q[i]))
                r.back().second = q[i];
            else
                r.push_back({q[i], q[i]});
        return r;
    }
    vector<int> introns(const Runs& r) const {
        vector<int> c;
        for (size_t i = 0; i + 1 < r.size(); ++i) c.push_back(step[find(r[i].second, r[i + 1].first)].intron);
        return c;
    }
    // Is it a part of an accepted transcript? Not if one of its end exons reaches past the splice site at which the
    // accepted one goes on.
    bool told(const vector<int>& c, int lo, int hi) const {
        if (c.empty()) return true;
        auto it = by.find(c[0]);
        if (it == by.end()) return false;
        for (auto& x : it->second) {
            const auto& a = found[x.first];
            const size_t o = x.second, m = c.size();
            if (o + m > a.size() || !std::equal(c.begin(), c.end(), a.begin() + o)) continue;
            if (m == a.size()) return true;
            if (o > 0 && lo < from(a[o - 1]) - E->cf.D) continue;
            if (o + m < a.size() && hi > till(a[o + m]) + E->cf.D) continue;
            return true;
        }
        return false;
    }
    // Has the path q come to stretch u, in its run r, in the same way as the one that left the mark?
    bool same(const Runs& q, int u, int reach, const Side::Mark& m, int d) const {
        if (m.path < 0) return false;
        const Runs& o = whole[m.path].arm[d].run;
        int r = q.size() - 1, s = m.run, need = std::max(reach, m.reach);
        while (true) {
            const int a = u - q[r].first + 1, b = u - o[s].first + 1;
            if (a >= need && b >= need) return true;
            if (a != b || !r || !s) return false;
            need -= a;
            if (q[--r].second != o[--s].second) return false;
            u = q[r].second;
        }
    }
    // A vote for an end counts as far as it is one
    double sure_end(int d, int u, int v) const {
        u = turn(d, u), v = turn(d, v);
        return real(v) ? 1 : 1 / (1 + std::exp(-(double)(d ? site(v, u) : site(u, v)).odds));
    }
    // The molecules that agree with a path as far as it has come
    struct Front {
        struct Agree {  // a range of the trie; and the places where paths come together before they began
            int lo, hi, depth, since;
        };
        vector<Agree> act, still;
        int joins = 0;
        void come(const Side& X, int u) {  // to the next stretch
            const Trie& t = X.trie;
            joins += X.joins[u];
            still.clear();
            for (auto& x : act) {
                const int a = t.bound(x.lo, x.hi, x.depth, u - 1), b = t.bound(a, x.hi, x.depth, u);
                if (a < b) still.push_back({a, b, x.depth + 1, x.since});
            }
            act.swap(still);
            if (t.at[u].first < t.at[u].second) act.push_back({t.at[u].first, t.at[u].second, 1, joins});
        }
    };
    struct Vote {
        int over, to;
        double n;
        bool operator<(const Vote& o) const { return std::tie(over, to, n) < std::tie(o.over, o.to, o.n); }
    };
    vector<Vote> vote;  // these three are used at one fork after the other
    vector<pair<int, double>> count;
    vector<double> pr;
    // Where a path goes on from stretch u: the molecules that agree with it vote; the longer they agree, that is over
    // more places where paths come together, the more their vote counts. The likeliest way, or the given one, and its
    // probability
    pair<int, double> fork(const Front& F, int d, int u, int given = -1) {
        const Side& X = side[d];
        const Trie& t = X.trie;
        vote.clear();
        for (auto& x : F.act)
            for (int a = t.bound(x.lo, x.hi, x.depth, -1); a < x.hi;) {
                const int y = t.val(a, x.depth), b = t.bound(a, x.hi, x.depth, y);
                vote.push_back({F.joins - x.since, turn(d, y), sure_end(d, u, y) * (t.cw[b] - t.cw[a])});
                a = b;
            }
        if (vote.empty())
            for (int e = X.begin[u]; e < X.begin[u + 1]; ++e)
                vote.push_back({0, turn(d, X.next[e].first), sure_end(d, u, X.next[e].first) * X.next[e].second});
        if (given >= 0 && std::none_of(vote.begin(), vote.end(), [&](const Vote& v) { return v.to == given; }))
            vote.push_back({0, given, 0});
        std::sort(vote.begin(), vote.end());
        count.clear();
        double all = 0;
        for (auto& v : vote) {
            size_t z = 0;
            while (z < count.size() && count[z].first != v.to) ++z;
            if (z == count.size()) count.push_back({v.to, 0});
            count[z].second += v.n;
            all += v.n;
        }
        if (count.size() == 1) return {count[0].first, 1};
        // from all votes to those with the longest agreement, each a prior for the next
        const double al = diversity(all, count.size());
        pr.assign(count.size(), 1.0 / count.size());
        for (size_t a = 0; a < vote.size();) {
            double c = 0;
            for (auto& x : count) c += x.second;
            for (size_t z = 0; z < pr.size(); ++z) pr[z] = (count[z].second + al * pr[z]) / (c + al);
            for (const int over = vote[a].over; a < vote.size() && vote[a].over == over; ++a)
                for (auto& x : count)
                    if (x.first == vote[a].to) x.second -= vote[a].n;
        }
        int to = count[0].first;
        double best = -1;
        for (size_t z = 0; z < pr.size(); ++z)
            if (given >= 0 ? count[z].first == given
                           : pr[z] > best + 1e-9 || (pr[z] > best - 1e-9 && count[z].first < to))
                best = pr[z], to = count[z].first;
        return {to, std::min(1.0, best)};
    }
    // Follow the path to its end and on, at every fork by the votes
    void extend(Arm& A, int d, int path) {
        struct Choice {
            int u, run, reach;
            double cost;
        };
        vector<Choice> chosen;
        Side& X = side[d];
        Runs& q = A.run;
        Front F;
        int u = q[0].first;
        for (size_t r = 0;;) {
            F.come(X, u);
            if (u < q[r].second || r + 1 < q.size()) {  // on the way that is given
                u = u < q[r].second ? u + 1 : q[++r].first;
                continue;
            }
            if (X.begin[u] == X.begin[u + 1]) break;
            const int reach = F.act.empty() ? 0 : F.act[0].depth;
            const auto& m = X.mark[u];
            if (same(q, u, reach, m, d)) {
                const Arm& o = whole[m.path].arm[d];
                q.back().second = o.run[m.run].second;
                q.insert(q.end(), o.run.begin() + m.run + 1, o.run.end());
                A.cost = m.cost;
                for (auto& h : o.hole)
                    if (h.first >= u) A.hole.push_back(h);
                break;
            }
            const auto [to, sure] = fork(F, d, u);
            chosen.push_back({u, (int)r, reach, -std::log(sure)});
            const bool on = d ? adjacent(to, turn(d, u)) : adjacent(u, to);
            u = turn(d, to);
            if (on)
                q[r].second = u;
            else
                q.push_back({u, u}), ++r;
        }
        std::reverse(A.hole.begin(), A.hole.end());
        for (size_t i = chosen.size(); i-- > 0;) {
            const auto& c = chosen[i];
            A.cost += c.cost;
            X.mark[c.u] = {path, c.run, c.reach, A.cost};
            if (open(turn(d, c.u))) A.hole.push_back({c.u, A.cost});
        }
        std::reverse(A.hole.begin(), A.hole.end());
    }
    // Is it in the annotation? The reads must then speak for themselves where no other one there shares an intron
    void look_up(Draft& t) const {
        if (E->S.guide.empty()) return;
        const auto& K = E->S.guide.on(E->G.chrom, E->strand);
        vector<Block> x;
        for (int i : t.intron) x.push_back({E->J[i].left, E->J[i].right});
        const int k = K.find(x.data(), x.size());
        if (k < 0) return;
        for (int i : t.intron) {
            const Intron& J = E->J[i];
            if (K.many({J.left, J.right}) >= 2) continue;
            t.blind *= J.real > 0 ? J.blind / J.real : 0;
            t.helped |= J.blind < (J.placed ? 0.5 : 0.25);  // half of it, if it may as well be elsewhere
        }
        t.x[evidence::KNOWN] = t.told ? -1 : 1;
        // It begins and ends where the annotation says, unless at least twice as many molecules, and two, do so elsewhere
        for (int s : {0, 1}) {
            pair<float, i64> best(-1, 0);  // most molecules, and then nearest to where they are
            int at = 0;
            for (u32 i = K.from[k]; i < K.from[k + 1]; ++i) {
                const int a = s ? K.span[i].second : K.span[i].first;
                const auto* p = E->told(s, a, id[outwards(s, s ? t.path.back().first : t.path[0].second, a)]);
                const pair<float, i64> now(p ? p->n : 0, -std::llabs((i64)a - t.said[s]));
                if (now > best) best = now, at = a;
            }
            if (t.many[s] < 2 * (best.first + 1) || -best.second <= Exons::WIDE / 2) t.said[s] = at;
        }
    }
    // -log of the probability that a path goes the given way, in one direction: molecules are followed from one of its
    // stretches on, and vote from a later one
    double follow(const vector<int>& q, int d, int from, int votes) {
        Front F;
        double cost = 0;
        for (int i = from; i + 1 < (int)q.size(); ++i) {
            F.come(side[d], q[i]);
            if (i >= votes) cost -= std::log(std::max(1e-300, fork(F, d, q[i], turn(d, q[i + 1])).second));
        }
        return cost;
    }
    // The transcripts of the annotation all of whose introns the molecules show, each from the intron that fewest do
    void annotated() {
        if (E->S.guide.empty()) return;
        const auto& K = E->S.guide.on(E->G.chrom, E->strand);
        vector<int> q;
        for (int e = 0; e < (int)step.size(); ++e) {
            if (step[e].intron < 0 || !real(step[e].u) || !real(step[e].v)) continue;
            const Intron& J = E->J[step[e].intron];
            const Block x(J.left, J.right);
            for (auto p = K.find(x, 0); p != K.place.end() && p->intron == x && !p->number; ++p) {
                Path P;
                int seed = e;
                if (!way(K, p->of, e, P, seed)) continue;
                q.clear();
                for (auto& r : P.run)
                    for (int i = r.first; i <= r.second; ++i) q.push_back(i);
                const int at = std::find(q.begin(), q.end(), step[seed].u) - q.begin(), last = q.size() - 1;
                P.arm[0].cost = follow(q, 0, at, at + 1);
                std::reverse(q.begin(), q.end());
                for (int& i : q) i = turn(1, i);
                P.arm[1].cost = follow(q, 1, std::max(0, last - at - longest), last - at);
                P.n = step[seed].n, P.past = NOWHERE, P.told = true;
                P.depth = std::max(node(step[seed].u).last, node(step[seed].v).first);
                describe(P, P.run[0].first, P.run.back().second);
            }
        }
    }
    bool goes_on(int u) const { return u + 1 < n && real(u + 1) && adjacent(u, u + 1) && find(u, u + 1) >= 0; }
    int outwards(int s, int u, int at) const {  // the stretch where an exon begins (0), or ends (1), that reaches from u to there
        if (s)
            while (goes_on(u) && node(u + 1).lo < at) ++u;
        else
            while (u > 0 && real(u - 1) && node(u - 1).hi > at && goes_on(u - 1)) --u;
        return u;
    }
    // The stretches in which transcript k of the annotation begins and ends, if its first and its last intron lie beside
    // these; and what speaks for that. Of several such transcripts the ends count for which most speaks
    Block edges(const Guide::Strand& K, int k, const Block between, Path& P) const {
        Block ends = between;
        for (u32 i = K.from[k]; i < K.from[k + 1]; ++i)
            for (int s : {0, 1}) {
                const int at = s ? K.span[i].second : K.span[i].first, u = outwards(s, s ? between.second : between.first, at);
                const auto k_ = E->known_at(s, at, id[u]);
                if (i > K.from[k] && (k_.first < P.known[s].first || (k_.first == P.known[s].first && (s ? at <= P.ends[1] : at >= P.ends[0]))))
                    continue;
                P.known[s] = k_, P.ends[s] = at, (s ? ends.second : ends.first) = u;
            }
        return ends;
    }
    // The path of transcript k of the annotation; e: its first step over an intron. False if the molecules do not show all
    // of it
    bool way(const Guide::Strand& K, int k, int e, Path& P, int& seed) const {
        const Block* x = K.introns(k);
        const int first = step[e].u;
        for (int i = 1; i < K.length(k); ++i) {
            int v = step[e].v;
            const int from = v;
            while (node(v).hi < x[i].first && goes_on(v)) ++v;
            if (node(v).hi != x[i].first) return false;
            for (e = out[v]; e < out[v + 1]; ++e)
                if (step[e].intron >= 0 && real(step[e].v) && E->J[step[e].intron].right == x[i].second) break;
            if (e == out[v + 1]) return false;
            P.run.push_back({from, v});
            if (step[e].n < step[seed].n) seed = e;
        }
        const int last = step[e].v;
        const Block ends = edges(K, k, {first, last}, P);
        P.run.insert(P.run.begin(), {ends.first, first}), P.run.push_back({last, ends.second});
        P.ends[0] = std::max(P.ends[0], node(ends.first).lo), P.ends[1] = std::min(P.ends[1], node(ends.second).hi);
        return true;
    }
    // molecules that take a step of a path, in or after its run r, and agree with it all along
    double agree(int e, const Runs& q, int r) const {
        double s = 0;
        for (int k = step[e].from; k < step[e].to; ++k) {
            const int f = eat[k].first, i = eat[k].second, m = Q.length(f);
            const int* x = Q[f];
            bool ok = true;
            for (int z = i, a = r; ok && z > 0; --z) {
                if (x[z] > q[a].first)
                    ok = x[z - 1] == x[z] - 1 && adjacent(x[z - 1], x[z]);
                else if (a > 0)
                    ok = x[z - 1] == q[--a].second;
                else
                    ok = adjacent(x[z - 1], x[z]) || !real(x[z - 1]);
            }
            for (int z = i + 1, a = r + (x[z] > q[r].second); ok && z + 1 < m; ++z) {
                if (x[z] < q[a].second)
                    ok = x[z + 1] == x[z] + 1 && adjacent(x[z], x[z + 1]);
                else if (a + 1 < (int)q.size())
                    ok = x[z + 1] == q[++a].first;
                else
                    ok = adjacent(x[z], x[z + 1]) || !real(x[z + 1]);
            }
            if (ok) s += Q.w[f];
        }
        return s;
    }
    // From a seed with m molecules at a place of the given depth; past: the splice site that the seed reads past
    void grow(const vector<int>& seed, double m, double depth, int past) {
        Path P;
        P.n = m, P.depth = depth, P.past = past;
        const int k = whole.size();
        P.arm[0].run = runs(seed);
        extend(P.arm[0], 0, k);
        // the way back starts within the first arm, as far as a molecule can reach
        const Runs& down = P.arm[0].run;
        Runs& up = P.arm[1].run;
        int left = longest;
        for (auto& x : down) {
            const int l = std::min(left, x.second - x.first + 1);
            if (l > 0) up.push_back({turn(1, x.first + l - 1), turn(1, x.first)});
            left -= l;
        }
        std::reverse(up.begin(), up.end());
        extend(P.arm[1], 1, k);
        size_t r = 0;
        while (turn(1, seed[0]) > up[r].second) ++r;  // the run with the start of the seed
        for (size_t i = up.size(); i-- > r;) P.run.push_back({turn(1, up[i].second), turn(1, up[i].first)});
        P.run.back().second = down[0].second;
        P.run.insert(P.run.end(), down.begin() + 1, down.end());
        for (size_t i = 0; i < P.run.size(); ++i) {
            std::fill(passed.begin() + P.run[i].first, passed.begin() + P.run[i].second, 1);
            if (i) used[find(P.run[i - 1].second, P.run[i].first)] = 1;
        }
        const vector<int> c = introns(P.run);
        const int first = P.run[0].first, last = P.run.back().second;
        const bool old = told(c, node(first).lo, node(last).hi);
        whole.push_back(std::move(P));
        if (old) return;
        for (int z = 0; z < (int)c.size(); ++z) by[c[z]].push_back({(int)found.size(), z});
        found.push_back(c);
        fresh.push_back(k);
        describe(whole[k], first, last);
    }
    vector<int> fresh;  // the paths that are new transcripts
    // -log of the probability of the choices before a stretch: an end of the path or one with a hole
    double before(const Path& P, int u) const {
        if (u == P.run[0].first) return 0;
        if (u == P.run.back().second) return P.arm[1].cost + P.arm[0].cost;
        for (auto& h : P.arm[1].hole)
            if (h.first == turn(1, u)) return h.second;
        for (auto& h : P.arm[0].hole)
            if (h.first == u) return P.arm[1].cost + P.arm[0].cost - h.second;
        return P.arm[1].cost;
    }
    // The stretches from .. to of a path as a transcript. If they are not all, it begins or ends at a hole within the
    // stretch.
    void describe(const Path& P, int from, int to) {
        const bool left = from > P.run[0].first, right = to < P.run.back().second;
        Draft t;
        t.piece = left || right;
        t.begins = !real(from), t.stops = !real(to);
        size_t a = 0;
        while (P.run[a].second < from || !real(P.run[a].first)) ++a;
        for (size_t r = a; r < P.run.size() && P.run[r].first <= to && real(P.run[r].first); ++r)
            t.path.push_back({std::max(from, P.run[r].first), std::min(to, P.run[r].second)});
        const int m = t.path.size() - 1;
        double least = 1e18, sum = 0, own = 1e18, sum_own = 0, through = 1e18, through_s = 1, dip = 1e18, share = 1,
               distinct = 1e18, odds = 1e18, most = 0, beside = 1, hole = 0, whole_ = 1, ends = 20, inner = -20,
               reach = 1e18, lasting = 0;
        int weakest = -1;
        auto keeps = [&](const Intron& x, double times) {
            t.keeps.push_back({(float)times, (float)keep(x)}), t.kept = std::max(t.kept, (float)times);
        };
        for (int i = 0; i <= m; ++i) {
            const int x = t.path[i].first, y = t.path[i].second;
            const int lo = left && x == from ? node(x).after
                           : !i && t.begins  ? site(0, x).at
                           : !i && P.told    ? P.ends[0]
                                             : node(x).lo,
                      hi = right && y == to    ? node(y).before
                           : i == m && t.stops ? site(y, n - 1).at
                           : i == m && P.told  ? P.ends[1]
                                               : node(y).hi;
            t.exon.push_back({lo, hi});
            t.length += hi - lo;
            hole += holed[y + 1] - holed[x];
            for (auto h = std::lower_bound(holes.begin(), holes.end(), x); h != holes.end() && *h <= y; ++h) {
                const auto& q = node(*h);
                if (q.hole) odds = std::min(odds, -(double)q.border);
                auto sure = [](double odds) {
                    return 1 / (1 + std::exp(-odds));
                };
                auto place = [&](double share, double depth) {
                    if (share < t.part || !t.around) t.part = share, t.around = depth;
                    whole_ = std::min(whole_, share);
                };
                if (left && *h == from) {  // molecules that begin here, and others that come through
                    place((q.last - q.least + 0.5) / (q.last + 0.5), q.last);
                    t.real *= sure(q.side[1]), ends = std::min(ends, (double)q.side[1]);
                } else if (right && *h == to) {
                    place((q.first - q.least + 0.5) / (q.first + 0.5), q.first);
                    t.real *= sure(q.side[0]), ends = std::min(ends, (double)q.side[0]);
                } else if (*h > (t.begins ? t.path[0].first : from) && *h < (t.stops ? t.path[m].second : to)) {
                    const double most_ = std::max(q.first, q.last);
                    place(1 - sure(q.border) * (1 - (q.least + 0.5) / (most_ + 0.5)), most_);
                    inner = std::max(inner, (double)q.border);
                }
            }
            for (int s : {0, 1})  // does it begin, and end, where the annotation says so?
                if (P.told && (s ? i == m : !i) && P.known[s].first < Exons::NONE) {
                    const auto& q = E->site[id[s ? y : x]][s];
                    const double odds = P.known[s].first, share = (P.known[s].second + 0.5) / (q.all + 0.5);
                    if (share < t.part || !t.around) t.part = share, t.around = q.all;
                    t.real /= 1 + std::exp(-odds), ends = std::min(ends, odds), own = std::min(own, (double)P.known[s].second);
                }
            if (!E->site.empty() &&
                x < y) {  // how many come as far as this path, if none is known to begin or end there?
                if (!i && !left && !t.begins) reach = std::min(reach, agree(find(x, x + 1), P.run, a));
                if (i == m && !right && !t.stops) reach = std::min(reach, agree(find(y - 1, y), P.run, a + m));
            }
            for (int z = x; z <= y && !E->site.empty(); ++z)  // where whole molecules begin or end, while others pass
                for (int s : {0, 1}) {
                    const auto& q = E->site[id[z]][s];
                    if (q.odds < -Exons::SURE) continue;
                    if (s ? i == m && z == y && t.stops : !i && z == x && t.begins) {
                        const int e = s ? find(z, n - 1) : find(0, z);
                        const double o = agree(e, P.run, s ? a + m : a - 1);
                        const double share = (q.n + 0.5) / (q.all + 0.5);
                        if (share < t.part || !t.around) t.part = share, t.around = q.all;
                        t.real *= 1 / (1 + std::exp(-(double)q.odds)), ends = std::min(ends, (double)q.odds);
                        own = std::min(own, o);
                    } else if (s ? z < y || i < m : z > x || i) {
                        const double b = 1 / (1 + std::exp(-(double)q.odds)),
                                     share = 1 - b * (1 - (q.all - q.n + 0.5) / (q.all + 0.5));
                        if (share < t.part || !t.around) t.part = share, t.around = q.all;
                        inner = std::max(inner, (double)q.odds);
                    }
                }
            for (int z = x + (x == from); z <= y - (y == to); ++z) dip = std::min(dip, thin[z]);
            for (int z = x; z < y; ++z) {
                through = std::min(through, pass[z]);
                if (pass[z] < 1e17 && (pass_share[z] < t.part || !t.around))
                    t.part = pass_share[z], t.around = pass[z] / pass_share[z];
            }
            for (int z = x; z < y; ++z) through_s = std::min(through_s, pass_share[z]);
            for (int z = x; z < y; ++z) {
                if (!on(z)) continue;
                const int site = node(z).hi;
                if (node(z).ends & 1) {
                    const Intron* s = strongest(site, true);
                    const bool all =
                        s && s->right <= hi;  // else it ends in the intron, or at another splice site there
                    if (s && (all || i == m)) {
                        double k = on(z);
                        for (int v = z + 1; v < y && node(v).hi <= s->right; ++v)
                            if (node(v).hi == s->right && on(v)) k = std::min(k, on(v));
                        keeps(*s, s->nl / k);
                    }
                }
                if (node(z).ends & 2 && !i) {
                    const Intron* s = strongest(site, false);
                    if (s && s->left < lo) keeps(*s, s->nr / on(z));
                }
            }
            if (i == m) break;
            const int e = find(y, t.path[i + 1].first);
            const double c = step[e].n, o = agree(e, P.run, a + i);
            const Intron& J = E->J[step[e].intron];
            t.intron.push_back(step[e].intron);
            t.real *= J.real / J.lasting, lasting = std::max(lasting, (double)J.lasting), t.foreign |= J.own;
            const double near = std::max({1.0, o, (double)node(y).last, (double)node(t.path[i + 1].first).first});
            if ((o + 0.5) / (near + 0.5) < t.part || !t.around) t.part = (o + 0.5) / (near + 0.5), t.around = near;
            if (c < least) least = c, weakest = step[e].intron;
            if (c > most) most = c, beside = std::max(node(y).last, node(t.path[i + 1].first).first);
            own = std::min(own, o);
            sum += std::log(c);
            sum_own += std::log(o + 0.5);
            share = std::min(share, (double)J.n / std::max(J.nl, J.nr));
            distinct = std::min(distinct, o * J.distinct / std::max(1, J.n));
        }
        if (weakest < 0) return;
        t.real *= lasting;  // it is of a transcript, or a copy of one in genomic DNA is: this is the same for all its introns
        if (left) hole -= node(from).hole;
        if (right) hole -= node(to).hole;
        t.seed = t.piece ? most : P.n;
        t.strength = t.seed * whole_ * t.real, t.fit = (std::min(own, reach) + 0.5) * whole_ * t.real;
        // the same introns with other ends: those that more molecules have. What the molecules suggest by themselves is
        // kept as they do, whatever the annotation says
        auto old = known.find(t.intron);
        if (old != known.end()) {
            const Draft& o = T[old->second];
            if (o.told == P.told ? o.fit >= t.fit : P.told) return;
        }
        t.told = P.told;
        t.depth = std::exp(sum_own / m);
        double beyond = 0;
        if (P.past != NOWHERE)
            E->introns_at(P.past, [&](const Intron& J) {
                for (auto& x : t.exon)
                    if (x.first < P.past && x.second > P.past)
                        beyond = std::max(beyond, (double)(J.left == P.past ? x.second - P.past : P.past - x.first));
            });
        const double mean = std::exp(sum / m);
        const Block last = t.exon[m];
        // It is said to begin, and to end, where most molecules do, if these are more than by chance; else as far as any goes
        for (int s : {0, 1}) {
            t.said[s] = s ? last.second : t.exon[0].first;
            if ((s ? right : left) || E->site.empty()) continue;
            const auto& q = E->site[id[s ? t.path[m].second : t.path[0].first]][s];
            if ((s ? t.stops : t.begins) || q.most > 0) t.said[s] = q.at, t.many[s] = q.most;
        }
        using namespace evidence;
        auto& x = t.x;
        x[OWN] = lg(own);
        x[DISTINCT] = lg(distinct);
        x[MEAN] = lg(mean);
        x[SHARE] = lg(1000 * share);
        x[LONE] = (E->J[weakest].kl == 1) + (E->J[weakest].kr == 1);
        x[INTRONS] = m;
        x[WAY] = before(P, to) - before(P, from);
        x[SEED] = t.seed / std::max(t.piece ? beside : P.depth, 1.0);
        x[PAST] = lg(beyond);
        x[THROUGH] = through < 1e17 ? lg(through) : -1;
        x[THROUGH_S] = lg(1000 * through_s);
        x[DIP] = dip < 1e17 ? std::log(std::max(dip, 0.1) / mean) : 9;
        x[HOLE] = lg(hole);
        x[OPEN] = lg(std::max(left ? node(from).hole : 0, right ? node(to).hole : 0));
        x[ODDS] = odds < 1e17 ? odds : 99;
        x[LAST] = lg(last.second - last.first);
        x[AROUND] = lg(t.around);
        x[ENDS] = std::min(ends, 20.0);
        x[INNER] = std::max(inner, -20.0);
        if (E->strand) {
            std::reverse(t.exon.begin(), t.exon.end());
            for (auto& b : t.exon) b = {-b.second, -b.first};
        }
        if (old != known.end()) {
            T[old->second] = std::move(t);
            return;
        }
        known[t.intron] = T.size();
        T.push_back(std::move(t));
    }
    // A hole that was bridged can also be the end of one transcript and the beginning of another
    void cut() {
        if (holes.empty()) return;
        vector<int> at;
        for (int k : fresh) {
            const Path& P = whole[k];
            const int first = P.run[0].first, last = P.run.back().second;
            at.assign(1, first);
            for (auto& r : P.run)
                for (auto h = std::lower_bound(holes.begin(), holes.end(), r.first); h != holes.end() && *h <= r.second;
                     ++h)
                    if (*h > first && *h < last) at.push_back(*h);
            at.push_back(last);
            if (at.size() == 2) continue;
            auto real = [&](int i, int side) {
                return i == first || i == last ? 1.0 : 1 / (1 + std::exp(-(double)node(i).side[side]));
            };
            for (size_t a = 0; a < at.size(); ++a) {
                double keep = real(at[a], 1);
                if (keep <= 0.1) continue;
                for (size_t b = a + 1; b < at.size(); ++b) {
                    if ((at[a] > first || at[b] < last) && keep * real(at[b], 0) > 0.1)
                        describe(P, at[a], at[b]);
                    if (b + 1 < at.size()) {
                        keep *= 1 / (1 + std::exp((double)node(at[b]).border));
                        if (keep <= 1e-3) break;
                    }
                }
            }
        }
    }
    void compare() {  // with the stronger transcripts of the locus
        vector<int> order(T.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return T[a].strength != T[b].strength ? T[a].strength > T[b].strength : T[a].intron < T[b].intron;
        });
        double all = 0;
        for (auto& t : T) all += t.strength;
        std::unordered_set<int> seen;
        for (int i : order) {
            int first = 0;
            for (int j : T[i].intron) first += seen.insert(j).second;
            T[i].x[evidence::NEW] = first;
            T[i].x[evidence::GENE] = lg(all > 0 ? 1000 * T[i].strength / all : 0);
        }
    }
};

}  // namespace weft::rg
