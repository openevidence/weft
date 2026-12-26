// Transcripts as paths: molecules that agree with a path vote on how it goes on, longer agreements override shorter
// ones. For every transcript, what the molecules say about it is put down as evidence.
#pragma once
#include "ends.hpp"

namespace weft::rg {

namespace evidence {  // counts and lengths as logarithms
enum {
    OWN,        // molecules at the weakest intron that agree with the transcript all along
    DISTINCT,   // different molecules at an intron, least over its introns
    MEAN,       // molecules at an intron, geometric mean over its introns
    SHARE,      // of an intron among all that use one of its splice sites, least over its introns
    LONE,       // splice sites of the weakest intron that no other intron uses
    INTRONS,    // number of introns
    NEW,        // of these, not in a stronger transcript of the gene
    WAY,        // probability of the way that was taken at the forks, -log
    SEED,       // molecules of the seed as a share of those beside it
    GENE,       // molecules of the seed as a share of the seeds of the gene
    PAST,       // bases read past a splice site, when that was the seed
    THROUGH,    // molecules that read past a splice site inside an exon, least over such places
    THROUGH_S,  // as a share of the depth there
    DIP,        // least depth inside, relative to the molecules at its introns
    HOLE,       // bases without coverage that were bridged
    OPEN,       // the same at an end, for a transcript that ends at a hole
    ODDS,       // log odds that such a hole comes by chance, least over its holes
    LAST,       // length of the last exon
    AROUND,     // molecules of the gene at the weakest place
    ENDS,       // log odds that a transcript ends where this one was cut, least over its ends
    INNER,      // log odds that others end or begin inside one of its exons, greatest
    TAKES,      // molecules that it gets if they are divided among all transcripts of the gene
    N
};
}
static constexpr int SCALE = 1000;  // molecules of a gene: another sample has any depth up to it, and every order of
                                    // magnitude is as likely as any other
static const double DOUBLINGS = std::log2(SCALE);
// Probability that another sample shows something that takes this share of the molecules at a place
static double visible(double share) {
    return std::max(0.0, 1 + std::log(share) / std::log(SCALE));
}
// How many more of these it shows that this sample does not, for one with n molecules at a place of the given depth:
// the last doubling, from a half to the whole, brought those that have no molecule in the half, 2^-n for n molecules,
// and every further one brings as many
static double unseen(double n, double depth) {
    const double k = std::max(0.0, DOUBLINGS - std::log2(depth));
    return std::exp2(-std::max(1.0, n)) * k * (k + 1) / (2 * DOUBLINGS);
}
static inline float lg(double x) {
    return (float)std::log(std::max(x, 0.5));
}

struct Transcript {
    class Locus* home = nullptr;
    const Alone* alone = nullptr;  // the gene without introns that it is
    int chrom = 0, strand = 0, locus = 0;
    vector<Block> exon;
    vector<int> intron;  // as numbers in the exon graph
    vector<Block> path;  // runs of neighbouring stretches of the locus, first and last
    array<float, evidence::N> x{};
    bool piece = false;          // of a path
    double seed = 0, depth = 0;  // molecules on its seed; mean over its introns of those that agree with it all along
    double length = 0, rate = 0, cov = 0;  // molecules of it in the sample, relative to others; mean depth
    float part = 1;                        // least share of the molecules at a place
    float around = 0;                      // and how many molecules there are at that place
    float real = 1;      // probability that all its introns are real, and the ends at which it was cut
    float strength = 0;  // molecules
    float fit = 0;       // molecules that agree with it all along and end where it does
    float kept = 0;  // an intron that it keeps, or in which it begins or ends: spliced molecules for one that is not
    float whole = 0, full = 0;           // whole molecules that it gets, and those that have all its introns
    float p = 0;                         // probability that another sample shows it
    bool begins = false, stops = false;  // where whole molecules begin, or end, while others pass
    bool reported = false;
    bool cross_cell_phased = false;
    double own() const { return std::exp((double)x[evidence::OWN]); }
    u64 key() const {
        u64 h = exon.size();
        for (size_t i = 0; i + 1 < exon.size(); ++i)
            h = mix(h ^ ((u64)(u32)exon[i].second << 32 | (u32)exon[i + 1].first));
        return h;
    }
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
    struct Spliced {         // an intron
        double p, n, depth;  // probability that another sample shows it, molecules, and those of the gene at this place
        bool told = false;   // by a transcript of the reported set
    };
    vector<Transcript> T;
    vector<Spliced> spliced;
    double unfinished[2] = {0, 0};  // molecules that keep an intron for one that is spliced: sum over the ends of the
                                    // main introns, and their number
    // nodes: its stretches in order; paths: molecules over them; inside: molecules within one of them
    Locus(const Exons& e, vector<int>&& nodes, Paths&& paths, vector<array<float, 2>>&& inside_)
        : E(&e), Q(std::move(paths)), inside(std::move(inside_)), id(std::move(nodes)), n(id.size()) {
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
        compare();
        take();
        for (auto& t : T)
            for (int& j : t.intron) j = number[j];
    }
    void forget() {  // what is needed only to find the transcripts
        Locus L(*E, {}, std::move(Q), std::move(inside));
        L.T = std::move(T);
        L.spliced = std::move(spliced), L.breaks = std::move(breaks);
        std::copy(unfinished, unfinished + 2, L.unfinished);
        L.n = n;
        L.E = nullptr;
        *this = std::move(L);
    }
    // Divide the molecules of the locus among the reported transcripts: maximum likelihood. A transcript gives so many
    // fragments for every place on it, and so many whole molecules, which begin and end where it does unless they broke
    struct Yield {
        double whole = 0, fragments = 0, rate = 0, places = 0;
        void operator+=(const Yield& o) {
            whole += o.whole, fragments += o.fragments, rate += o.rate, places += o.places;
        }
    };
    // The rate and the depth of a transcript that gets so many fragments and whole molecules
    static Yield share(const Sample& S, Transcript& t, const double* n, double place, double whole) {
        const double places = S.places(t.length);
        t.rate = (n[0] + n[1]) / (place * places + whole);
        t.cov = (n[0] * S.fragment + n[1] * std::min(t.length, S.whole)) / t.length;
        return {n[1], n[0], t.rate, t.rate * places};
    }
    // The molecules are divided among the reported transcripts. One that gets none of them is no longer reported
    Yield share(const Sample& S, double place, double whole) {
        vector<int> R;
        for (int k = 0; k < (int)T.size(); ++k)
            if (T[k].reported) R.push_back(k);
        Division D(*this, S, R);
        for (int i = 0; i < n; ++i)
            if (inside[i][0] + inside[i][1] > 0) D.count(&i, 1, inside[i][0], inside[i][1]);
        D.solve(place, whole, 1000);
        Yield all;
        for (int r = 0; r < (int)R.size(); ++r) {
            const double n[2] = {D.part[0][r], D.part[1][r]};
            all += share(S, T[R[r]], n, place, whole);
            T[R[r]].reported = n[0] + n[1] >= 1e-3;
        }
        return all;
    }

  private:
    // The molecules of the locus, divided among some of its transcripts
    struct Division {
        const Locus& L;
        vector<vector<pair<int, int>>> at;  // transcripts at a node, and where in their paths
        vector<vector<int>> path;
        typedef vector<pair<int, float>>
            Fits;  // transcripts that a molecule fits, and how likely one of theirs is like it
        std::map<Fits, array<double, 2>> C;
        vector<double> places, rate;    // of the transcripts
        array<vector<double>, 2> part;  // fragments and whole molecules that they get
        vector<double> full;            // molecules with all their introns
        vector<pair<int, int>> inner;   // where in the path the first exon ends, and the last one begins
        Division(const Locus& L_, const Sample& S, const vector<int>& R)
            : L(L_), at(L_.n), path(R.size()), full(R.size()) {
            for (int r = 0; r < (int)R.size(); ++r) {
                const Transcript& t = L.T[R[r]];
                auto add = [&](int i) {
                    at[i].push_back({r, (int)path[r].size()}), path[r].push_back(i);
                };
                if (t.begins) add(0);
                for (auto& x : t.path)
                    for (int i = x.first; i <= x.second; ++i) add(i);
                const int end = path[r].size() - 1;
                if (t.stops) add(L.n - 1);
                places.push_back(S.places(t.length));
                inner.push_back({t.begins + t.path[0].second - t.path[0].first,
                                 end - (t.path.back().second - t.path.back().first)});
            }
            for (size_t f = 0; f < L.Q.size(); ++f) count(L.Q[f], L.Q.length(f), L.Q.w[f] - L.Q.v[f], L.Q.v[f]);
        }
        void count(const int* q, int l, double fragments, double wholes) {
            Fits v[2];
            const bool begins = !q[0], stops = q[l - 1] == L.n - 1;  // where transcripts do
            q += begins, l -= begins + stops;
            for (auto& x : at[q[0]]) {
                const auto& t = path[x.first];
                const int a = x.second, b = t.size() - a - l;
                if (b < 0 || !std::equal(q, q + l, t.begin() + a)) continue;
                const bool first = !a || (begins && !t[a - 1]), last = !b || (stops && t[a + l] == L.n - 1);
                if (a <= inner[x.first].first && a + l > inner[x.first].second) full[x.first] += fragments + wholes;
                v[0].push_back({x.first, 1});
                v[1].push_back({x.first, (first ? 1 : L.breaks[begins ? 0 : q[0]][0]) *
                                             (last ? 1 : L.breaks[stops ? L.n - 1 : q[l - 1]][1])});
            }
            if (v[0].empty()) return;
            if (fragments > 0) C[v[0]][0] += fragments;
            if (wholes > 0) C[v[1]][1] += wholes;
        }
        void solve(double place, double whole, int rounds) {
            const int m = path.size();
            rate.assign(m, 1.0 / std::max(m, 1));
            for (int round = 0; round < rounds; ++round) {
                for (auto& x : part) x.assign(m, 0);
                for (auto& c : C) {
                    double d = 0;
                    for (auto& x : c.first) d += x.second * rate[x.first];
                    if (d > 0)
                        for (auto& x : c.first)
                            for (int k : {0, 1}) part[k][x.first] += c.second[k] * x.second * rate[x.first] / d;
                }
                double change = 0;
                for (int r = 0; r < m; ++r) {
                    const double x = place * places[r] + whole, got = part[0][r] + part[1][r];
                    change = std::max(change, std::fabs(rate[r] - got / x) * x / (got + 1));
                    rate[r] = got / x;
                }
                if (round && change < 1e-3) break;
            }
        }
    };
    void take() {  // what every transcript gets if the molecules are divided among all of them
        vector<int> R(T.size());
        std::iota(R.begin(), R.end(), 0);
        Division D(*this, E->S, R);
        D.solve(1, E->S.wholes, 100);
        for (int r : R)
            T[r].x[evidence::TAKES] = lg(D.part[0][r] + D.part[1][r]), T[r].whole = D.part[1][r], T[r].full = D.full[r];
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
    vector<array<float, 2>> inside;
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
    std::map<vector<int>, int> known;     // the transcript with these introns
    std::unordered_map<int, int> number;  // of an intron of the graph in this locus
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
            number[step.back().intron] = spliced.size();
            spliced.push_back({E->J[step.back().intron].real * visible((s + 0.5) / (near + 0.5)), s, near});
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
            r.add(q.begin(), q.end(), Q.w[f]);
        }
        vector<int> order(Q.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return r.less(a, b); });
        Paths s;
        s.node.reserve(r.node.size());
        for (int f : order) s.add(r[f], r[f] + r.length(f), r.w[f]);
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
    void splicing() {
        for (auto& s : step) {
            if (s.intron < 0 || !real(s.u) || !real(s.v)) continue;
            const Intron& x = E->J[s.intron];
            const double a = on(s.u), b = on(s.v - 1);
            if (strongest(x.left, true) != &x || strongest(x.right, false) != &x || x.nl <= a || x.nr <= b) continue;
            unfinished[0] += a / (x.nl + 1) + b / (x.nr + 1), unfinished[1] += 2;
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
    // Follow the path to its end and on. At every fork the molecules that agree with the path vote; the longer they
    // agree, that is over more places where paths come together, the more their vote counts.
    void extend(Arm& A, int d, int path) {
        struct Agree {
            int lo, hi, depth, since;
        };
        struct Vote {
            int over, to;
            double n;
            bool operator<(const Vote& o) const { return std::tie(over, to, n) < std::tie(o.over, o.to, o.n); }
        };
        struct Choice {
            int u, run, reach;
            double cost;
        };
        vector<Agree> act, still;
        vector<Vote> vote;
        vector<pair<int, double>> count;
        vector<double> pr;
        vector<Choice> chosen;
        Side& X = side[d];
        Runs& q = A.run;
        const Trie& t = X.trie;
        int joins = 0, u = q[0].first;
        for (size_t r = 0;;) {
            joins += X.joins[u];
            still.clear();
            for (auto& x : act) {
                const int a = t.bound(x.lo, x.hi, x.depth, u - 1), b = t.bound(a, x.hi, x.depth, u);
                if (a < b) still.push_back({a, b, x.depth + 1, x.since});
            }
            act.swap(still);
            if (t.at[u].first < t.at[u].second) act.push_back({t.at[u].first, t.at[u].second, 1, joins});
            if (u < q[r].second || r + 1 < q.size()) {  // on the way that is given
                u = u < q[r].second ? u + 1 : q[++r].first;
                continue;
            }
            if (X.begin[u] == X.begin[u + 1]) break;
            const int reach = act.empty() ? 0 : act[0].depth;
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
            vote.clear();
            for (auto& x : act)
                for (int a = t.bound(x.lo, x.hi, x.depth, -1); a < x.hi;) {
                    const int y = t.val(a, x.depth), b = t.bound(a, x.hi, x.depth, y);
                    vote.push_back({joins - x.since, turn(d, y), sure_end(d, u, y) * (t.cw[b] - t.cw[a])});
                    a = b;
                }
            if (vote.empty())
                for (int e = X.begin[u]; e < X.begin[u + 1]; ++e)
                    vote.push_back({0, turn(d, X.next[e].first), sure_end(d, u, X.next[e].first) * X.next[e].second});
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
            int to = count[0].first;
            double sure = 1;
            if (count.size() > 1) {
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
                double best = -1;
                for (size_t z = 0; z < pr.size(); ++z)
                    if (pr[z] > best + 1e-9 || (pr[z] > best - 1e-9 && count[z].first < to))
                        best = pr[z], to = count[z].first;
                sure = std::min(1.0, best);
            }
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
        Transcript t;
        t.strand = E->strand;
        t.piece = left || right;
        t.begins = !real(from), t.stops = !real(to);
        size_t a = 0;
        while (P.run[a].second < from || !real(P.run[a].first)) ++a;
        for (size_t r = a; r < P.run.size() && P.run[r].first <= to && real(P.run[r].first); ++r)
            t.path.push_back({std::max(from, P.run[r].first), std::min(to, P.run[r].second)});
        const int m = t.path.size() - 1;
        double least = 1e18, sum = 0, own = 1e18, sum_own = 0, through = 1e18, through_s = 1, dip = 1e18, share = 1,
               distinct = 1e18, odds = 1e18, most = 0, beside = 1, hole = 0, whole_ = 1, ends = 20, inner = -20,
               reach = 1e18;
        int weakest = -1;
        for (int i = 0; i <= m; ++i) {
            const int x = t.path[i].first, y = t.path[i].second;
            const int lo = left && x == from ? node(x).after
                           : !i && t.begins  ? site(0, x).at
                                             : node(x).lo,
                      hi = right && y == to    ? node(y).before
                           : i == m && t.stops ? site(y, n - 1).at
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
                } else if (*h > from && *h < to) {
                    const double most_ = std::max(q.first, q.last);
                    place(1 - sure(q.border) * (1 - (q.least + 0.5) / (most_ + 0.5)), most_);
                    inner = std::max(inner, (double)q.border);
                }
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
                        t.kept = std::max(t.kept, (float)(s->nl / k));
                    }
                }
                if (node(z).ends & 2 && !i) {
                    const Intron* s = strongest(site, false);
                    if (s && s->left < lo) t.kept = std::max(t.kept, (float)(s->nr / on(z)));
                }
            }
            if (i == m) break;
            const int e = find(y, t.path[i + 1].first);
            const double c = step[e].n, o = agree(e, P.run, a + i);
            const Intron& J = E->J[step[e].intron];
            t.intron.push_back(step[e].intron);
            t.real *= J.real;
            const double near = std::max({1.0, o, (double)node(y).last, (double)node(t.path[i + 1].first).first});
            if ((o + 0.5) / (near + 0.5) < t.part || !t.around) t.part = (o + 0.5) / (near + 0.5), t.around = near;
            if (c < least) least = c, weakest = step[e].intron;
            if (c > most) most = c, beside = std::max(node(y).last, node(t.path[i + 1].first).first);
            own = std::min(own, o);
            sum += std::log(c);
            sum_own += std::log(o + 0.5);
            share = std::min(share, (double)J.n / std::max(J.nl, J.nr));
            distinct = std::min(distinct, (double)J.distinct);
        }
        if (weakest < 0) return;
        if (left) hole -= node(from).hole;
        if (right) hole -= node(to).hole;
        t.seed = t.piece ? most : P.n;
        t.strength = t.seed * whole_ * t.real, t.fit = (std::min(own, reach) + 0.5) * whole_ * t.real;
        auto old = known.find(t.intron);  // the same introns with other ends: those that more molecules have
        if (old != known.end() && T[old->second].fit >= t.fit) return;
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
        if (t.strand) {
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
            for (size_t a = 0; a < at.size(); ++a)
                for (size_t b = a + 1; b < at.size(); ++b)
                    if ((at[a] > first || at[b] < last) && real(at[a], 1) * real(at[b], 0) > 0.1)
                        describe(P, at[a], at[b]);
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
