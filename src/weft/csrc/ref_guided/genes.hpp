// What is kept of the genes: their stretches and the introns between these, the molecules as paths over them, and the
// transcripts with the evidence for each. All of it takes few bytes.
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
    KNOWN,      // 1 if it is in the annotation, -1 if only the annotation suggests it, and not the molecules by themselves
    N
};
}
static constexpr double SOME = 1e-3;  // molecules: with fewer it has none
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

// A number of 16 bits, the upper half of one of 32: exact to one part in 256
class Short {
    u16 b = 0;

  public:
    Short() {}
    Short(float x) {
        u32 u;
        memcpy(&u, &x, 4);
        b = (u + 0x8000) >> 16;
    }
    operator float() const {
        const u32 u = (u32)b << 16;
        float x;
        memcpy(&x, &u, 4);
        return x;
    }
};
typedef array<Short, evidence::N> Evidence;

class Gene;
struct Transcript {
    Gene* home = nullptr;
    Evidence x;
    int run = 0, runs = 0;                 // its exons as runs of stretches: the first one among those of its gene
    int lo = 0, hi = 0;                    // where it begins and ends, in the direction of transcription
    float depth = 0;                       // mean over its introns of the molecules that agree with it all along
    float length = 0, rate = 0, cov = 0;   // molecules of it in the sample, relative to others; mean depth
    float real = 1;                        // probability that all its introns are real, and the ends at which it was cut
    float kept = 0;                        // an intron that it keeps, or in which it begins or ends: spliced molecules for one that is not
    float whole = 0, full = 0;             // whole molecules that it gets, and those that have all its introns
    float others[2] = {0, 0};              // if there are none: those that go as far, but over other introns, and all of these
    float p = 0;                           // probability that another sample shows it
    float blind = 1;                       // the same if the annotation did not hold it; before that, what of `real` is left then
    bool begins = false, stops = false;    // where whole molecules begin, or end, while others pass
    bool reported = false;
    bool foreign = false;                  // its gene is one of its own kind, see Trust
    bool helped = false;                   // without the annotation one of its introns would be taken for a mistake
    bool told = false;                     // only the annotation suggests it, not the molecules by themselves; then
    float shown = 1;                       // the probability that they show it nevertheless
    float needed = 1;                      // the probability that others of the annotation do not explain all that suggests it
    double own() const { return std::exp((double)x[evidence::OWN]); }
    bool known() const { return x[evidence::KNOWN] != 0; }
    Block exon(int k) const;  // in the direction of transcription; from the end if negative
    vector<Block> exons() const;  // along the chromosome
};
static u64 key(const vector<Block>& exon) {  // of the introns between them
    u64 h = exon.size();
    for (size_t i = 0; i + 1 < exon.size(); ++i)
        h = mix(h ^ ((u64)(u32)exon[i].second << 32 | (u32)exon[i + 1].first));
    return h;
}

// The molecules of a gene, divided among some of its transcripts: maximum likelihood. A transcript gives so many
// fragments for every place on it, and so many whole molecules, which begin and end where it does unless they broke
class Division {
    typedef vector<pair<int, float>> Fits;  // transcripts that a molecule fits, and how likely one of theirs is like it
    const int n;                            // stretches
    const vector<array<float, 2>>& breaks;  // chance that a whole molecule begins, or ends, in one because it is broken
    vector<vector<pair<int, int>>> at;      // transcripts at a stretch, and where in their paths
    vector<vector<int>> path;
    vector<double> places, rate;   // of the transcripts
    vector<pair<int, int>> inner;  // where in the path the first exon ends, and the last one begins
    std::map<Fits, array<double, 2>> C;

  public:
    array<vector<double>, 2> part;  // fragments and whole molecules that they get
    vector<double> full, complete;  // molecules with all their introns, and the whole ones among them
    Division(int n_, const vector<array<float, 2>>& b) : n(n_), breaks(b), at(n_) {}
    void add(const Block* run, int runs, bool begins, bool stops, double places_) {  // a transcript, before any molecule
        const int r = path.size();
        path.emplace_back();
        auto on = [&](int i) {
            at[i].push_back({r, (int)path[r].size()}), path[r].push_back(i);
        };
        if (begins) on(0);
        for (int k = 0; k < runs; ++k)
            for (int i = run[k].first; i <= run[k].second; ++i) on(i);
        const int end = path[r].size() - 1;
        if (stops) on(n - 1);
        places.push_back(places_), full.push_back(0), complete.push_back(0);
        inner.push_back({begins + run[0].second - run[0].first, end - (run[runs - 1].second - run[runs - 1].first)});
    }
    void count(const int* q, int l, double fragments, double wholes) {
        Fits v[2];
        const bool begins = !q[0], stops = q[l - 1] == n - 1;  // where transcripts do
        q += begins, l -= begins + stops;
        for (auto& x : at[q[0]]) {
            const auto& t = path[x.first];
            const int a = x.second, b = t.size() - a - l;
            if (b < 0 || !std::equal(q, q + l, t.begin() + a)) continue;
            const bool first = !a || (begins && !t[a - 1]), last = !b || (stops && t[a + l] == n - 1);
            if (a <= inner[x.first].first && a + l > inner[x.first].second)
                full[x.first] += fragments + wholes, complete[x.first] += wholes;
            v[0].push_back({x.first, 1});
            v[1].push_back({x.first, (first ? 1 : breaks[begins ? 0 : q[0]][0]) *
                                         (last ? 1 : breaks[stops ? n - 1 : q[l - 1]][1])});
        }
        if (v[0].empty()) return;
        if (fragments > 0) C[v[0]][0] += fragments;
        if (wholes > 0) C[v[1]][1] += wholes;
    }
    // How likely is it that not all molecules of each are mistakes, if those do not count that another one, among the given
    // ones, explains as well? One is as likely a mistake as not, and every further one halves that. Relative to the same for
    // all of them
    template <class Fn>
    vector<double> needed(Fn given) const {
        vector<double> all(path.size(), 0), left(path.size(), 0);
        for (auto& c : C) {
            const double n = c.second[0] + c.second[1];
            float best[2] = {0, 0};  // the first and the second one of the given ones
            for (auto& x : c.first)
                if (given(x.first)) best[1] = std::max(best[1], std::min(best[0], x.second)), best[0] = std::max(best[0], x.second);
            for (auto& x : c.first) {
                const float other = given(x.first) && x.second == best[0] ? best[1] : best[0];
                all[x.first] += n, left[x.first] += x.second > other ? n * (1 - other / x.second) : 0;
            }
        }
        for (size_t r = 0; r < all.size(); ++r)
            left[r] = all[r] > 0 ? std::expm1(-std::log(2.0) * left[r]) / std::expm1(-std::log(2.0) * all[r]) : 1;
        return left;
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

struct Yield {  // what some transcripts get
    double whole = 0, fragments = 0, rate = 0, places = 0;
    void operator+=(const Yield& o) { whole += o.whole, fragments += o.fragments, rate += o.rate, places += o.places; }
};
// The rate and the depth of a transcript that gets so many fragments and whole molecules
static Yield share(const Sample& S, double length, const double* n, double place, double whole, float& rate, float& cov) {
    const double places = S.places(length);
    rate = (n[0] + n[1]) / (place * places + whole);
    cov = (n[0] * S.fragment + n[1] * std::min(length, S.whole)) / length;
    return {n[1], n[0], rate, rate * places};
}

class Gene {
  public:
    struct Spliced {         // an intron
        int from, to;        // the stretches beside it
        float p, n, depth;   // probability that another sample shows it, molecules, and those of the gene at this place
        float sure;          // probability that so many molecules are no mistakes, if nothing else is known
        bool told = false;   // by a transcript of the reported set
    };
    int chrom = 0, strand = 0, number = 0;
    double unfinished[2] = {0, 0};  // molecules that keep an intron for one that is spliced: sum over the ends of the
                                    // main introns, and their number
    vector<Block> node;             // its stretches in order, in the direction of transcription
    vector<Block> run;              // runs of them that are exons, first and last, of one transcript after the other
    vector<Spliced> spliced;        // by the stretches beside them
    vector<Transcript> T;
    vector<array<float, 2>> inside, breaks;  // molecules within a stretch; see Division

    void keep(const Paths& Q) {
        for (size_t f = 0; f < Q.size(); ++f) {
            Coded::number(path, Q.length(f));
            for (int i = 0, before = 0; i < Q.length(f); before = Q[f][i++]) Coded::number(path, Q[f][i] - before);
            for (float x : Q.share[f]) Coded::number(path, coded(x));
        }
        path.shrink_to_fit();
    }
    template <class Fn>
    void introns(const Transcript& t, Fn fn) {
        for (int k = t.run; k + 1 < t.run + t.runs; ++k)
            fn(*std::lower_bound(spliced.begin(), spliced.end(), Block(run[k].second, run[k + 1].first),
                                 [](const Spliced& a, const Block& b) { return Block(a.from, a.to) < b; }));
    }
    // The molecules are divided among the reported transcripts. One that gets none of them is no longer reported, unless
    // the annotation holds it: that others explain its molecules as well is known by then
    Yield share(const Sample& S, double place, double whole) {
        Division D(node.size(), breaks);
        vector<Transcript*> R;
        for (auto& t : T)
            if (t.reported) R.push_back(&t), D.add(&run[t.run], t.runs, t.begins, t.stops, S.places(t.length));
        if (R.empty()) return {};
        vector<int> q;
        for (const u8 *p = path.data(), *end = p + path.size(); p < end;) {
            q.resize(Coded::number(p));
            for (int i = 0, before = 0; i < (int)q.size(); before = q[i++]) q[i] = before + Coded::number(p);
            const double fragments = molecules(Coded::number(p)), wholes = molecules(Coded::number(p));
            D.count(q.data(), q.size(), fragments, wholes);
        }
        for (int i = 0; i < (int)node.size(); ++i)
            if (inside[i][0] + inside[i][1] > 0) D.count(&i, 1, inside[i][0], inside[i][1]);
        D.solve(place, whole, 1000);
        Yield all;
        for (size_t r = 0; r < R.size(); ++r) {
            const double n[2] = {D.part[0][r], D.part[1][r]};
            all += rg::share(S, R[r]->length, n, place, whole, R[r]->rate, R[r]->cov);
            R[r]->reported = R[r]->known() || n[0] + n[1] >= SOME;
        }
        return all;
    }

  private:
    // numbers of molecules: as they are if they have no fractions, and these to one part in 64
    static u64 coded(float x) { return x == std::floor(x) ? 2 * std::llrint(x) : 2 * std::llrint(64 * x) + 1; }
    static double molecules(u64 x) { return x & 1 ? (x >> 1) / 64.0 : x >> 1; }
    vector<u8> path;  // different paths of molecules, coded as differences, with the numbers of fragments and whole ones
};
inline Block Transcript::exon(int k) const {
    if (k < 0) k += runs;
    const Block& r = home->run[run + k];
    return {k ? home->node[r.first].first : lo, k + 1 < runs ? home->node[r.second].second : hi};
}
inline vector<Block> Transcript::exons() const {
    vector<Block> v(runs);
    for (int k = 0; k < runs; ++k) {
        const Block b = exon(k);
        v[home->strand ? runs - 1 - k : k] = home->strand ? Block(-b.second, -b.first) : b;
    }
    return v;
}

}  // namespace weft::rg
