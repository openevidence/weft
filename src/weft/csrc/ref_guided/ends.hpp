// Whole molecules show where transcripts begin and end. But many are broken, or were copied in part only, and end
// anywhere. So an end inside an exon where others pass has two witnesses: the share of all that come by which ends
// there, and its sequence. How the shares are spread where molecules end by chance, and how often there is more than
// chance, is learned from the two places in every exon where most of the molecules end. What the sequence says is
// learned from the outermost ends, beyond which no molecule goes, against the places inside where few of many end. Not
// all busy places are ends of transcripts: molecules break at some, or are copied from there on, more often than
// elsewhere. How many of them are real, by the number of molecules, is learned from their sequences.
#pragma once
#include "borders.hpp"
#include "shares.hpp"

namespace weft::rg {

class Ends {
    typedef Exons::Count Count;
    static constexpr int DEEP = 10;                   // molecules: enough to show an end
    static constexpr int NEAR = 60, SPAN = 2 * NEAR;  // bases on each side of an end that may say something
    static constexpr int FOLDS = 5;
    static constexpr double ODD = 0.01;               // busy places where no transcript ends, before any is seen
    static constexpr int UNKNOWN = 16;
    typedef array<u8, SPAN> Codes;            // each base with the one before it
    typedef array<array<double, UNKNOWN + 1>, SPAN> Table;
    struct Law {
        array<Table, FOLDS> word{};    // how much more often each is found at real ends: log ratios. For places in one
                                       // part of the genome it is learned from the others
        double shift = 0, scale = 0;   // for their sum, since what they say is in part the same
        TwoKinds kinds;                // places where molecules end by chance, and busy ones where more than that do
        Weights real{0, 0, 0};         // log odds that a busy place is an end of transcripts: w0 + w1 log molecules
        // Places where transcripts do so by the annotation. If they do not in this sample, as many molecules do as beside
        // the place, where one more is seen on as many bases as the library makes expect. If they do, it is a share of
        // all, down to 1/1000, and every order of magnitude is as likely as any other
        double use = 0;  // log odds that they do, before any molecule is seen
        double by_chance(const Count& x) const {  // logarithm of the probability of so many molecules
            const double k = x.near + 1, mean = k / (x.bases + 1 / std::max(1e-12, first * x.all)) * Exons::WIDE;
            return log_gamma(x.most + k) - log_gamma(k) - log_gamma(x.most + 1) + k * std::log(k / (k + mean)) +
                   (x.most > 0 ? x.most * std::log(mean / (k + mean)) : 0.0);
        }
        static double in_use(const Count& x) {
            static constexpr int LEAST = 1000, STEPS = 64;
            const double orders = std::log(LEAST);
            if (x.most > 0)
                return std::log(std::max(1e-300, 1 - beta_below(x.most, x.all - x.most + 1, 1.0 / LEAST)) / (x.most * orders));
            double none = 1e-300;
            for (int k = 0; k < STEPS; ++k) none += std::exp(-x.all * std::exp(-orders * (k + 0.5) / STEPS)) / STEPS;
            return std::log(none);
        }
        double first = 1e-3;  // molecules break so often on a base, as a first guess
        double rate = std::log(1e-3);  // molecules break so often on a base: logarithm
    };
    Law law[2];

    struct Near {  // the bases that a thread has read last
        string s;
    };
    static Codes codes(const Genome& G, const Count& x) {
        string& s = Own::the<Near>().s;
        Codes c;
        s.clear();
        G.read(x.chrom, x.strand, x.at - NEAR - 1, x.at + NEAR, s);
        for (int i = 0; i < SPAN; ++i) c[i] = s[i] < 4 && s[i + 1] < 4 ? 4 * s[i] + s[i + 1] : UNKNOWN;
        return c;
    }
    static double says(const Table& t, const Codes& c) {
        double s = 0;
        for (int i = 0; i < SPAN; ++i) s += t[i][c[i]];
        return s;
    }
    struct Words {  // seen at real ends, and at breaks, in each part of the genome
        array<array<Table, FOLDS>, 2> n{};
        void operator+=(const Words& o) {
            for (int k : {0, 1})
                for (int f = 0; f < FOLDS; ++f)
                    for (int i = 0; i < SPAN; ++i)
                        for (int c = 0; c < UNKNOWN; ++c) n[k][f][i][c] += o.n[k][f][i][c];
        }
        Table table(int held) const {  // without one part
            Table t{};
            for (int i = 0; i < SPAN; ++i)
                for (int k : {0, 1}) {
                    double c[4][4], some[4] = {}, base[4] = {}, all = 1;
                    for (int a = 0; a < 4; ++a)
                        for (int b = 0; b < 4; ++b) {
                            c[a][b] = 0;
                            for (int f = 0; f < FOLDS; ++f) c[a][b] += f == held ? 0 : n[k][f][i][4 * a + b];
                            some[a] += c[a][b], base[b] += c[a][b], all += c[a][b];
                        }
                    for (int a = 0; a < 4; ++a)
                        for (int b = 0; b < 4; ++b)  // as much as one after any other base is expected
                            t[i][4 * a + b] +=
                                (k ? -1 : 1) * std::log((c[a][b] + (base[b] + 0.25) / all) / (some[a] + 1));
                }
            return t;
        }
    };
    static double log_many(const Count& x) { return std::log(std::max(1.0, x.most * x.times)); }
    static double real(const Law& l, const Count& x) {
        return 1 / (1 + std::exp(-l.real[0] - l.real[1] * log_many(x)));
    }

    static int fold(const Sample& S, const Count& x) {
        const int at = std::abs(x.at);
        return part(S.chrom[x.chrom], S.size[x.chrom], at, at) % FOLDS;
    }

  public:
    // chance that a molecule begins (0), or ends (1), within so many bases because it is broken
    double breaks(int side, double bases) const { return -std::expm1(-std::exp(law[side].rate) * bases); }
    // chance that a molecule is not broken on so many bases before its end, and after its beginning
    double unbroken(double before, double after) const {
        return std::exp(-std::exp(law[0].rate) * before - std::exp(law[1].rate) * after);
    }
    double odds(const Count& x, const Sample& S) const {
        const Law& l = law[x.side];
        if (x.known) return l.use + l.in_use(x) - l.by_chance(x);
        const double busy = 1 / (1 + std::exp(-l.kinds.odds(x.most, x.all))), r = busy * real(l, x),
                     say = l.scale && !x.own ? l.shift + l.scale * says(l.word[fold(S, x)], codes(S.G, x)) : 0;
        return std::log(std::max(1e-300, r)) + say - std::log(std::max(1e-300, 1 - r));
    }
    void learn(const vector<Count>& all, const Sample& S, int th) {
        for (int side : {0, 1}) {
            Law& l = law[side];
            struct Place {
                const Count* x;
                int part;
                bool inside, first;
                double weight, say;  // as a teacher of the sequence
            };
            vector<Place> X;
            vector<const Count*> told;  // by the annotation
            for (auto& x : all) {
                if (x.side == side && x.known) told.push_back(&x);
                if (x.side != side || x.all < DEEP || x.known) continue;
                // the larger its share, the more likely it is real, as a first guess
                X.push_back({&x, fold(S, x), x.pass > 0, x.first,
                             x.own || !(x.most > 0) ? 0 : x.pass > 0 ? 1 - x.most / x.all : x.most / x.all, 0});
            }
            if (!S.G.empty()) {
                const Words words = sum<Words>(X.size(), th, [&](size_t from, size_t to, Words& w) {
                    for (size_t i = from; i < to; ++i) {
                        const Codes c = codes(S.G, *X[i].x);
                        for (int z = 0; z < SPAN; ++z) w.n[X[i].inside][X[i].part][z][c[z]] += X[i].weight;
                    }
                });
                // How much it says in all is learned from places that have not taught it: nothing, unless they show it
                for (int f = 0; f < FOLDS; ++f) l.word[f] = words.table(f);
                Weights w{0, 0, 0};
                double n[2] = {1, 1};
                in_pieces(X.size(), 1024, th, [&](size_t from, size_t to) {
                    for (size_t i = from; i < to; ++i) X[i].say = says(l.word[X[i].part], codes(S.G, *X[i].x));
                });
                for (auto& x : X) n[x.inside] += x.weight;
                regress(X.size(), [&](size_t i) { return Point{X[i].say, 0, (double)!X[i].inside, X[i].weight}; },
                        {0, 0, 0}, w, th);
                l.shift = w[0] - std::log(n[0] / n[1]), l.scale = w[1];
                for (auto& p : X) p.say = p.weight > 0 ? l.shift + l.scale * p.say : 0;
            }
            X.erase(std::remove_if(X.begin(), X.end(), [](const Place& x) { return !x.inside; }), X.end());
            // How often do molecules break? At first all those did that end elsewhere than where most do
            double broken = 1, bases = 1000;  // as if one more were seen to break
            for (auto& p : X)
                if (p.first) broken += p.x->all - p.x->pass - p.x->most, bases += p.x->all * p.x->length;
            vector<double> busy;
            const int round = l.kinds.learn(
                X.size(), [&](size_t i) { return pair<double, double>(X[i].x->most, X[i].x->all); },
                bases / broken / Exons::WIDE, busy, th);
            l.first = std::max(1e-9, broken / std::max(1.0, bases));
            for (int round_ = 0; round_ < 100; ++round_) {  // before any is seen, every second is in use
                const double last = l.use;
                const double n = sum<Sum>(told.size(), th, [&](size_t from, size_t to, Sum& s) {
                    for (size_t i = from; i < to; ++i) s += 1 / (1 + std::exp(-odds(*told[i], S)));
                });
                l.use = std::log((n + 1) / (told.size() - n + 1));
                if (std::fabs(l.use - last) <= 1e-3) break;
            }
            if (!told.empty())
                LOG("transcripts %s at %.1f%% of %zu places inside exons where the annotation says so",
                    side ? "end" : "begin", 100 / (1 + std::exp(-l.use)), told.size());
            // before any is seen, one busy place in so many is not real, which weighs as much as so many places
            l.real = {-std::log(ODD), 0, 0};
            vector<double> real(X.size());
            int turn = 0;
            for (double before = -1e300; turn < 200 && l.scale; ++turn) {
                double value = sum<double>(X.size(), th, [&](size_t from, size_t to, double& v) {
                    for (size_t i = from; i < to; ++i) {
                        const double p = Ends::real(l, *X[i].x), y = p * std::exp(X[i].say);
                        v += busy[i] * std::log(y + 1 - p), real[i] = y / (y + 1 - p);
                    }
                });
                value += (1 / ODD - 1) * l.real[0] - std::log1p(std::exp(l.real[0])) / ODD - l.real[1] * l.real[1] / 2;
                if (value - before < 0.1) break;
                before = value;
                regress(X.size() + 1,
                        [&](size_t i) {
                            return i < X.size() ? Point{log_many(*X[i].x), 0, real[i], busy[i]}
                                                : Point{0, 0, 1 - ODD, 1 / ODD};
                        },
                        {0, 0, 0}, l.real, th);
            }
            // and then all those that do not end where transcripts do
            double some = 0;
            broken = 1;
            for (auto& p : X) {
                const double r = 1 / (1 + std::exp(-odds(*p.x, S)));
                some += r, broken += (p.first ? p.x->all - p.x->pass : 0) - r * p.x->most;
            }
            l.rate = std::log(std::max(1.0, broken) / bases);
            LOG("where transcripts %s inside exons: %.0f of %zu places. By chance %.2f%% of the molecules do so at one "
                "place; at %.1f%% of the places more than chance, to the power %.2f of the share (%d rounds); the log "
                "odds that such a one is real are %.2f %+.2f log n (%d rounds); %.2f of what the bases say; molecules "
                "break every %.0f bases",
                side ? "end" : "begin", some, X.size(), 100 * l.kinds.chance.mean(),
                100 / (1 + std::exp(-l.kinds.some)), l.kinds.more.a - 1, round, l.real[0], l.real[1], turn, l.scale,
                std::exp(-l.rate));
        }
    }
};

}  // namespace weft::rg
