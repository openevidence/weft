// The sequence is a second witness, independent of the reads: transcripts that the reads take for real show what the
// reading frame of a real transcript looks like, and the others are judged by it.
#pragma once
#include "learn.hpp"

namespace weft::rg {

class Frames {
    enum { STOP, OPEN, LEAD, N };
    // The longest stretch of codons without a stop that begins with ATG or with the transcript: where it begins, its
    // length, and whether no stop codon ends it
    static void longest(const string& s, int& at, int& n, bool& open) {
        const int m = s.size();
        at = n = 0, open = false;
        for (int f = 0; f < 3; ++f) {
            int from = f;
            for (int i = f;; i += 3) {
                const bool end = i + 3 > m;
                const bool stop = !end && stops(&s[i]);
                if (end || stop) {
                    if (from >= 0 && i - from > n) n = i - from, at = from, open = end;
                    if (end) break;
                    from = -1;
                } else if (from < 0 && s[i] == 0 && s[i + 1] == 3 && s[i + 2] == 2) {
                    from = i;
                }
            }
        }
    }
    typedef array<Short, N> Known;
    static Known look(const Genome& G, Transcript& t) {
        string s;
        int last = 0;  // the bases up to the last intron
        for (int i = 0; i < t.runs; ++i) {
            const Block e = t.exon(i);
            last = s.size();
            G.read(t.home->chrom, t.home->strand, e.first, e.second, s);
        }
        int at, n;
        bool open;
        longest(s, at, n, open);
        Known x;
        x[STOP] = last - (at + n);  // beyond 50 bases the transcript decays
        x[OPEN] = open;
        x[LEAD] = at;
        // In a sequence of the same bases in any order, as many frames of this length are expected
        double b[5] = {0, 0, 0, 0, 0};
        for (char c : s) b[(int)c] += 1.0 / s.size();
        const double stop = b[3] * b[0] * (b[0] + 2 * b[2]), begins = at < 3 ? 3 : s.size() * b[0] * b[3] * b[2];
        t.frame = std::max(0.0, -(std::log2(begins) + n / 3 * std::log2(1 - stop)));
        return x;
    }

  public:
    static void judge(const vector<Transcript*>& T, const Sample& S, int th) {
        const int n = T.size();
        vector<Known> x(n);
        vector<float> found(n);
        vector<u8> parts(n);
        for (int i = 0; i < n; ++i) {
            const Gene& g = *T[i]->home;
            parts[i] = g.strand ? part(S.chrom[g.chrom], S.size[g.chrom], -T[i]->hi, -T[i]->lo)
                                : part(S.chrom[g.chrom], S.size[g.chrom], T[i]->lo, T[i]->hi);
            found[i] = T[i]->p;
        }
        in_pieces(n, 64, th, [&](size_t from, size_t to) {
            for (size_t i = from; i < to; ++i) x[i] = look(S.G, *T[i]);
        });
        const Examples_<N> X(x, parts, vector<u8>(n, 0), 1, th);
        Learner_<N> learner(X);
        learner.fit(found, th);
        auto odds = [](double p) {
            p = std::min(1 - 1e-4, std::max(1e-4, p));
            return std::log(p / (1 - p));
        };
        vector<vector<float>> s;
        learner.unseen(X.way[0], 0, learner.size(), s, th);
        const auto& W = X.way[0];
        for (int k = 0; k < Examples_<N>::FOLDS; ++k)
            for (int i = W.at[k]; i < W.at[k + 1]; ++i) {
                Transcript& t = *T[W.number[i]];
                if (t.foreign) continue;  // of another kind than those that taught this
                auto judged = [&](double p) {  // by what it adds to the base rate
                    return 1 / (1 + std::exp(-odds(p) - s[0][i] + learner.base(k)));
                };
                t.blind = judged(t.blind);
                if (!t.known()) t.p = judged(t.p);
            }
        LOG("reading frames");
    }
};

}  // namespace weft::rg
