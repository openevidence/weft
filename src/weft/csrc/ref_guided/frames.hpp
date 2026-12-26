// The sequence is a second witness, independent of the reads: transcripts that the reads take for real show what the
// reading frame of a real transcript looks like, and the others are judged by it.
#pragma once
#include "paths.hpp"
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
    static array<float, N> look(const Genome& G, const Transcript& t) {
        string s;
        int last = 0;  // the bases up to the last intron
        const int m = t.exon.size();
        for (int i = 0; i < m; ++i) {
            const Block& e = t.exon[t.strand ? m - 1 - i : i];
            last = s.size();
            G.read(t.chrom, t.strand, t.strand ? -e.second : e.first, t.strand ? -e.first : e.second, s);
        }
        int at, n;
        bool open;
        longest(s, at, n, open);
        array<float, N> x;
        x[STOP] = last - (at + n);  // beyond 50 bases the transcript decays
        x[OPEN] = open;
        x[LEAD] = at;
        return x;
    }

  public:
    static void judge(const vector<Transcript*>& T, const Sample& S, int th) {
        (void)th;
        const int n = T.size();
        vector<array<float, N>> x(n);
        vector<float> found(n);
        vector<u8> parts(n);
        Sum all;
        for (int i = 0; i < n; ++i) {
            const int c = T[i]->chrom;
            parts[i] = part(S.chrom[c], S.size[c], T[i]->exon[0].first, T[i]->exon.back().second);
            found[i] = T[i]->p;
            all += T[i]->p;
        }
        const double mean = all / n;
#pragma omp parallel for schedule(dynamic, 64) num_threads(th)
        for (int i = 0; i < n; ++i) x[i] = look(S.G, *T[i]);
        const Examples_<N> X(x, parts, vector<u8>(n, 0), 1, th);
        Learner_<N> learner(X);
        learner.fit(found, th);
        auto odds = [](double p) {
            p = std::min(1 - 1e-4, std::max(1e-4, p));
            return std::log(p / (1 - p));
        };
#pragma omp parallel for schedule(dynamic, 1024) num_threads(th)
        for (int i = 0; i < n; ++i) {
            if (!learner.has_train(0, parts[i])) continue;
            float s = 0;
            learner.unseen(x[i], parts[i], 0, &s);
            T[i]->p = 1 / (1 + std::exp(-odds(T[i]->p) - s + odds(mean)));
        }
        LOG("reading frames");
    }
};

}  // namespace weft::rg
