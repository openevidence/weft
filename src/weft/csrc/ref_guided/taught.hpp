// Transcripts of the annotation that the molecules show by themselves tell what real ones look like here.
#pragma once
#include "teacher.hpp"

namespace weft::rg {

class Taught {
    // The evidence for a transcript, and what the rest of the annotation says about it
    enum { ODDS = evidence::N, KEPT, WHOLE, FULL, INTRONS, SITES, BEFORE, AFTER, START, STOP, N };
    typedef array<Short, N> Known;
    static vector<Block> introns(const Transcript& t) {  // in the direction of transcription
        vector<Block> in(t.runs - 1);
        for (int k = 0; k + 1 < t.runs; ++k) in[k] = {t.exon(k).second, t.exon(k + 1).first};
        return in;
    }
    static Known look(const Guide& G, const Transcript& t) {
        Known x;
        std::copy(t.x.begin(), t.x.end(), x.begin());
        const double p = std::min(1 - 1e-4, std::max(1e-4, (double)t.blind));
        x[evidence::KNOWN] = 0, x[ODDS] = std::log(p / (1 - p));
        x[KEPT] = t.kept, x[WHOLE] = t.whole, x[FULL] = t.full;
        const vector<Block> in = introns(t);
        const auto o = G.on(t.home->chrom, t.home->strand).others(in.data(), in.size(), {t.lo, t.hi});
        x[INTRONS] = o.introns, x[SITES] = o.sites, x[BEFORE] = o.before, x[AFTER] = o.after;
        x[START] = lg(o.far[0]), x[STOP] = lg(o.far[1]);
        return x;
    }
    // Broken molecules leave parts of the transcripts that are there: those without some of the first introns, or of the
    // last ones. How large a share of these the annotation holds can be counted, by the number of their introns: at those
    // of its transcripts that the molecules suggest
    static vector<float> left_by_breaks(const Guide& G, const vector<Transcript*>& T, int th) {
        struct Parts {
            vector<double> all, held;
            void operator+=(const Parts& o) {
                const size_t n = std::max(all.size(), o.all.size());
                all.resize(n), held.resize(n);
                for (size_t i = 0; i < o.all.size(); ++i) all[i] += o.all[i], held[i] += o.held[i];
            }
        };
        const Parts P = sum<Parts>(T.size(), th, [&](size_t from, size_t to, Parts& p) {
            for (size_t i = from; i < to; ++i) {
                if (!T[i]->known()) continue;
                const vector<Block> in = introns(*T[i]);
                const auto& K = G.on(T[i]->home->chrom, T[i]->home->strand);
                const int n = in.size();
                if (n > (int)p.all.size()) p.all.resize(n), p.held.resize(n);
                for (int k = 1; k < n; ++k)
                    p.all[k] += 2, p.held[k] += (K.find(in.data() + n - k, k) >= 0) + (K.find(in.data(), k) >= 0);
            }
        });
        const double all = std::accumulate(P.all.begin(), P.all.end(), 0.0),
                     held = (std::accumulate(P.held.begin(), P.held.end(), 0.0) + 1) / (all + 2);
        vector<float> share(P.all.size());
        for (size_t k = 0; k < share.size(); ++k) share[k] = (P.held[k] + held) / (P.all[k] + 1);
        share.push_back(held);  // for those with more introns
        return share;
    }

  public:
    static void judge(const vector<Transcript*>& all, const Sample& S, int th) {
        // First those that the molecules would suggest without it, too. The others are all of the annotation
        auto alone = [](const Transcript* t) { return !t->told && !t->helped; };
        vector<Transcript*> T(all);
        const size_t n = T.size(), teachers = std::stable_partition(T.begin(), T.end(), alone) - T.begin();
        if (!teachers) return;
        vector<Known> x(n);
        vector<u8> parts(n);
        vector<Asked> asked(n);
        std::unordered_map<const Gene*, float> most;  // molecules that a transcript of the gene takes, as a logarithm
        for (size_t i = 0; i < teachers; ++i) {
            const float takes = T[i]->x[evidence::TAKES];
            const auto g = most.insert({T[i]->home, takes}).first;
            g->second = std::max(g->second, takes);
        }
        const vector<float> left = left_by_breaks(S.guide, vector<Transcript*>(T.begin(), T.begin() + teachers), th);
        in_pieces(n, 64, th, [&](size_t from, size_t to) {
            for (size_t i = from; i < to; ++i) {
                x[i] = look(S.guide, *T[i]);
                const int introns = T[i]->runs - 1;
                const Gene& g = *T[i]->home;
                const auto m = most.find(&g);
                const u8 kind = (x[i][INTRONS] < introns) + 2 * (m != most.end() && T[i]->x[evidence::TAKES] < m->second);
                asked[i] = {T[i]->known(), kind, x[i][BEFORE] + x[i][AFTER] > 0,
                            left[std::min(introns, (int)left.size() - 1)]};
                parts[i] = g.strand ? part(S.chrom[g.chrom], S.size[g.chrom], -T[i]->hi, -T[i]->lo)
                                    : part(S.chrom[g.chrom], S.size[g.chrom], T[i]->lo, T[i]->hi);
            }
        });
        Held held;
        const vector<float> real = teach<ODDS>(std::move(x), parts, asked, teachers, held, th);
        Sum before, after, in;
        size_t many = 0;
        for (size_t i = 0; i < n; ++i) {
            Transcript& t = *T[i];
            const double p = held.after(real[i], asked[i]);
            if (i >= teachers)  // if the molecules of another sample suggest it, it is real like others that are annotated
                t.p *= p;
            else if (asked[i].known)
                t.p = p, in += p, ++many;
            else if (t.p > 0)
                before += t.p, t.p = p, after += p;
        }
        LOG("the annotation holds %zu of %zu transcripts that the molecules suggest: %.1f%% of the real main ones, and %.1f%% of "
            "those that share an intron with others of it; %.1f%% and %.1f%% of the others; of the mistakes %.3f as large "
            "shares, and of parts of others with 1, 3 and 10 introns %.1f%%, %.1f%% and %.1f%%. %.0f of them are real, and of "
            "the others %.0f, or %.0f without it",
            many, teachers, 100 * held.real({}), 100 * held.real({false, 1}), 100 * held.real({false, 2}),
            100 * held.real({false, 3}), held.wrong({}) / held.real({}),
            100 * left[std::min<size_t>(1, left.size() - 1)], 100 * left[std::min<size_t>(3, left.size() - 1)],
            100 * left[std::min<size_t>(10, left.size() - 1)], (double)in, (double)after, (double)before);
    }
};

}  // namespace weft::rg
