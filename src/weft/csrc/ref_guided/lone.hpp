// Transcripts of the annotation with one exon. Molecules without introns lie wherever something is transcribed, and those of
// genomic DNA lie everywhere. If they are of such a transcript they fill its place, and none goes on beyond its ends. What
// that looks like in this sample the places beside it tell, on the same strand and as long, but moved by a half or a whole
// length: what lies there lies there by chance.
#pragma once
#include "teacher.hpp"

namespace weft::rg {

class Lone {
    static constexpr int BEYOND = 50;  // so many bases off do molecules of a transcript begin and end that is annotated
    static constexpr double SAME = 0.8;  // of the bases of the longer one are common to two that are the same
    enum { ODDS, IN, WHOLE, FULL, PASS, CHANCE, FILLED, LEFT, RIGHT, BEGIN, END, SPLICED, OTHER, LENGTH, N };
    typedef array<Short, N> Known;

    struct Seen {  // of the molecules that overlap a place
        i64 in[2] = {0, 0};               // fragments, and whole molecules, that lie within it
        i64 bases = 0;                    // which are so long, all together
        i64 full = 0, begin = 0, end = 0;  // those that fill it, and that begin and end where it does
        i64 pass = 0, spliced = 0, other = 0;  // that go on beyond it; with introns; of the other strand
        i64 doubt = 0;                         // of those within it, that may be of another place
        int from = INT32_MAX, to = INT32_MIN;
        u64 filled = 0;  // the 64ths of the place where they lie
        void operator+=(const Seen& o) {
            for (int k : {0, 1}) in[k] += o.in[k];
            bases += o.bases, full += o.full, begin += o.begin, end += o.end;
            pass += o.pass, spliced += o.spliced, other += o.other, doubt += o.doubt;
            from = std::min(from, o.from), to = std::max(to, o.to), filled |= o.filled;
        }
    };
    struct Place {
        int lo, hi, reach;  // on the chromosome; and where the last one ends that begins no later
        bool known;         // it is annotated, not moved
        Seen seen;
        int segment = -1;
    };
    static bool meet(const Place& p, int from, int to, int least) {
        return std::min(p.hi, to) - std::max(p.lo, from) >= least;
    }
    static void add(Seen& x, const Place& p, int strand, const Molecules& M, size_t i) {
        const Block *b = M[i], *end = b + M.blocks(i);
        const int n = M.copies[i], from = b->first, to = end[-1].second, size = p.hi - p.lo;
        if (!M.plain(i)) {
            x.spliced += (M.strand(i) == strand || M.strand(i) > 1) * n *
                         std::any_of(b, end, [&](const Block& q) { return q.first < p.hi && q.second > p.lo; });
            return;
        }
        if (from < p.lo - BEYOND || to > p.hi + BEYOND) {
            if (M.strand(i) != 1 - strand && meet(p, from, to, 1)) x.pass += n;
            return;
        }
        if (!meet(p, from, to, std::max(1, (to - from) / 2))) return;
        if (M.strand(i) == 1 - strand) {
            x.other += n;
            return;
        }
        x.in[M.whole(i)] += n, x.bases += (i64)n * (to - from);
        x.doubt += n * (M.doubt(i) > 0);
        x.full += n * meet(p, from, to, SAME * std::max(size, to - from));
        const bool left = std::abs(from - p.lo) <= BEYOND, right = std::abs(to - p.hi) <= BEYOND;
        x.begin += n * (strand ? right : left), x.end += n * (strand ? left : right);
        x.from = std::min(x.from, from), x.to = std::max(x.to, to);
        for (; b < end; ++b) {
            const int s = std::max(0, b->first - p.lo), e = std::min(size, b->second - p.lo);
            if (s >= e) continue;
            const int k = 64LL * s / size, l = (64LL * e - 1) / size;
            x.filled |= (~0ULL << k) & (~0ULL >> (63 - l));
        }
    }
    // Logarithm of how much better these fit a share of them, whatever it is, that lies within the place because it is of
    // it, than if all lay there by chance
    static double fits(double in, double pass, double chance) {
        static constexpr int STEPS = 64;
        double s = 0, top = -INFINITY, x[STEPS];
        for (int k = 0; k < STEPS; ++k) {
            const double share = (k + 0.5) / STEPS;
            x[k] = in * std::log(share / chance + 1 - share) + pass * std::log1p(-share), top = std::max(top, x[k]);
        }
        for (double v : x) s += std::exp(v - top) / STEPS;
        return top + std::log(s);
    }
    static Known look(const Place& p, int strand, double held) {
        const Seen& x = p.seen;
        const double size = p.hi - p.lo, n = x.in[0] + x.in[1], length = x.bases / n, room = size + 2 * BEYOND,
                     chance = std::max(1.0, room - length) / (room + length), filled = std::popcount(x.filled) / 64.0;
        Known k;
        // before anything is seen every second one is there, and none of those that were moved
        k[ODDS] = std::max(-30.0, fits(n, x.pass, chance) - n * std::max(0.0, std::log(SAME / std::max(filled, 1.0 / 64.0))) + std::log(held / (2 - held)));
        k[IN] = lg(n), k[WHOLE] = lg(x.in[1]), k[FULL] = lg(x.full), k[PASS] = lg(x.pass), k[CHANCE] = std::log(chance);
        k[FILLED] = filled, k[LENGTH] = std::log(size);
        const double left = (x.from - p.lo) / size, right = (p.hi - x.to) / size;
        k[LEFT] = strand ? right : left, k[RIGHT] = strand ? left : right;
        k[BEGIN] = lg(x.begin), k[END] = lg(x.end), k[SPLICED] = lg(x.spliced), k[OTHER] = lg(x.other);
        return k;
    }

  public:
    static void find(Sample& S, int th) {
        const int n = 2 * S.chrom.size();
        vector<vector<Place>> P(n);
        size_t known = 0, all = 0;
        for (int t = 0; t < n; ++t) {
            auto& v = P[t];
            for (Block b : S.guide.on(t / 2, t % 2).plain) {
                if (t % 2) b = {-b.second, -b.first};
                const int size = b.second - b.first, step = std::max(size, 4 * BEYOND) / 2;
                for (int k = -2; k <= 2; ++k) {
                    const i64 lo = (i64)b.first + (i64)k * step, hi = (i64)b.second + (i64)k * step;
                    if (lo >= 0 && hi <= S.size[t / 2])
                        v.push_back({(int)lo, (int)hi, 0, !k, {}}), known += !k, ++all;
                }
            }
            std::sort(v.begin(), v.end(), [](const Place& a, const Place& b) {
                return std::tie(a.lo, a.hi, a.known) < std::tie(b.lo, b.hi, b.known);
            });
            for (size_t i = 0; i < v.size(); ++i) v[i].reach = std::max(i ? v[i - 1].reach : 0, v[i].hi);
        }
        if (!known) return;
        for_segments(S.segment, 1, th, [&](int g, int, Source& F) {
            const Segment& G = S.segment[g];
            size_t from[2], to[2];
            vector<Seen> seen[2];
            for (int s : {0, 1}) {
                const auto& v = P[2 * G.chrom + s];
                from[s] = std::partition_point(v.begin(), v.end(), [&](const Place& p) { return p.reach <= G.from; }) - v.begin();
                to[s] = std::partition_point(v.begin(), v.end(), [&](const Place& p) { return p.lo < G.to; }) - v.begin();
                if (from[s] < to[s]) seen[s].resize(to[s] - from[s]);
            }
            if (seen[0].empty() && seen[1].empty()) return;
            F.each([&](const Molecules& M, size_t i) {
                const int x = M[i][0].first, y = M[i][M.blocks(i) - 1].second;
                for (int s : {0, 1}) {
                    if (seen[s].empty()) continue;
                    const auto& v = P[2 * G.chrom + s];
                    size_t k = std::partition_point(v.begin() + from[s], v.begin() + to[s], [&](const Place& p) { return p.lo < y; }) - v.begin();
                    for (; k-- > from[s] && v[k].reach > x;)
                        if (v[k].hi > x) add(seen[s][k - from[s]], v[k], s, M, i);
                }
            });
#pragma omp critical(lone)
            for (int s : {0, 1})
                for (size_t k = 0; k < seen[s].size(); ++k) {
                    Place& p = P[2 * G.chrom + s][from[s] + k];
                    const Seen& x = seen[s][k];
                    if (x.in[0] + x.in[1] > 0 && (p.segment < 0 || g < p.segment)) p.segment = g;
                    p.seen += x;
                }
        });
        vector<pair<int, Place*>> X;  // those where any molecule lies, by strand of a chromosome
        for (int t = 0; t < n; ++t)
            for (auto& p : P[t])
                if (p.seen.in[0] + p.seen.in[1] > 0) X.push_back({t, &p});
        // Copies that genes have without their introns are annotated, too, and molecules of the gene lie there by mistake, but
        // none beside them. So the annotation counts as far as the molecules are sure of their place, and only those places
        // teach where most of them are
        const auto doubt = [](const Place& p) { return p.seen.doubt / (double)(p.seen.in[0] + p.seen.in[1]); };
        const size_t teachers = std::stable_partition(X.begin(), X.end(), [&](auto& x) { return doubt(*x.second) < 0.5; }) - X.begin();
        if (!teachers) return;
        const double held = (double)known / all;
        vector<Known> x(X.size());
        vector<u8> parts(X.size());
        vector<Asked> asked(X.size());
        for (size_t i = 0; i < X.size(); ++i) {
            const auto& [t, p] = X[i];
            x[i] = look(*p, t % 2, held), asked[i] = {p->known, 0, true, (float)held};
            parts[i] = part(S.chrom[t / 2], S.size[t / 2], p->lo, p->hi);
        }
        Held law;
        const vector<float> real = teach<ODDS>(std::move(x), parts, asked, teachers, law, th);
        // Of those that are the same the one counts that most molecules fill
        struct Found {
            double p;
            int strand;
            const Place* at;
        };
        vector<Found> found;
        Sum there;
        size_t many = 0;
        for (size_t i = 0; i < X.size(); ++i)
            if (asked[i].known) {
                const Place& a = *X[i].second;
                const double l_intron = S.lasting(a.seen.bases / (double)(a.hi - a.lo));
                const double l_rna = 1.0 - (1.0 - l_intron) * (1.0 - S.stranded_evidence);
                const double d = doubt(a), p = l_rna * ((1 - d) * law.after(real[i], asked[i]) + d * real[i]);
                there += p, ++many;
                if (p > 0) found.push_back({p, X[i].first, X[i].second});
            }
        const auto along = [](const Found& f) {  // where it lies, in the direction of transcription
            return f.strand % 2 ? Block(-f.at->hi, -f.at->lo) : Block(f.at->lo, f.at->hi);
        };
        std::sort(found.begin(), found.end(), [&](const Found& a, const Found& b) {
            return std::make_tuple(a.strand, b.at->seen.full, b.p, along(a)) < std::make_tuple(b.strand, a.at->seen.full, a.p, along(b));
        });
        size_t taken = 0;
        for (size_t i = 0, first = 0; i < found.size(); ++i) {
            const Found& f = found[i];
            if (i && found[i - 1].strand != f.strand) first = taken;
            const Place& a = *f.at;
            bool same = false;
            for (size_t k = first; k < taken && !same; ++k) {
                const Place& b = *found[k].at;
                same = meet(a, b.lo, b.hi, SAME * std::max(a.hi - a.lo, b.hi - b.lo));
            }
            if (!same) found[taken++] = f;
        }
        found.resize(taken);
        // A gene that was found there without the annotation is this one. It still parts the exons beside it
        size_t reported = 0;
        for (auto& f : found) {
            const Place& p = *f.at;
            const int s = f.strand % 2;
            for (int g = p.segment; f.p >= 0.5 && g < (int)S.segment.size() && S.segment[g].chrom == S.segment[p.segment].chrom && S.segment[g].from < p.hi; ++g)
                for (auto& h : S.segment[g].alone)
                    if ((h.track == s || h.track == 2) && meet(p, h.lo, h.hi, (h.hi - h.lo) / 2)) h.known = true;
            S.segment[p.segment].alone.push_back({p.lo, p.hi, s, 3, p.lo, p.hi, {(double)p.seen.in[0], (double)p.seen.in[1]}, f.p});
            reported += f.p >= 0.5;
        }
        LOG("molecules lie at %zu of %zu annotated transcripts with one exon; %.0f of them are there, and %zu are more likely so than "
            "not", many, known, (double)there, reported);
    }
};

}  // namespace weft::rg
