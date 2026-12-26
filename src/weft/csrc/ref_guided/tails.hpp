// An aligner cuts a read where only a few of its bases are left beyond an intron, or draws them on into the intron.
// These bases tell whether the molecule went on: if they fit the exon after an intron that other molecules show there,
// it did. Most long reads that seem to begin or end at a splice site do so for this reason alone.
#pragma once
#include "sample.hpp"

namespace weft::rg {

class Onward {
    static constexpr int NEAR = 10;  // bases: an alignment may end this far from the splice site
    static constexpr int BAND = 5;   // greatest number of bases that are missing or too many
    struct Way {
        int at, to;  // the splice site where the alignment ends, and the one where it goes on
        float reads;
        bool operator<(const Way& o) const { return std::tie(at, to) < std::tie(o.at, o.to); }
    };
    const Genome& G;
    const int c;
    vector<Way> way[2][2];  // by end of the molecule, and strand
    struct Step {
        int score = 0, bases = 0, used = 0;  // bases of the next exon, and of the tail up to there
        int off = 0;                         // bases from the end of the alignment to the splice site
        const Way* w = nullptr;
    };
    // the j-th base beyond a border, outwards
    int beyond(int side, int border, int j) const { return G.base(c, side ? border + j : border - 1 - j); }
    // The best way on from an alignment that ends at a place, with its first p bases of the tail before it
    Step step(int side, int strand, int end, int p, const Tails& T) const {
        Step best;
        const auto& W = way[side][strand];
        for (auto w = std::lower_bound(W.begin(), W.end(), Way{end - NEAR, INT32_MIN, 0});
             w != W.end() && w->at <= end + NEAR; ++w) {
            const int off = side ? w->at - end : end - w->at, from = p + std::min(0, off), rest = std::max(0, off),
                      n = T.size(side) - from;
            if (from < 0 || n < rest + Tails::ENOUGH) continue;
            int s[2][2 * BAND + 1], before = 0;  // scores of the tail up to i and the genome up to i + d - BAND
            Step x;
            for (int i = 0; i <= n; ++i) {
                int* now_ = s[i & 1];
                const int* up = s[~i & 1];
                const int a = i ? T.base(side, from + i - 1) : 0;
                for (int d = 0; d <= 2 * BAND; ++d) {
                    const int j = i + d - BAND;
                    int z = -1000;
                    if (!i && !j) z = 0;
                    if (j > 0 && d) z = std::max(z, now_[d - 1] - 2);
                    if (i && j >= 0 && d < 2 * BAND) z = std::max(z, up[d + 1] - 2);
                    if (i && j > 0)
                        z = std::max(
                            z, up[d] + (a == (j <= rest ? beyond(side, end, j - 1) : beyond(side, w->to, j - 1 - rest))
                                            ? Tails::right(side, a)
                                            : -2));
                    now_[d] = z;
                    if (j < 0) continue;
                    if (j <= rest) before = std::max(before, z);
                    if (j > rest && z > x.score) x.score = z, x.bases = j - rest, x.used = from + i;
                }
            }
            if (x.score - before < Tails::ENOUGH) continue;
            x.w = &*w, x.off = off;
            auto rank = [](const Step& s) {
                return std::tuple(s.score, s.w->reads, -std::abs(s.w->to - s.w->at), s.off);
            };
            if (!best.w || rank(x) > rank(best)) best = x;
        }
        return best;
    }
    int go(vector<Block>& b, int side, int strand, const Tails& T) const {  // the score of all steps
        int score = 0;
        for (int p = Tails::IN;;) {
            Block& e = side ? b.back() : b[0];
            const Step x = step(side, strand, side ? e.second : e.first, p, T);
            if (!x.w || (side ? x.w->at <= e.first : x.w->at >= e.second)) return score;
            (side ? e.second : e.first) = x.w->at;
            if (side)
                b.push_back({x.w->to, x.w->to + x.bases});
            else
                b.insert(b.begin(), {x.w->to - x.bases, x.w->to});
            score += x.score, p = x.used;
        }
    }

  public:
    Onward(const Sample& S, int chrom) : G(S.G), c(chrom) {
        for (int t : {0, 1}) {
            for (auto& x : S.trust[2 * c + t])
                way[1][t].push_back({x.left, x.right, x.reads}), way[0][t].push_back({x.right, x.left, x.reads});
            for (int s : {0, 1}) std::sort(way[s][t].begin(), way[s][t].end());
        }
    }
    // Extends a molecule at both ends; its strand is found on the way if it was not known. How many introns were added?
    int extend(vector<Block>& b, int& strand, const Tails& T) const {
        const size_t n = b.size();
        vector<Block> x[2] = {b, b};
        int score[2] = {0, 0};
        for (int t : {0, 1})
            if (strand == 2 || strand == t) score[t] = go(x[t], 0, t, T) + go(x[t], 1, t, T);
        if (score[0] == score[1]) return 0;  // neither, or it is open which
        strand = score[1] > score[0], b = std::move(x[strand]);
        return b.size() - n;
    }
};

}  // namespace weft::rg
