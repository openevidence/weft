// Introns where the annotation has them. An aligner prefers introns with the usual bases at their ends, and overlooks exons of
// a few bases: it puts an intron some bases off its place, or one over two of them. If the annotation has introns close by,
// the bases of the read tell which ones it crosses: those with which it has fewer differences from the genome.
#pragma once
#include "genome.hpp"
#include "guide.hpp"

namespace weft::rg {

// Some bases in a row of a read. Their differences from a sequence are counted for many bases at once, as Myers (1999) and
// Hyyro (2003) describe
class Piece {
    typedef unsigned __int128 Bits;
    const string s;
    array<Bits, 5> eq[2] = {};  // where it has each base; and the same, counted from its end

  public:
    static constexpr int MOST = 128;
    explicit Piece(string x) : s(std::move(x)) {
        const int m = std::min(size(), MOST);
        for (int i = 0; i < m; ++i) {
            const unsigned char b = (unsigned char)s[i];
            if (b < 4) eq[0][b] |= (Bits)1 << i, eq[1][b] |= (Bits)1 << (m - 1 - i);
        }
    }
    int size() const { return s.size(); }
    // The differences between its first i bases and all of these, for every i; or its last i, and both from their ends on
    vector<int> differences(const char* t, int n, bool back) const {
        Bits more = ~(Bits)0, less = 0;  // where one base of the piece more is one difference more, or one less
        for (int j = 0; j < n; ++j) {
            const unsigned char b = (unsigned char)t[back ? n - 1 - j : j];
            const Bits e = eq[back][b < 5 ? b : 4], x = e | less, d = (((x & more) + more) ^ more) | x;
            const Bits up = (less | ~(d | more)) << 1 | 1, down = (more & d) << 1;
            more = down | ~(d | up), less = up & d;
        }
        vector<int> D(size() + 1, n);
        for (int i = 0; i < size(); ++i) D[i + 1] = D[i] + (int)(more >> i & 1) - (int)(less >> i & 1);
        return D;
    }
    // Where it crosses from the first t bases of a sequence to the others, with as few differences as it can; and how many
    // right bases there are in a row there, on the side that has fewer
    pair<int, int> crosses(const string& x, int t, int most) const {
        const auto a = differences(x.data(), t, false), b = differences(x.data() + t, x.size() - t, true);
        int least = INT32_MAX;
        pair<int, int> best(-1, 0);  // right bases, and the place
        for (int i = 0; i <= size(); ++i) {
            const int d = a[i] + b[size() - i];
            if (d > least) continue;
            int l = 0, r = 0;
            while (l < most && l < i && l < t && s[i - 1 - l] == x[t - 1 - l] && x[t - 1 - l] < 4) ++l;
            while (r < most && i + r < size() && t + r < (int)x.size() && s[i + r] == x[t + r] && x[t + r] < 4) ++r;
            if (d < least || std::min(l, r) > best.first) best = {std::min(l, r), i};
            least = d;
        }
        return {best.second, best.first};
    }
};

class Mend {
    static constexpr int NEAR = 32,    // so many bases off is close by, and so many of an exon are few
                         BESIDE = 10;  // bases of the exons around are compared, too
    const Genome& G;
    const Guide& guide;

    // The introns of annotated transcripts that begin near the begin of x and end near its end
    template <class Fn>
    void close_by(int c, int strand, Block x, Fn fn) const {
        if (strand) x = {-x.second, -x.first};
        const auto& K = guide.on(c, strand);
        for (auto p = K.find({x.first - NEAR, INT32_MIN}, 0); p != K.place.end() && p->intron.first <= x.first + NEAR; ++p) {
            const Block *a = K.introns(p->of) + p->number, *end = K.introns(p->of) + K.length(p->of);
            int few = 0;
            for (const Block* b = a; b != end; ++b) {
                if (b != a) few += b->first - b[-1].second;
                if (few > NEAR || b->second > x.second + NEAR) break;
                if (b->second >= x.second - NEAR && fn(a, b + 1)) return;
            }
        }
    }

  public:
    static constexpr int WIDE = NEAR + BESIDE;  // bases on each side of an intron
    Mend(const Genome& g, const Guide& k) : G(g), guide(k) {}
    bool empty() const { return guide.empty() || G.empty(); }
    // Is it not annotated, but are others close by? Neighbours ask for the same ones: each thread keeps the last answers
    bool off(int c, int strand, Block x) const {
        struct Known {
            int c = -1, strand = 0;
            Block x;
            bool off = false;
        };
        auto& kept = Own::the<array<Known, 1 << 12>>();
        Known& k = kept[mix(((u64)(u32)x.first << 32 | (u32)x.second) + 3 * c + strand) % kept.size()];
        if (k.c == c && k.strand == strand && k.x == x) return k.off;
        k.c = c, k.strand = strand, k.x = x, k.off = false;
        if (!guide.shows(c, strand, x)) close_by(c, strand, x, [&](const Block*, const Block*) { return k.off = true; });
        return k.off;
    }
    // What a piece of a read shows between two places of the genome, if these are its introns by the alignment: those, or
    // annotated ones close by, and the right bases beside each. Returns how many differences less these have and one more,
    // or 0 if it stays as it is
    int better(int c, int strand, const Piece& piece, Block around, const vector<Block>& in, vector<Block>& best,
                vector<int>& right) const {
        auto sequence = [&](const vector<Block>& in, vector<int>* at) {
            string s;
            int from = around.first;
            for (size_t k = 0; k <= in.size(); ++k) {
                const int to = k < in.size() ? in[k].first : around.second;
                for (int x = from; x < to; ++x) s += (char)G.base(c, x);
                if (k < in.size()) from = in[k].second;
                if (at && k < in.size()) at->push_back(s.size());
            }
            return s;
        };
        auto cost = [&](const string& s) {
            return piece.differences(s.data(), s.size(), false).back();
        };
        const Block x(in[0].first, in.back().second);
        vector<vector<Block>> tried;
        const int now = cost(sequence(in, nullptr));
        pair<int, int> least(now, INT32_MAX);  // differences, and bases off
        best.clear();
        close_by(c, strand, x, [&](const Block* a, const Block* b) {
            vector<Block> v(a, b);
            if (strand) {
                std::reverse(v.begin(), v.end());
                for (auto& y : v) y = {-y.second, -y.first};
            }
            if (v[0].first <= around.first || v.back().second >= around.second || std::find(tried.begin(), tried.end(), v) != tried.end())
                return false;
            const pair<int, int> here(cost(sequence(v, nullptr)), std::abs(v[0].first - x.first) + std::abs(v.back().second - x.second));
            if (here < least) least = here, best = v;
            tried.push_back(std::move(v));
            return false;
        });
        if (best.empty()) return 0;
        vector<int> at;
        const string s = sequence(best, &at);
        right.clear();
        for (int t : at) right.push_back(piece.crosses(s, t, BESIDE).second);
        return now - least.first + 1;
    }
};

}  // namespace weft::rg
