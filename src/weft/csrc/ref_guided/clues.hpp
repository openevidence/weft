// Introns that no alignment shows, but the ends of reads do. Where few bases of a read are left beyond an intron that no
// one knows, an aligner cuts them off or draws them on into the intron. They fit the exon on the other side, though: its
// begin lies as far away as the introns of this sample are long, behind sites like theirs, and not beyond the mate. How
// often such an end goes on over an intron that others show, over one that nobody shows, or into something else (an
// adapter, a tail, another molecule) is learned from all ends. Many ends at one place are no more evidence than the best
// of them, since they share what follows; ends on the other side of the intron are.
#pragma once
#include "likeness.hpp"

namespace weft::rg {

class Clues {
  public:
    struct Found {
        int left, right;
        double odds;
        int ends;  // on both sides
        bool operator<(const Found& o) const { return std::tie(left, right) < std::tie(o.left, o.right); }
    };
    vector<vector<Found>> found;  // by strand of a chromosome
    // the introns that alignments show, by strand of a chromosome; their reads, or 0 for mistakes
    struct Known {
        int left, right;
        float reads;
        bool operator<(const Known& o) const { return std::tie(left, right) < std::tie(o.left, o.right); }
    };

  private:
    static constexpr int KEY = 8;       // so many bases must be right to look for them far away
    static constexpr int SHORT = 20;    // bases: no intron is shorter
    static constexpr int AFTER = 6;     // an alignment may end so many bases before the exon does
    static constexpr int EDGE = 32;     // bases at the ends of a chromosome where none begins or ends
    static constexpr double TURN = -3;  // one in twenty bases: from here on it is something else
    static constexpr int ORDER = 9, LESS = 5;
    static constexpr float UNIT = 1.0f / 1024;  // of the small numbers in tables
    typedef vector<array<short, 4>> After;      // log likelihood ratio of a base after some others, against any base
    const Sample& S;
    const Likeness& L;
    const Likeness::Both& both;
    const vector<vector<Known>>& known;
    const int th;
    Likeness::Ratios five, three;
    array<array<float, 16>, 16> pair;                 // log likelihood ratios of the pairs of bases
    array<double, Likeness::LENGTHS> length, lengths;  // log likelihood of a length, and its likelihood
    int longest = 0;                                  // 99.9% of the introns are shorter
    float yes, no;                                    // for a base that is right, or wrong, against any base
    vector<double> pieces;                            // likelihood of the length of a pair
    After junk, after[2];                             // after LESS bases; after ORDER bases, and for the ends that taught this
    // How often an end goes on into something else, over a known intron and over a new one: if it is beside a known one or
    // not, for a molecule that fits in one place only, and for others
    array<array<double, 4>, 4> share;

    // One end of a molecule, outwards: to the left it is seen in the mirror, where positions are negative
    struct End {
        int at;             // where the alignment ends
        int mate;           // where its mate begins ahead of it, or INT32_MIN
        u16 reach, length;  // the bases of the molecule up to its end, and those of the mate
        u8 beyond;          // see Tail
        bool several;       // the molecule fits in several places
        u64 word[2];
        int size() const { return Tail::IN + beyond; }
        int base(int k) const { return word[k >> 5] >> 2 * (k & 31) & 3; }
        u64 content() const { return mix(mix(word[0] + SALT) ^ word[1]) + beyond; }
        bool operator<(const End& o) const {
            const auto a = std::tie(at, mate, reach, length, beyond, several), b = std::tie(o.at, o.mate, o.reach, o.length, o.beyond, o.several);
            return a != b ? a < b : std::tie(word[0], word[1]) < std::tie(o.word[0], o.word[1]);
        }
    };
    struct Clue {  // what may lie beyond an end: likelihood ratios against something else
        double known = 0, fresh = 0, best = 0;  // all known introns, all new ones, the best of these
        double other = 0;                       // gaps that are no introns, at the same places
        float prior = 0, alone = 0;             // of the best one: before the end is seen; and what the bases around it say
        int left = 0, right = 0;
        u8 strand = 0;
        u8 kind = 0;  // of its shares
    };
    struct Way {  // a known intron, outwards
        int l, r;
        float reads;
        bool operator<(const Way& o) const { return std::tie(l, r) < std::tie(o.l, o.r); }
    };

    // The genome ahead of some ends, outwards, page after page. A page knows where introns may end on it, by the bases
    // that follow
    class Road {
        static constexpr int BITS = 16, SIZE = 1 << BITS, MARGIN = 128;
        struct Page {
            bool open = false;
            int number = 0;
            string text;        // with a margin on both sides
            vector<u16> first;  // of the places, by the bases that follow
            vector<int> place;  // twice the distance from the begin of the page, and the strand
            const char* at(int x) const { return text.data() + MARGIN + (x - number * SIZE); }
        };
        const Sample& S;
        vector<Page> page;  // the last ones
        int chrom = 0, side = 0;
        string away;
        vector<std::pair<u32, int>> v;

        // Places where an intron may end, on one strand or the other: behind AG, or AC and GC
        template <class Fn>
        static void stops(const char* g, int n, Fn fn) {
            static constexpr u64 ALL = 0x0101010101010101;
            auto is = [](u64 x, int base) { return ~((x ^ base * ALL) + 0x7f * ALL) & 0x80 * ALL; };  // eight bases at once
            for (int i = 0; i < n; i += 8) {
                u64 x, y;
                memcpy(&x, g + i - 2, 8), memcpy(&y, g + i - 1, 8);
                const u64 other = is(y, 1) & (is(x, 0) | is(x, 2));
                for (u64 m = (is(x, 0) & is(y, 2)) | other; m; m &= m - 1) {
                    const int k = std::countr_zero(m);
                    if (i + k / 8 < n) fn(i + k / 8, (int)(other >> k & 1));
                }
            }
        }
        void read(int from, int to, string& s) const {
            const int low = side ? 0 : -S.size[chrom], high = side ? S.size[chrom] : 0;
            const int a = std::min(to, std::max(from, low)), b = std::max(a, std::min(to, high));
            s.assign(a - from, 4);
            if (a < b) S.G.read(chrom, !side, a, b, s);
            s.resize(to - from, 4);
        }
        const Page& open(int number) {
            const int n = page.size();
            Page& p = page[(number % n + n) % n];
            if (p.open && p.number == number) return p;
            p.open = true, p.number = number;
            read(number * SIZE - MARGIN, (number + 1) * SIZE + MARGIN, p.text);
            const char* g = p.at(number * SIZE);
            p.first.assign((1 << 2 * KEY) + 2, 0), v.clear();
            stops(g, SIZE, [&](int x, int strand) {
                u32 k;
                if (key(g + x, k)) ++p.first[k + 2], v.push_back({k, 2 * x + strand});
            });
            for (size_t k = 1; k < p.first.size(); ++k) p.first[k] += p.first[k - 1];
            p.place.resize(v.size());
            for (auto& x : v) p.place[p.first[x.first + 1]++] = x.second;
            return p;
        }

      public:
        explicit Road(const Sample& S_, int longest) : S(S_), page(longest / SIZE + 3) {}
        void go(int chrom_, int side_) {
            chrom = chrom_, side = side_;
            for (auto& p : page) p.open = false;
        }
        static bool key(const char* b, u32& k) {  // KEY bases, if they are known
            u64 x;
            memcpy(&x, b, 8);
            if (x & 0x0404040404040404) return false;
            x = (x | x >> 6) & 0x000f000f000f000f, x = (x | x >> 12) & 0x000000ff000000ff;
            k = (x | x >> 24) & 0xffff;
            return true;
        }
        const char* at(int x) { return open(x >> BITS).at(x); }  // not far from the last places
        const char* elsewhere(int x) { return read(x, x + MARGIN, away), away.data(); }
        // fn(place, bases there, strand)
        template <class Fn>
        void each(int from, int to, Fn fn) {  // from one place to another
            for (int a = from; a <= to;) {
                const int end = std::min<i64>((i64)((a >> BITS) + 1) * SIZE - 1, to);
                const char* g = at(a);
                stops(g, end - a + 1, [&](int x, int strand) { fn(a + x, g + x, strand); });
                a = end + 1;
            }
        }
        template <class Fn>
        void each(int from, int to, u32 key, int strand, Fn fn) {  // where these bases follow
            for (int k = from >> BITS; k <= to >> BITS; ++k) {
                const Page& p = open(k);
                for (u32 i = p.first[key]; i < p.first[key + 1]; ++i) {
                    const int x = k * SIZE + (p.place[i] >> 1);
                    if ((p.place[i] & 1) == strand && x >= from && x <= to) fn(x, p.at(x));
                }
            }
        }
    };
    static_assert(KEY == 8);

    struct Score {                          // of one end
        float go[Tail::IN + AFTER + 1];     // the first bases go on along the genome
        float rest[Tail::IN + Tail::OUT + 1];  // from here on it is something else
        char b[Tail::IN + Tail::OUT];
        int n;
        double none;  // it goes on along the genome to where the alignment ends, and then into something else
    };
    void score(const End& e, const char* g, Score& s) const {  // g: the genome from the end on
        static constexpr u32 FEW = (1 << 2 * LESS) - 1, SOME = (1 << 2 * ORDER) - 1;
        s.n = e.size();
        int x[Tail::IN + Tail::OUT], sum = 0;
        u32 k = 0;
        for (int i = 0; i < s.n; ++i) {
            const int b = e.base(i);
            x[i] = i < LESS ? 0 : i < ORDER ? junk[k & FEW][b] : after[i >= Tail::IN][k & SOME][b];
            s.b[i] = b, k = k << 2 | b;
        }
        s.rest[s.n] = 0;
        for (int i = s.n; i--;) s.rest[i] = (sum += x[i]) * UNIT;
        s.go[0] = 0;
        for (int i = 0; i < Tail::IN + AFTER; ++i) {
            const bool right = i < s.n && g[i - Tail::IN] == s.b[i];
            s.go[i + 1] = i < Tail::IN ? s.go[i] + (right ? yes : no) : right ? s.go[i] : -1e9f;
        }
        s.none = s.go[Tail::IN] + s.rest[Tail::IN];
        for (int k = 0; k < Tail::IN; ++k) s.none = std::max<double>(s.none, s.go[k] + s.rest[k] + TURN);
    }
    // the bases from the k-th on lie on the genome, up to where something else begins
    double fits(const Score& s, int k, const char* g) const {
        double x = 0, best = -1e9;
        for (int i = k; i < s.n && x > best - 20; ++i) {
            x += *g++ == s.b[i] ? yes : no;
            best = std::max(best, x + (i + 1 < s.n ? s.rest[i + 1] + TURN : 0));
        }
        return best;
    }
    double size(int l) const { return l < SHORT ? -50 : length[Likeness::bin(l)]; }
    double piece(int l) const { return l < 0 || l >= (int)pieces.size() ? pieces.back() : pieces[l]; }
    // The mate lies on the same exon, or on another one, as likely as not
    double mate(const End& e, int skip) const {  // over an intron so long
        const int far = e.mate - e.at - skip;
        return (piece(e.reach + far + e.length) + lengths[Likeness::bin(std::max(far, SHORT))]) / 2;
    }
    double mate(const End& e, int l, int r) const {  // log likelihood ratio of its place, if there is this intron
        if (e.mate == INT32_MIN) return 0;
        if (r <= e.mate + 3) return std::log(mate(e, r - l) / mate(e, 0));
        return l > e.mate + 3 ? 0 : -20;  // it lies inside
    }
    // the sites of an intron whose begin, or end, is at g; outwards, or in the mirror
    template <int L>
    static double site(const Likeness::Ratios& r, const char* g, bool turn) {
        double x = 0;
        int a = 4;
        for (int i = 0; i < L; ++i) {
            const int b = turn ? 3 - g[L - 1 - i] : g[i];
            if (b < 0 || b > 3) return -20;
            x += r[i][a][b], a = b;
        }
        return x;
    }
    // log likelihood ratio of the site at the begin of an intron, seen outwards; strand 1: it is its 3' site
    double begin(const char* g, int strand) const {
        return strand ? std::log(both.usual(1, site<Likeness::L3>(three, g - Likeness::OUT3, true)))
                      : std::log(both.usual(0, site<Likeness::L5>(five, g - Likeness::OUT5, false)));
    }
    double end(const char* g, int strand) const {
        return strand ? std::log(both.usual(0, site<Likeness::L5>(five, g - Likeness::IN5, true)))
                      : std::log(both.usual(1, site<Likeness::L3>(three, g - Likeness::IN3, false)));
    }
    static int two(const char* g) { return g[0] > 3 || g[1] > 3 ? -1 : g[0] * 4 + g[1]; }
    static int turn(int two) { return 15 - ((two & 3) << 2 | two >> 2); }  // on the other strand
    static constexpr int GT = 11, GC = 9;
    static bool begins(int b, int strand) { return strand ? b == 7 : b == GT || b == GC; }  // 7: CT, that is AG
    double both_(int b, int e, int strand) const { return strand ? pair[turn(e)][turn(b)] : pair[b][e]; }

    // What may lie beyond an end. The known introns lie in order; next: those before it lie behind the end
    Clue look(const End& e, const vector<Way>& way, size_t& next, int low, int high, Road& road) const {
        Clue c;
        Score s;
        const char* g = road.at(e.at);
        score(e, g, s);
        while (next < way.size() && way[next].l <= e.at - Tail::IN) ++next;
        double all = 0, sum = 0;
        for (size_t z = next; z < way.size() && way[z].l <= e.at + std::min<int>(AFTER, e.beyond); ++z) {
            const Way& x = way[z];
            if (!x.reads) continue;
            all += x.reads;
            const int k = Tail::IN + x.l - e.at;
            if (s.n - k < 3 || s.go[k] < -1e8f) continue;
            const char* there = x.r - e.at <= longest ? road.at(x.r) : road.elsewhere(x.r);
            sum += x.reads * std::exp(std::min(300.0, s.go[k] - s.none + fits(s, k, there) + mate(e, x.l, x.r)));
        }
        c.kind = (all > 0) + 2 * e.several;
        if (all) c.known = sum / all;
        // new ones: near the mate everywhere, elsewhere by their first bases
        for (int k = 1; k <= Tail::IN + std::min<int>(AFTER, e.beyond); ++k) {
            const int l = e.at + k - Tail::IN, n = s.n - k;
            if (n < Tail::ENOUGH || l < low || l > high || s.go[k] < -1e8f) continue;
            const char* here = g + (l - e.at);
            const int b = two(here);
            for (int strand : {0, 1}) {
                if (!begins(b, strand)) continue;
                const double before = s.go[k] - s.none, at = begin(here, strand);
                auto add = [&](int r, const char* there, double fit) {
                    for (size_t z = next; z < way.size() && way[z].l <= l; ++z)
                        if (way[z].l == l && way[z].r == r) return;
                    const double alone = at + end(there, strand), gap = both_(b, two(there - 2), strand) + size(r - l),
                                 shown = before + fit + mate(e, l, r) + gap, x = std::exp(std::min(300.0, shown + alone));
                    c.fresh += x, c.other += std::exp(std::min(300.0, shown));
                    if (x > c.best || (x == c.best && r < c.right))
                        c.best = x, c.prior = std::exp(gap + alone), c.alone = std::exp(alone), c.left = l, c.right = r, c.strand = strand;
                };
                const int far = std::min(l + longest, high);
                int near = INT32_MAX;  // from here on to a bit behind the begin of the mate
                if (e.mate != INT32_MIN && e.mate - l > SHORT) {
                    near = std::max(l + SHORT, e.mate - (int)S.longest);
                    road.each(near, std::min(e.mate + 3, far), [&](int r, const char* there, int its) {
                        if (its != strand || *there != s.b[k]) return;
                        const double fit = fits(s, k, there);
                        if (fit >= Tail::ENOUGH * yes - 0.01) add(r, there, fit);
                    });
                }
                u32 key;
                if (n < KEY || !Road::key(s.b + k, key)) continue;
                road.each(l + SHORT, far, key, strand, [&](int r, const char* there) {
                    if (r < near || r > e.mate + 3) add(r, there, fits(s, k, there));
                });
            }
        }
        return c;
    }
    // The ends of some molecules: fn(side, end)
    template <class Fn>
    static void take(const Molecules& M, Fn fn) {
        for (size_t i = 0; i < M.size(); ++i) {
            if (!M.ends[i]) continue;
            const Block* b = M[i];
            const int n = M.blocks(i), cut = M.cut[i];
            int size_[2] = {0, 0};  // of both parts
            for (int k = 0; k < n; ++k) size_[k >= cut] += b[k].second - b[k].first;
            for (int e = 0, k = 0; e < 4; ++e) {
                if (!(M.ends[i] >> e & 1)) continue;
                const Tail& t = M.tail[M.at[i] + k++];
                const int part = cut < n && e > 1, side = cut < n ? e & 1 : e;
                End x{0, INT32_MIN, 0, 0, (u8)t.beyond, M.several(i), {t.word[0], t.word[1]}};
                x.at = side ? b[part || cut == n ? n - 1 : cut - 1].second : -b[part ? cut : 0].first;
                x.reach = std::min(size_[part], 65535);
                if (cut < n && part != side) {
                    x.length = std::min(size_[1 - part], 65535);
                    x.mate = side ? b[cut].first : -b[cut - 1].second;
                }
                if (!side) {
                    for (u64& w : x.word) w = ~w;
                    if (x.size() < 64) x.word[1] &= x.size() > 32 ? (1ULL << 2 * (x.size() - 32)) - 1 : 0;
                    if (x.size() < 32) x.word[0] &= (1ULL << 2 * x.size()) - 1;
                }
                fn(side, x);
            }
        }
    }
    // What else follows an end: the bases beyond them, of one end for every place
    void learn_others(const vector<std::pair<int, int>>& piece, size_t ends) {
        static constexpr size_t ENOUGH = 1 << 17;  // places
        const u64 share = ends <= ENOUGH ? ~0ULL : (u64)std::ldexp((double)ENOUGH / ends, 64);
        struct Place {  // measured from the end of the chromosome behind the read
            u64 key, rank;
            int side;
            End e;
            bool operator<(const Place& o) const { return std::tie(key, side, rank) < std::tie(o.key, o.side, o.rank); }
            bool operator==(const Place& o) const { return key == o.key && side == o.side; }
        };
        vector<Place> P;
        each_of(piece.size(), th, [&](size_t j) {
            const int c = piece[j].first;
            u64 h = 0;
            for (char x : S.chrom[c]) h = mix(h + (u8)x);
            Molecules M;
            S.read[c][piece[j].second].open(M);
            vector<Place> p;
            take(M, [&](int s, const End& e) {
                const u64 key = mix(h + (s ? e.at : S.size[c] + e.at) / 64);
                if (key <= share && e.beyond >= LESS) p.push_back({key, ~((u64)e.beyond << 32) - (e.content() >> 32), s, e});
            });
            std::sort(p.begin(), p.end());
            p.erase(std::unique(p.begin(), p.end()), p.end());
#pragma omp critical(place)
            P.insert(P.end(), p.begin(), p.end());
        });
        std::sort(P.begin(), P.end());
        vector<array<u32, 4>> words(1 << 2 * ORDER, array<u32, 4>{}), few(1 << 2 * LESS, array<u32, 4>{});
        array<double, 4> any{1, 1, 1, 1};
        for (size_t i = 0; i < P.size(); ++i) {
            if (i && P[i] == P[i - 1]) continue;
            const End& t = P[i].e;
            u32 k = 0;
            for (int z = 0; z < t.size(); ++z) {
                const int b = t.base(z);
                if (z >= Tail::IN) ++few[k & (few.size() - 1)][b], ++words[k & (words.size() - 1)][b], ++any[b];
                k = k << 2 | b;
            }
        }
        const double all = any[0] + any[1] + any[2] + any[3];
        auto number = [](double x) { return (short)std::lrint(std::max(-30.0, std::min(30.0, x)) / UNIT); };
        vector<array<double, 4>> less(few.size());
        junk.resize(few.size());
        for (size_t k = 0; k < few.size(); ++k) {
            const double s = (double)few[k][0] + few[k][1] + few[k][2] + few[k][3];
            for (int b = 0; b < 4; ++b)
                less[k][b] = (few[k][b] + 16 * any[b] / all) / (s + 16) * 4, junk[k][b] = number(std::log(less[k][b]));
        }
        for (int own : {0, 1}) {  // an end does not speak for itself
            after[own].resize(words.size());
#pragma omp parallel for num_threads(th)
            for (size_t k = 0; k < words.size(); ++k) {
                const auto& w = words[k];
                const double s = (double)w[0] + w[1] + w[2] + w[3];
                for (int b = 0; b < 4; ++b) {
                    const int out = own && w[b];
                    after[own][k][b] = number(std::log((w[b] - out + less[k & (few.size() - 1)][b]) / (s - out + 4) * 4));
                }
            }
        }
    }

  public:
    // repeats: how much more often the two ends of a gap that is no intron are so alike than those of an intron
    Clues(const Sample& S_, const Likeness& L_, const Likeness::Both& both_, const array<double, Likeness::LENGTHS>& often,
          const array<double, Likeness::ALIKE>& repeats, double wrong, const vector<vector<Known>>& known_, int threads)
        : S(S_), L(L_), both(both_), known(known_), th(threads) {
        const int n = S.read.size();
        found.resize(2 * n);
        double all = 0, sum = 0;
        for (double x : L.length) all += x;
        if (all < 1) return;  // nothing shows what introns are like here
        for (int i = 0; i < Likeness::LENGTHS && sum <= 0.999 * all; ++i)
            sum += L.length[i], longest = (int)std::exp2(std::min(25.0, (i + 1) / 4.0));
        for (int i = 0; i < Likeness::LENGTHS; ++i)
            lengths[i] = often[i] / std::max(1.0, std::exp2((i + 1) / 4.0) - std::exp2(i / 4.0)), length[i] = std::log(lengths[i]);
        five = L.ratios(0), three = L.ratios(1);
        for (int a = 0; a < 16; ++a)
            for (int b = 0; b < 16; ++b) pair[a][b] = std::log(both.pair[a][b] / (both.any[a] * both.any[b]));
        yes = std::log(4 * (1 - wrong)), no = std::log(4 * wrong / 3);
        pieces.assign(S.lengths.size(), 0);
        for (int l = 0; l < (int)pieces.size(); ++l) {
            for (int d = -5; d <= 5; ++d)
                if (l + d >= 0 && l + d < (int)pieces.size()) pieces[l] += S.lengths[l + d] / 11;
            pieces[l] += 1e-7;
        }
        pieces.back() = 1e-7;
        size_t ends = 0;
        vector<std::pair<int, int>> piece;  // of the molecules
        for (int c = 0; c < n; ++c)
            for (int k = 0; S.G.size(c) && k < (int)S.read[c].size(); ++k)
                if (S.read[c][k].ends) piece.push_back({c, k}), ends += S.read[c][k].ends;
        if (!ends) return;
        learn_others(piece, ends);
        struct Seen {  // those that may go on; likelihood ratios as in Clue
            float known, fresh, other, best, prior, alone;
            int left, right;
            u8 side, strand, kind;
            u32 n;  // so many that are alike
            bool operator==(const Seen& o) const {
                return std::tie(known, fresh, other, best, prior, left, right, side, strand, kind) ==
                       std::tie(o.known, o.fresh, o.other, o.best, o.prior, o.left, o.right, o.side, o.strand, o.kind);
            }
        };
        vector<vector<Seen>> seen(piece.size());
        vector<array<double, 4>> rest(piece.size(), array<double, 4>{});
        struct Work {  // of a thread
            Road road;
            vector<End> E[2];
            vector<Way> way;
        };
        vector<std::unique_ptr<Work>> work(th);
        each_of(piece.size(), th, [&](size_t j) {
            auto& mine = work[omp_get_thread_num()];
            if (!mine) mine.reset(new Work{Road(S, longest), {}, {}});
            Road& road = mine->road;
            auto& E = mine->E;
            auto& way = mine->way;
            const int c = piece[j].first;
            for (auto& e : E) e.clear();
            {
                Molecules M;
                S.read[c][piece[j].second].open(M);
                take(M, [&](int side, const End& e) { E[side].push_back(e); });
            }
            for (int side : {0, 1}) {
                auto& e = E[side];
                if (e.empty()) continue;
                std::sort(e.begin(), e.end());
                way.clear();
                for (int s : {0, 1})
                    for (auto& x : known[2 * c + s]) {
                        const Way w = side ? Way{x.left, x.right, x.reads} : Way{-x.right, -x.left, x.reads};
                        if (w.l > e[0].at - Tail::IN && w.l <= e.back().at + AFTER) way.push_back(w);
                    }
                std::sort(way.begin(), way.end());
                road.go(c, side);
                size_t next = 0;
                for (auto& x : e) {
                    const Clue y = look(x, way, next, (side ? 0 : -S.size[c]) + EDGE, (side ? S.size[c] : 0) - EDGE, road);
                    if (y.known < 1e-3 && y.fresh < 1e-3 && y.other < 1e-3) {
                        ++rest[j][y.kind];
                        continue;
                    }
                    const double unit = std::max(1.0, std::max({y.known, y.fresh, y.other}) / 1e30);  // for numbers of 32 bits
                    const Seen z{(float)(y.known / unit), (float)(y.fresh / unit), (float)(y.other / unit), (float)(y.best / unit), y.prior,
                                 y.alone, y.left, y.right, (u8)side, y.strand, y.kind, 1};
                    if (seen[j].size() && seen[j].back() == z)
                        ++seen[j].back().n;
                    else
                        seen[j].push_back(z);
                }
            }
            seen[j].shrink_to_fit();
        });
        // How often ends go on
        array<double, 4> others{};
        for (auto& x : rest)
            for (int k = 0; k < 4; ++k) others[k] += x[k];
        for (int k = 0; k < 4; ++k) share[k] = {0.9, k % 2 ? 0.05 : 0, 0.05, 0.05};
        auto all_ = [&](const Seen& x) {
            const auto& s = share[x.kind];
            return s[0] + s[1] * x.known + s[2] * x.fresh + s[3] * x.other;
        };
        int rounds = 0;
        for (double before = -1; rounds < 100; ++rounds) {
            array<array<Sum, 4>, 4> n{};
            for (int k = 0; k < 4; ++k) n[k][0] += others[k];
            for (auto& v : seen)
                for (auto& x : v) {
                    const auto& s = share[x.kind];
                    const double z = x.n / all_(x);
                    n[x.kind][0] += s[0] * z, n[x.kind][1] += s[1] * x.known * z, n[x.kind][2] += s[2] * x.fresh * z,
                        n[x.kind][3] += s[3] * x.other * z;
                }
            double fresh = 0;
            for (int k = 0; k < 4; ++k) {
                double s = 0;
                for (int z = 0; z < 4; ++z) s += share[k][z] = z == 1 && k % 2 == 0 ? 0 : n[k][z] + 0.5;
                for (double& x : share[k]) x /= s;
                fresh += n[k][2];
            }
            if (std::fabs(fresh - before) < 0.5) break;
            before = fresh;
        }
        // The new ones: as likely as the best end on each side makes them
        struct Odds {
            double side[2] = {0, 0}, prior = 0, other = 0;
            int n = 0;
        };
        std::map<tuple<int, int, int>, Odds> O;  // by strand of a chromosome, left and right end
        for (size_t j = 0; j < piece.size(); ++j)
            for (auto& x : seen[j]) {
                if (!x.best) continue;
                const auto& s = share[x.kind];
                const double p = s[2] * x.best / all_(x), q = s[2] * x.best / (all_(x) - s[3] * x.other);
                if (p < 1e-3) continue;
                const int strand = x.side ? x.strand : 1 - x.strand;
                auto& o = O[{2 * piece[j].first + strand, x.side ? x.left : -x.right, x.side ? x.right : -x.left}];
                o.side[x.side] = std::max(o.side[x.side], q / std::max(1e-12, 1 - q));
                o.other = std::max(o.other, s[3] / (s[2] * x.alone));
                o.prior = std::max(o.prior, x.prior * share[x.kind][2] / share[x.kind][0]);
                if (p >= 0.5) o.n += x.n;
            }
        size_t many = 0, two_ = 0;
        for (auto& [k, o] : O) {
            // both ends together tell it from chance, but not from a gap that is no intron
            const auto& [t, left, right] = k;
            const double a = o.side[0], b = o.side[1],
                         gap = o.other * repeats[Likeness::level(Likeness::alike(S.G, t / 2, left, right))],
                         odds = 1 / (1 / std::max({a, b, a * b / std::max(1e-30, o.prior)}) + gap);
            if (odds < 1) continue;
            found[t].push_back({left, right, odds, std::max(1, o.n)});
            ++many, two_ += a > 0 && b > 0;
        }
        LOG("%zu ends of reads may go on: beside known introns %.2f%% over one of these, %.3f%% over a new one and %.3f%% "
            "over another gap, elsewhere %.3f%%, %.3f%%; if they fit in several places %.2f%%, %.3f%%, %.3f%%, %.3f%%, %.3f%% "
            "(%d rounds); %zu new introns, %zu of them from both sides",
            ends, 100 * share[1][1], 100 * share[1][2], 100 * share[1][3], 100 * share[0][2], 100 * share[0][3],
            100 * share[3][1], 100 * share[3][2], 100 * share[3][3], 100 * share[2][2], 100 * share[2][3], rounds, many, two_);
    }
};

}  // namespace weft::rg
