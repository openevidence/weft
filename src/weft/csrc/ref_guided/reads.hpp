// From alignments to molecules. The reads of a batch are taken apart in parallel, mates find each other by their
// names, and what they show is one molecule.
#pragma once
#include "bam.hpp"
#include "mend.hpp"
#include "molecules.hpp"

namespace weft::rg {

// how often a length was seen, on a logarithmic scale
struct Lengths {
    std::map<int, double> h;
    static int bin(double x) { return (int)std::floor(4 * std::log2(std::max(1.0, x))); }
    void add(double x) { h[bin(x)] += 1; }
    void add(const Lengths& o) {
        for (auto& x : o.h) h[x.first] += x.second;
    }
    double at(double x) const {  // smoothed over the neighbouring bins
        double s = 0, w = 0;
        for (int d = -2; d <= 2; ++d) {
            auto it = h.find(bin(x) + d);
            const double k = 1.0 / (1 + d * d);
            s += k * (it == h.end() ? 0 : it->second);
            w += k;
        }
        return s / w;
    }
};

// The cells of a sample, by the names that a tag of their reads gives; and the tag that holds a UMI
class Cells {
    struct Part {
        std::mutex one;
        std::unordered_map<string, u32> number;
    };
    array<Part, 64> part;
    std::atomic<u32> many{0};

  public:
    const string tag, umi;
    const bool count;       // are the UMIs to be counted?
    vector<string> name;    // sorted, once all are known; from here on by the numbers that they were given at first:
    vector<u32> rank;       // 1 + the place among these
    vector<u64> hash;       // of the name
    Cells(const string& t, const string& u, bool c) : tag(t), umi(u), count(c) {}
    u32 find(const string& s) {
        if (s.empty()) return 0;
        Part& p = part[std::hash<string>()(s) % part.size()];
        std::lock_guard<std::mutex> lock(p.one);
        const auto x = p.number.emplace(s, 0);
        if (x.second) x.first->second = ++many;
        return x.first->second;
    }
    void sort() {
        vector<pair<string, u32>> v;
        for (auto& p : part) v.insert(v.end(), p.number.begin(), p.number.end());
        std::sort(v.begin(), v.end());
        name.clear(), rank.assign(v.size() + 1, 0), hash.assign(v.size() + 1, 0);
        for (auto& x : v) {
            name.push_back(x.first), rank[x.second] = name.size();
            u64 h = 14695981039346656037ULL;
            for (const u8 c : x.first) h = (h ^ c) * 1099511628211ULL;
            hash[x.second] = mix(h);
        }
    }
    // the bases of a UMI, if all of them are known; one that consists of two has a sign between them
    static bool read(const char* s, size_t n, Owner& o) {
        u64 x = 0;
        int bases = 0;
        for (size_t i = 0; i < n; ++i) {
            if (s[i] == '-' || s[i] == '+' || s[i] == '_') continue;
            const u8 b = CODE[(u8)s[i]];
            if (b > 3 || ++bases > 32) return false;
            x = x << 2 | b;
        }
        if (bases) o.umi = x, o.bases = bases;
        return bases;
    }
};

class Reads {
  public:
    // At a wrong place the first bases beside an intron differ from the genome. Counted are the right ones in a row, on
    // the side that has fewer, up to RIGHT: so many are right by chance in one place of a million
    static constexpr int RIGHT = 10, UNTOLD = Molecules::UNTOLD;
    static constexpr int SURE = 60;   // the highest mapping quality that minimap2, HISAT2 and BWA give
    static constexpr int LONG = 2000;  // longer distances between mates on one exon are not used to measure the fragments
    struct Count {
        vector<double> length = vector<double>(LONG + 1, 0);  // of the pairs that show it, and of short single reads
        size_t records = 0, used = 0, pairs = 0, joined = 0, single = 0;
        double bases = 0;             // of the single reads
        double wrong = 1, aligned = 100;  // bases, as the aligner says; one in a hundred before any is seen
        double whole = 0, whole_bases = 0;
        // spliced reads of pairs, and single ones; of these, in the direction of the transcript; and without a strand
        double spliced[2] = {}, same[2] = {}, silent = 0;
        void add(const Count& o) {
            for (int l = 0; l <= LONG; ++l) length[l] += o.length[l];
            records += o.records, used += o.used, pairs += o.pairs, joined += o.joined, single += o.single;
            bases += o.bases, wrong += o.wrong - 1, aligned += o.aligned - 100, whole += o.whole, whole_bases += o.whole_bases, silent += o.silent;
            for (int k : {0, 1}) spliced[k] += o.spliced[k], same[k] += o.same[k];
        }
    };
    struct Blocks {
        vector<Block> b;
        vector<u8> right;
    };
    // One reading of a molecule whose mates overlap, if they agree on the introns: one that a mate does not have must
    // lie beyond its ends, but for a few bases
    static bool join(const Blocks& a, const Blocks& b, int D, Blocks& m) {
        vector<tuple<int, int, int>> in;  // introns, and the right bases beside them, less than none first
        auto agree = [&](const Blocks& x, const Blocks& y) {  // y with the introns of x
            for (size_t i = 0; i + 1 < x.b.size(); ++i) {
                const int l = x.b[i].second, r = x.b[i + 1].first;
                bool has = r < y.b[0].first + D || l > y.b.back().second - D;
                for (size_t k = 0; k + 1 < y.b.size() && !has; ++k) has = y.b[k].second == l && y.b[k + 1].first == r;
                if (!has) return false;
                in.push_back({l, r, x.right[i] == UNTOLD ? 1 : -x.right[i]});
            }
            return true;
        };
        if (!agree(a, b) || !agree(b, a)) return false;
        std::sort(in.begin(), in.end());  // of the two views of an intron the one with more right bases counts
        in.erase(std::unique(in.begin(), in.end(),
                             [](auto& x, auto& y) {
                                 return std::get<0>(x) == std::get<0>(y) && std::get<1>(x) == std::get<1>(y);
                             }),
                 in.end());
        m.b.assign(1, {std::min(a.b[0].first, b.b[0].first), 0});
        m.right.clear();
        for (auto& [l, r, k] : in) {
            if (l <= m.b.back().first) return false;
            m.b.back().second = l;
            m.b.push_back({r, 0});
            m.right.push_back(k > 0 ? UNTOLD : -k);
        }
        m.b.back().second = std::max(a.b.back().second, b.b.back().second);
        m.right.push_back(UNTOLD);
        return true;
    }

  private:
    struct Read {
        u64 name;
        int chrom, at, next;  // where it is aligned, and where its mate is
        u32 first, tail;      // its blocks, and its tails, begin here
        u32 owner;            // its owner, if these are of interest
        int n;
        u8 strand, dir;  // of the transcript, 2 if unknown; the read has this strand if it has the transcript's
        u8 doubt;  // of its place: 0 none, 1 some, 2 it fits as well in others
        u16 places;  // so many, if the aligner says it
        bool one, pair, second, whole;  // not a pair; its mate lies on the same chromosome
        u8 ends;       // which of its ends have a tail
        bool reverse;  // the aligned read
    };
    struct Pile {
        vector<Read> read;
        vector<Block> block;
        vector<u8> right;
        vector<Tail> tail;
        vector<Owner> owner;
        void clear() { read.clear(), block.clear(), right.clear(), tail.clear(), owner.clear(); }
    };
    struct Mate {
        const u8* waited = nullptr;  // where the mate is kept, or its place in the present batch
        const Pile* pile = nullptr;
        int read = ALONE;
        static constexpr int ALONE = -1, WAITS = -2, LEAVES = -3;  // the mate takes it with it
    };
    struct Slice : Pile {
        vector<Mate> mate;
        vector<pair<int, Coded>> out;  // by chromosome
        i64 from = 0, to = 0;          // places of the first and the last record
        bool sorted = true;
    };
    const Bam& B;
    const Genome& G;
    const vector<int>& number;  // of the chromosomes in the genome
    const Mend mend;            // introns that the aligner put beside annotated ones
    Cells* const cells;         // if they are of interest
    const int D;                // differences below this many bases are wobble of the alignment, not structure

    static u32 op(const u8* cigar, int i) {
        u32 v;
        memcpy(&v, cigar + 4 * (size_t)i, 4);
        return v;
    }
    static int bits(const u8* seq, int y) { return seq[y >> 1] >> (y & 1 ? 0 : 4) & 15; }
    // the right bases in a row on one side of an intron, operation i of the alignment, from genome position x and read
    // position y on
    int right(int c, const u8* cigar, int n, const u8* seq, int i, int step, int x, int y) const {
        int k = 0;
        for (i += step; i >= 0 && i < n && k < RIGHT; i += step) {
            const int l = op(cigar, i) >> 4, o = op(cigar, i) & 15;
            if (o == 3) {  // a short exon: on to the next one
                x += step * l;
                continue;
            }
            if (o != 0 && o != 7 && o != 8) break;
            for (int z = 0; z < l && k < RIGHT; ++z, ++k)
                if (bits(seq, step > 0 ? y + z : y - 1 - z) != 1 << G.base(c, step > 0 ? x + z : x - 1 - z)) return k;
            x += step * l, y += step * l;
        }
        return k;
    }
    // Do the bases of the last exon show it? Operations i to last of the alignment, from genome position x and read
    // position y on
    bool shown(int c, const u8* cigar, const u8* seq, int i, int last, int step, int x, int y) const {
        i64 score = 0;
        for (; step > 0 ? i <= last : i >= last; i += step) {
            const int l = op(cigar, i) >> 4, o = op(cigar, i) & 15;
            if (o == 1) {
                score -= 2 * l, y += step * l;
            } else if (o == 2) {
                score -= 2 * l, x += step * l;
            } else if (o == 0 || o == 7 || o == 8) {
                for (int z = 0; z < l; ++z, x += step, y += step) {
                    const int g = G.base(c, step > 0 ? x : x - 1);
                    score += bits(seq, step > 0 ? y : y - 1) == 1 << g ? Tail::right(step > 0, g) : -2;
                    if (score >= Tail::ENOUGH) return true;
                }
            }
        }
        return false;
    }
    // the strand on which the introns of an alignment have the usual bases at their ends
    u8 strand(int c, const Block* b, int n) const {
        auto two = [&](int x) {
            return G.base(c, x) * 8 + G.base(c, x + 1);
        };
        static constexpr int GT = 19, GC = 17, AG = 2, AT = 3, AC = 1, CT = 11;
        int more = 0;  // introns that have them on the forward strand, less those that have them on the other
        for (int i = 0; i + 1 < n; ++i) {
            if (b[i + 1].first < b[i].second + 4) continue;
            const int l = two(b[i].second), r = two(b[i + 1].first - 2);
            more += ((l == GT || l == GC) && r == AG) || (l == AT && r == AC);
            more -= (l == CT && (r == AC || r == GC)) || (l == GT && r == AT);
        }
        return more > 0 ? 0 : more < 0 ? 1 : 2;
    }
    void parse(const u8* p, Slice& S, Count& C) const {
        ++C.records;
        const u8* e = p + Bam::i32(p - 4);
        Read a{};
        a.chrom = Bam::i32(p);
        const int name = p[8], ops = p[12] | p[13] << 8, bases = Bam::i32(p + 16), flag = p[14] | p[15] << 8;
        if (name < 1 || bases < 0 || a.chrom >= (int)B.size.size() ||
            32 + name + 4 * (i64)ops + ((i64)bases + 1) / 2 + bases > e - p)
            return;  // its parts do not fit: it is not used
        if (flag & 0x904 || a.chrom < 0) return;
        const u8 *q = p + 32, *cigar = q + name, *seq = cigar + 4 * (size_t)ops;
        a.doubt = p[9] >= SURE ? 0 : p[9] ? 1 : 2;
        a.places = 1;
        int n = ops, wrong = -1;
        a.strand = 2;
        Owner owner;
        u64 h = 1469598103934665603ULL;
        for (int i = 0; i + 1 < name; ++i) h = (h ^ q[i]) * 1099511628211ULL;
        const u8* t = seq + ((size_t)bases + 1) / 2 + bases;
        bool told = false;
        while (t + 3 < e) {
            const char k0 = t[0], k1 = t[1], ty = t[2];
            t += 3;
            int iv = 0;
            bool is_int = false;
            if (ty == 'A' || ty == 'c' || ty == 'C') {
                if (t + 1 > e) break;
                if (ty == 'A' && k0 == 'X' && k1 == 'S' && (*t == '+' || *t == '-')) a.strand = *t == '-', told = true;
                if (ty == 'A' && k0 == 't' && k1 == 's' && (*t == '+' || *t == '-'))
                    a.strand = (*t == '+') != !(flag & 16), told = true;
                if (ty == 'c') iv = (int8_t)t[0], is_int = true;
                if (ty == 'C') iv = t[0], is_int = true;
                t += 1;
            } else if (ty == 's' || ty == 'S') {
                if (t + 2 > e) break;
                iv = ty == 's' ? (int16_t)(t[0] | t[1] << 8) : (t[0] | t[1] << 8);
                is_int = true;
                t += 2;
            } else if (ty == 'i' || ty == 'I' || ty == 'f') {
                if (t + 4 > e) break;
                if (ty != 'f') iv = Bam::i32(t), is_int = true;
                t += 4;
            } else if (ty == 'Z' || ty == 'H') {
                const char* s = (const char*)t;
                while (t < e && *t) ++t;
                const size_t l = (const char*)t - s;
                if (k0 == 'X' && k1 == 'S' && l == 1 && (*s == '+' || *s == '-')) a.strand = *s == '-', told = true;
                if (k0 == 't' && k1 == 's' && l == 1 && (*s == '+' || *s == '-'))
                    a.strand = (*s == '+') != !(flag & 16), told = true;
                if (cells && cells->tag[0] == k0 && cells->tag[1] == k1) owner.cell = cells->find(string(s, l));
                if (cells && cells->umi[0] == k0 && cells->umi[1] == k1 && cells->count) Cells::read(s, l, owner);
                if (t < e) ++t;
            } else if (ty == 'B' && t + 5 <= e) {
                const char s = *t;
                const i64 m = Bam::i32(t + 1), size = 5 + m * (s == 'c' || s == 'C' ? 1 : s == 's' || s == 'S' ? 2 : 4);
                if (m < 0 || size > e - t) return;
                if (k0 == 'C' && k1 == 'G' && s == 'I') cigar = t + 5, n = m;  // the CIGAR of very long alignments
                t += size;
            } else {
                break;
            }
            if (is_int) {
                if (k0 == 'N' && k1 == 'H')
                    a.places = std::min(65535, std::max(1, iv)), a.doubt = a.places > 1 ? 2 : p[9] < SURE;
                if ((k0 == 'N' || k0 == 'n') && k1 == 'M') wrong = iv;
                if (k0 == 'H' && k1 == 'I') h = mix(h ^ (u64)(u32)iv);  // alignment index: mate shares the same number
            }
        }
        a.name = mix(h);
        i64 covers = 0, holds = 0;  // bases of the genome and of the read
        for (int i = 0; i < n; ++i) {
            const int l = op(cigar, i) >> 4, z = op(cigar, i) & 15;
            covers += 0x18d >> z & 1 ? l : 0, holds += 0x193 >> z & 1 ? l : 0;
        }
        const int start = Bam::i32(p + 4);  // no alignment leaves its chromosome or its read
        if (start < 0 || start + covers > B.size[a.chrom] || (bases && holds != bases)) return;
        const size_t o = S.block.size();
        int x = start, from = x, y = 0, aligned = 0;
        const int c = number[a.chrom];
        const bool known = c >= 0 && !G.empty() && G.size(c) && bases;
        for (int i = 0; i < n; ++i) {
            const int l = op(cigar, i) >> 4, z = op(cigar, i) & 15;
            if (z == 3) {
                if (x > from) {
                    S.block.push_back({from, x}), aligned += x - from;
                    S.right.push_back(known ? std::min(right(c, cigar, n, seq, i, -1, x, y),
                                                       right(c, cigar, n, seq, i, 1, x + l, y))
                                            : UNTOLD);
                }
                x += l;
                from = x;
            }
            if (0x18d >> z & 1 && z != 3) x += l;
            if (0x193 >> z & 1) y += l;
        }
        if (x > from) S.block.push_back({from, x}), aligned += x - from;
        S.right.resize(S.block.size(), UNTOLD);
        if (S.block.size() == o) return;
        if (known && !told) a.strand = strand(c, S.block.data() + o, S.block.size() - o);
        a.whole = !(flag & 1) && aligned > SHORT;
        a.tail = S.tail.size();
        if (known && bases >= Tail::IN) tails(c, cigar, n, seq, bases, wrong, o, a, S);
        if (known && !mend.empty() && S.block.size() > o + 1) annotated(c, cigar, n, seq, bases, start, o, a, S);
        a.first = o, a.n = S.block.size() - o;
        if (!a.n) return;
        ++C.used;
        if (wrong >= 0) C.wrong += wrong, C.aligned += aligned;
        a.at = start, a.next = Bam::i32(p + 24);
        const bool one = !(flag & 1), first = one || (flag & 64);
        a.one = one, a.reverse = flag & 16, a.dir = a.reverse == first, a.second = !first;
        a.pair = !one && !(flag & 8) && Bam::i32(p + 20) == a.chrom && a.next >= 0;
        if (a.strand < 2)
            ++C.spliced[one], C.same[one] += a.strand == a.dir;
        else
            C.silent += a.n > 1;
        if (cells) a.owner = S.owner.size(), S.owner.push_back(owner);
        S.read.push_back(a);
    }
    // Introns that are annotated in place of those of the aligner, where the bases of the read fit these better
    void annotated(int c, const u8* cigar, int n, const u8* seq, int bases, int start, size_t o, Read& a, Slice& S) const {
        const size_t m = S.block.size() - o - 1;  // introns
        const Block* b = S.block.data() + o;
        auto off = [&](Block x) {
            return a.strand < 2 ? mend.off(c, a.strand, x) : mend.off(c, 0, x) || mend.off(c, 1, x);
        };
        bool any = false;
        for (size_t k = 0; k < m && !any; ++k) any = off({b[k].second, b[k + 1].first});
        if (!any) return;
        struct Gap {
            int i = -1, x = 0, y = 0;  // operation of the alignment, and its places in the genome and in the read
        };
        vector<Gap> gap(m);
        size_t k = 0;
        for (int i = 0, x = start, y = 0; i < n && k < m; ++i) {
            const int l = op(cigar, i) >> 4, z = op(cigar, i) & 15;
            if (z == 3) {
                while (k < m && b[k].second < x) ++k;
                if (k < m && b[k].second == x && b[k + 1].first == x + l) gap[k] = {i, x, y};
            }
            x += 0x18d >> z & 1 ? l : 0, y += 0x193 >> z & 1 ? l : 0;
        }
        // from an intron outwards: the last place where read and genome are aligned, up to so many bases off
        auto outwards = [&](int i, int step, int x, int y) {
            const i64 end = (i64)x + (i64)step * Mend::WIDE;
            i64 cx = x, cy = y;
            pair<int, int> at(x, y);
            for (i += step; i >= 0 && i < n && (i64)step * (end - cx) > 0; i += step) {
                const int l = op(cigar, i) >> 4, z = op(cigar, i) & 15;
                if (z == 3 || z == 4 || z == 5) break;
                if (z == 0 || z == 7 || z == 8) {
                    const i64 s = (i64)step * std::min<i64>(l, (i64)step * (end - cx));
                    cx += s, cy += s;
                    if (cx < 0 || cx > INT32_MAX || cy < 0 || cy > bases) break;
                    at = {(int)cx, (int)cy};
                } else {
                    cx += z == 2 ? (i64)step * l : 0, cy += z == 1 ? (i64)step * l : 0;
                }
            }
            return at;
        };
        static const u8 code[16] = {4, 0, 1, 4, 2, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4};
        struct Way {  // the introns on one strand, in the direction of transcription; right bases beside them; and what is gained
            vector<Block> in;
            vector<u8> right;
            int gain = 0;
        };
        auto follow = [&](int s) {
            Way w;
            vector<Block> own, best;
            vector<int> beside;
            for (size_t done = 0; done < m;) {
                size_t many = 1;
                bool found = false;
                for (size_t two = 0; two < 2 && done + two < m && !found; ++two) {  // or two with an exon of a few bases between them
                    const size_t k = s ? m - 1 - done - two : done, e = k + two;
                    if (gap[k].i < 0 || gap[e].i < 0) break;
                    if (two && b[e].second - b[e].first > Mend::WIDE) break;
                    const Block x(b[k].second, b[e + 1].first);
                    if (!mend.off(c, s, x)) continue;
                    const auto l = outwards(gap[k].i, -1, x.first, gap[k].y), r = outwards(gap[e].i, 1, x.second, gap[e].y);
                    if (!w.in.empty() && (s ? w.in.back().first <= r.first : w.in.back().second >= l.first)) continue;
                    if (l.first < 0 || r.first <= l.first || l.second < 0 || r.second > bases || l.second >= r.second ||
                        r.second - l.second > Piece::MOST) continue;
                    string piece;
                    for (int y = l.second; y < r.second; ++y) piece += (char)code[bits(seq, y)];
                    own.clear();
                    for (size_t z = k; z <= e; ++z) own.push_back({b[z].second, b[z + 1].first});
                    const int gain = mend.better(c, s, Piece(std::move(piece)), {l.first, r.first}, own, best, beside);
                    if (!gain) continue;
                    if (s) std::reverse(best.begin(), best.end()), std::reverse(beside.begin(), beside.end());
                    w.in.insert(w.in.end(), best.begin(), best.end());
                    for (int z : beside) w.right.push_back(z | Molecules::MOVED);
                    w.gain += gain, many = 1 + two, found = true;
                }
                if (!found) {
                    const size_t k = s ? m - 1 - done : done;
                    w.in.push_back({b[k].second, b[k + 1].first}), w.right.push_back(S.right[o + k]);
                }
                done += many;
            }
            if (s) std::reverse(w.in.begin(), w.in.end()), std::reverse(w.right.begin(), w.right.end());
            return w;
        };
        Way w[2];
        for (int s : {0, 1})
            if (a.strand > 1 || a.strand == s) w[s] = follow(s);
        if (w[0].gain == w[1].gain) return;  // nothing is better, or it does not say on which strand
        const int s = w[1].gain > w[0].gain;
        a.strand = s;
        const Block all(b[0].first, b[m].second);
        S.block.resize(o), S.right.resize(o);
        int from = all.first;
        for (auto& x : w[s].in) S.block.push_back({from, x.first}), from = x.second;
        S.block.push_back({from, all.second});
        S.right.insert(S.right.end(), w[s].right.begin(), w[s].right.end()), S.right.push_back(UNTOLD);
    }
    // The ends of a read where its bases may go on over an intron: those of whole molecules, and others if as many
    // bases would then be right that are not now
    void tails(int c, const u8* cigar, int n, const u8* seq, int bases, int wrong, size_t o, Read& a, Slice& S) const {
        auto clip = [&](int i) {
            return (op(cigar, i) & 15) == 4 ? (int)(op(cigar, i) >> 4) : 0;
        };  // unaligned bases at an end of the read
        int begin = clip(0) + (n > 1 && (op(cigar, 0) & 15) == 5 ? clip(1) : 0),
            end = clip(n - 1) + (n > 1 && (op(cigar, n - 1) & 15) == 5 ? clip(n - 2) : 0);
        if (a.whole && S.block.size() > o + 1) {  // the end of a read is no exon if its bases do not show it
            size_t none[2] = {0, 0}, m = S.block.size() - o;
            for (int s : {0, 1}) {
                const int step = s ? 1 : -1;
                int i = s ? n - 1 : 0;
                while (i >= 0 && i < n && (0x3c >> (op(cigar, i) & 15) & 1)) i -= step;
                if (i < 0 || i >= n) break;
                for (; none[s] + 1 < m; ++none[s]) {
                    int j = i, r = 0;  // the intron beside the last exon, and the bases of this
                    for (; j >= 0 && j < n && (op(cigar, j) & 15) != 3; j -= step)
                        if (0x183 >> (op(cigar, j) & 15) & 1) r += op(cigar, j) >> 4;  // aligned or inserted
                    if (j < 0 || j >= n) break;
                    const Block& x = S.block[o + (s ? m - 1 - none[s] : none[s])];
                    if (shown(c, cigar, seq, j + step, i, step, s ? x.first : x.second,
                              s ? bases - end - r : begin + r))
                        break;
                    (s ? end : begin) += r;
                    for (i = j; i >= 0 && i < n && (op(cigar, i) & 15) == 3;) i -= step;
                    if (i < 0 || i >= n) break;
                }
            }
            if (none[0] + none[1] >= m) {
                S.block.resize(o), S.right.resize(o);
                return;
            }
            auto keep = [&](auto& v) {
                v.erase(v.end() - none[1], v.end()), v.erase(v.begin() + o, v.begin() + o + none[0]);
            };
            keep(S.block), keep(S.right), S.right.back() = UNTOLD;
            if (S.block.size() == o + 1) a.strand = 2;
        }
        static const u8 code[16] = {4, 0, 1, 4, 2, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4};
        for (int s : {0, 1}) {
            const int far = std::min(s ? end : begin, Tail::OUT);
            if (!a.whole) {
                if (far < Tail::ENOUGH && !wrong) continue;
                int score = far;
                if (score < Tail::ENOUGH) {
                    const Block& b = s ? S.block.back() : S.block[o];
                    for (int k = 0; k < std::min(Tail::IN, b.second - b.first); ++k) {
                        const int z = s ? bases - end - 1 - k : begin + k;
                        if (z < 0 || z >= bases) break;
                        score += 3 * (bits(seq, z) != 1 << G.base(c, s ? b.second - 1 - k : b.first + k));
                    }
                }
                if (score < Tail::ENOUGH) continue;
            }
            const int first = s ? bases - end - Tail::IN : begin + Tail::IN - 1;
            Tail t;
            t.beyond = far;
            for (int k = 0; k < Tail::IN + far; ++k) {
                const int z = s ? first + k : first - k, b = z < 0 || z >= bases ? 4 : code[bits(seq, z)];
                t.word[k >> 5] |= (u64)(b < 4 ? b : s ? 0 : 3) << 2 * (k & 31);  // unknown: A, if seen outwards
            }
            S.tail.push_back(t), a.ends |= 1 << s;
        }
    }

    static Blocks blocks(const Pile& P, const Read& r) {
        return {{P.block.begin() + r.first, P.block.begin() + r.first + r.n},
                {P.right.begin() + r.first, P.right.begin() + r.first + r.n}};
    }
    void put(const Blocks& x, size_t cut, int strand, int dir, u8 doubt, u16 places, bool whole, bool one, u8 ends,
             const Tail* t, const Owner* o, int chrom, Molecules& M) const {
        const int n = x.b.size();
        const u64 h = Molecules::content(x.b.data(), n, cut, strand, B.size[chrom]);
        const int info = (strand < 2 ? strand : 2 | dir) | whole << 3 | (int)(h >> 61) << 4 | one << 7 | Molecules::bits(doubt);
        M.add(x.b.data(), x.right.data(), n, {(int)cut, (u16)info, 1, 0, places, ends}, t, o, 1);
    }
    void single(const Pile& P, const Read& r, Molecules& M, Count& C) const {
        const Blocks x = blocks(P, r);
        put(x, x.b.size(), r.strand, r.dir, r.doubt, r.places, r.whole, r.one, r.ends, P.tail.data() + r.tail,
            P.owner.data() + r.owner, r.chrom, M);
        int l = 0;
        for (auto& y : x.b) l += y.second - y.first;
        ++C.single, C.bases += l;
        if (r.one && x.b.size() == 1 && l <= SHORT) ++C.length[l];
        if (r.whole) ++C.whole, C.whole_bases += l;
    }
    void two(const Pile& P, const Read& p, const Pile& Q, const Read& q, Molecules& M, Count& C) const {
        const bool known = p.strand < 2 && q.strand < 2;
        if (known ? p.strand != q.strand : p.dir != q.dir) return single(P, p, M, C), single(Q, q, M, C);
        ++C.pairs;
        Blocks a = blocks(P, p), b = blocks(Q, q), m;
        const Pile *pa = &P, *pb = &Q;
        const Read *ra = &p, *rb = &q;
        if (b.b[0] < a.b[0]) std::swap(a, b), std::swap(pa, pb), std::swap(ra, rb);
        const int strand = std::min(p.strand, q.strand);
        const u8 doubt = std::max(p.doubt, q.doubt);
        const u16 places = std::max(p.places, q.places);
        Owner owner;
        if (cells) {  // of either mate, if one of them does not say it
            const Owner &o = P.owner[p.owner], &x = Q.owner[q.owner];
            owner = o;
            if (!o.cell) owner.cell = x.cell;
            if (!o.bases) owner.bases = x.bases, owner.umi = x.umi;
        }
        auto end = [&](const Pile* P, const Read* r, int s) {  // its tail, if it has one
            return r->ends >> s & 1 ? &P->tail[r->tail + (s && (r->ends & 1))] : nullptr;
        };
        auto all = [&](const Blocks& x, size_t cut, std::initializer_list<const Tail*> t) {
            Tail v[4];
            u8 ends = 0;
            int k = 0, z = 0;
            for (const Tail* y : t) {
                if (y) ends |= 1 << k, v[z++] = *y;
                ++k;
            }
            put(x, cut, strand, p.dir, doubt, places, false, false, ends, v, &owner, p.chrom, M);
        };
        if (a.b.back().second <= b.b[0].first) {
            const int l = b.b[0].second - a.b[0].first;
            if (a.b.size() == 1 && b.b.size() == 1 && l < LONG) ++C.length[l];
            const size_t c = a.b.size();
            a.b.insert(a.b.end(), b.b.begin(), b.b.end());
            a.right.insert(a.right.end(), b.right.begin(), b.right.end());
            all(a, c, {end(pa, ra, 0), end(pa, ra, 1), end(pb, rb, 0), end(pb, rb, 1)});
        } else if (join(a, b, D, m)) {
            ++C.joined;
            if (m.b.size() == 1 && m.b[0].second - m.b[0].first < LONG) ++C.length[m.b[0].second - m.b[0].first];
            // The molecule ends where one of its reads begins; the other one goes on from there into the adapter
            const Tail* t[2];
            for (int s : {0, 1}) {
                auto at = [&](const Blocks& x) {
                    return s ? x.b.back().second : x.b[0].first;
                };
                bool second = s ? at(b) > at(a) : at(b) < at(a);
                if (ra->reverse != rb->reverse) {
                    second = rb->reverse == (s == 1);
                    const int x = at(second ? b : a);
                    Block& e = s ? m.b.back() : m.b[0];
                    if (e.first < x && x < e.second) (s ? e.second : e.first) = x;
                    if (x != (s ? e.second : e.first)) second = !second;
                }
                t[s] = second ? end(pb, rb, s) : end(pa, ra, s);
            }
            all(m, m.b.size(), {t[0], t[1]});
        } else {
            all(a, a.b.size(), {end(pa, ra, 0), end(pa, ra, 1)});
            all(b, b.b.size(), {end(pb, rb, 0), end(pb, rb, 1)});
        }
    }
    // Reads whose mates have not come yet, in the order in which they came, each in a few bytes; and a table of their names
    struct Waiting {
        static constexpr u32 FREE = ~0u, GONE = ~0u - 1, HERE = 1u << 31;  // HERE: one of the present batch
        static constexpr int SIZE = 1 << 20;  // bytes: such a chunk goes back to the system when it is empty
        struct Slot {
            u32 name = 0, at = FREE;  // a part of the name; the number of the chunk and the place in it
        };
        struct Chunk {
            std::unique_ptr<u8[]> byte;
            int used = 0, all = 0, left = 0;  // bytes; reads that came, and that still wait
            i64 last = -1;                    // place of the last mate
        };
        vector<Chunk> chunk;
        vector<int> empty;                         // chunks that can be used
        int open = -1;                             // the one that is being filled
        vector<Slot> slot = vector<Slot>(1 << 8);
        size_t taken = 0, waits = 0;               // slots that are not free, and those with a read that waits
        vector<pair<int, int>> here;               // slice and read, of the present batch
        vector<u8> code;
        Molecules one;
        std::map<int, Molecules> alone;            // reads whose mates never come, by chromosome
        vector<pair<int, Coded>> out;

        const u8* place(u32 at) const { return &chunk[at / SIZE].byte[at % SIZE]; }
        static u64 name(const u8* p) {
            u64 x;
            memcpy(&x, p, 8);
            return x;
        }
        size_t first(u64 name) const { return name >> 12 & (slot.size() - 1); }
        size_t next(size_t k) const { return (k + 1) & (slot.size() - 1); }
        Slot& find(u64 name, u32 at) {
            size_t k = first(name);
            while (slot[k].at != at) k = next(k);
            return slot[k];
        }
        void enter(u64 name, u32 at) {
            Slot& x = find(name, FREE);
            x.name = name >> 32, x.at = at;
            ++taken, ++waits;
        }
        void leave(Slot& x) { x.at = GONE, --waits; }
    };
    // One that waits: name, place, how it lies, chromosome, place of the mate, and the molecule that it shows
    void keep(vector<u8>& o, const Pile& P, const Read& r, Molecules& M) const {
        o.resize(12);
        memcpy(&o[0], &r.name, 8), memcpy(&o[8], &r.at, 4);
        o.push_back(r.reverse | r.second << 1 | r.dir << 2);
        Coded::number(o, r.chrom);
        Coded::number(o, (u64)((u32)r.next - (u32)r.at));
        M.clear(), M.owned = cells;
        M.add(P.block.data() + r.first, P.right.data() + r.first, r.n,
              {r.n, (u16)(r.strand | Molecules::bits(r.doubt)), 1, 0, r.places, r.ends}, P.tail.data() + r.tail,
              P.owner.data() + r.owner, 1);
        Coded::put(o, M, 0, 1, 0, M[0]->first - r.at, cells ? &M.owner : nullptr);
    }
    Read open(const u8* p, Molecules& M) const {
        Read r{};
        memcpy(&r.name, p, 8), memcpy(&r.at, p + 8, 4);
        p += 12;
        r.reverse = *p & 1, r.second = *p >> 1 & 1, r.dir = *p >> 2 & 1, ++p;
        r.chrom = Coded::number(p), r.next = (int)((u32)r.at + (u32)Coded::number(p));
        int start = r.at;
        M.clear(), M.owned = cells;
        Coded::get(p, M, start);
        r.n = M.blocks(0), r.strand = M.strand(0), r.doubt = M.doubt(0), r.places = M.places[0], r.ends = M.ends[0], r.pair = true;
        return r;
    }
    Read open(const u8* p, Molecules& M, Pile& P) const {  // the same as if it had just been read
        const Read r = open(p, M);
        P.block = M.block, P.right = M.right, P.tail = M.tail, P.owner = M.owner;
        return r;
    }
    static i64 place(int chrom, int at) { return (i64)chrom << 32 | (u32)at; }
    vector<Waiting> wait;  // by a part of the names
    int part(u64 name) const { return (name >> 8) % wait.size(); }

  public:
    Reads(const Bam& B_, const Genome& G_, const Guide& guide, const vector<int>& number_, Cells* cells_, int D_, int th)
        : B(B_), G(G_), number(number_), mend(G_, guide), cells(cells_), D(D_), wait(th) {}
    // The molecules of a file, by chromosome
    vector<vector<Coded>> all(Bam& file, Count& total) {
        const int th = wait.size();
        vector<vector<Coded>> out(B.chrom.size());
        vector<Count> C(th);
        vector<Slice> S(4 * th);
        bool sorted = file.sorted;
        i64 here = 0;  // the place that the file has come to
        while (file.next()) {
            const size_t n = B.record.size();
            each_of(S.size(), th, [&](size_t s) {
                S[s].clear(), S[s].out.clear(), S[s].from = S[s].to = -1, S[s].sorted = true;
                for (size_t i = n * s / S.size(); i < n * (s + 1) / S.size(); ++i) {
                    const u8* p = B.record[i];
                    const i64 at = Bam::i32(p) < 0 ? INT64_MAX : place(Bam::i32(p), Bam::i32(p + 4));
                    S[s].sorted &= at >= S[s].to, S[s].to = at;
                    if (S[s].from < 0) S[s].from = at;
                    parse(p, S[s], C[omp_get_thread_num()]);
                }
                S[s].mate.assign(S[s].read.size(), {});
            });
            for (auto& s : S) {
                if (s.from < 0) continue;
                sorted &= s.sorted && s.from >= here, here = s.to;
            }
            each_of(th, th, [&](size_t w) { match(S, w, sorted); });
            each_of(S.size(), th, [&](size_t s) { build(S[s], C[omp_get_thread_num()]); });
            each_of(th, th, [&](size_t w) { rest(S, w, sorted ? here : -1, C[omp_get_thread_num()]); });
            for (auto& s : S)
                for (auto& x : s.out) out[x.first].push_back(std::move(x.second));
            for (auto& w : wait)
                for (auto& x : w.out) out[x.first].push_back(std::move(x.second));
        }
        each_of(th, th, [&](size_t w) { rest({}, w, INT64_MAX, C[omp_get_thread_num()]); });
        for (auto& w : wait)
            for (auto& x : w.out) out[x.first].push_back(std::move(x.second));
        vector<Waiting>(th).swap(wait);
        for (auto& c : C) total.add(c);
        return out;
    }

  private:
    // Mates find each other. In a sorted file one whose mate should have come before it is alone if this did not come
    void match(vector<Slice>& S, int w, bool sorted) {
        Waiting& W = wait[w];
        for (int z = 0; z < (int)S.size(); ++z)
            for (int i = 0; i < (int)S[z].read.size(); ++i) {
                const Read& r = S[z].read[i];
                if (!r.pair || part(r.name) != w) continue;
                size_t k = W.first(r.name);
                Mate& m = S[z].mate[i];
                for (; W.slot[k].at != Waiting::FREE; k = W.next(k)) {
                    auto& x = W.slot[k];
                    if (x.name != r.name >> 32 || x.at == Waiting::GONE) continue;
                    if (x.at & Waiting::HERE) {
                        const auto& h = W.here[x.at & ~Waiting::HERE];
                        const Read& o = S[h.first].read[h.second];
                        if (o.name != r.name || o.second == r.second || o.chrom != r.chrom || o.at != r.next || o.next != r.at) continue;
                        m.pile = &S[h.first], m.read = h.second;
                        S[h.first].mate[h.second].read = Mate::LEAVES;
                    } else {
                        const u8* p = W.place(x.at);
                        int at;
                        memcpy(&at, p + 8, 4);
                        if (Waiting::name(p) != r.name || (p[12] >> 1 & 1) == r.second || at != r.next) continue;
                        const u8* q = p + 13;
                        const int o_chrom = Coded::number(q);
                        const int o_next = (int)((u32)at + (u32)Coded::number(q));
                        if (o_chrom != r.chrom || o_next != r.at) continue;
                        m.waited = p, --W.chunk[x.at / Waiting::SIZE].left;
                    }
                    W.leave(x);
                    break;
                }
                if (m.pile || m.waited || (sorted && r.next < r.at)) continue;
                m.read = Mate::WAITS;
                if (4 * W.taken >= 3 * W.slot.size()) grow(S, W);
                W.enter(r.name, Waiting::HERE | (u32)W.here.size());
                W.here.push_back({z, i});
            }
    }
    static void grow(const vector<Slice>& S, Waiting& W) {
        vector<typename Waiting::Slot> old;
        old.swap(W.slot);
        size_t size = 1 << 8;
        while (size < 2 * W.waits + 2) size *= 2;
        W.slot.resize(size);
        W.taken = W.waits = 0;
        for (auto& x : old) {
            if (x.at == Waiting::FREE || x.at == Waiting::GONE) continue;
            u64 name;
            if (x.at & Waiting::HERE) {
                const auto& h = W.here[x.at & ~Waiting::HERE];
                name = S[h.first].read[h.second].name;
            } else {
                name = Waiting::name(W.place(x.at));
            }
            W.enter(name, x.at);
        }
    }
    void build(Slice& s, Count& C) const {
        Molecules one;
        Pile pile;
        for (size_t i = 0, j; i < s.read.size(); i = j) {
            Molecules M(cells);
            for (j = i; j < s.read.size() && s.read[j].chrom == s.read[i].chrom; ++j) {
                const Read& r = s.read[j];
                const Mate& m = s.mate[j];
                if (m.waited)
                    two(pile, open(m.waited, one, pile), s, r, M, C);
                else if (m.pile)
                    two(*m.pile, m.pile->read[m.read], s, r, M, C);
                else if (m.read == Mate::ALONE)
                    single(s, r, M, C);
            }
            if (M.size()) s.out.push_back({s.read[i].chrom, Coded(M)});
        }
    }
    // Those that wait on are kept, and those whose mates should have come before this place are alone
    void rest(const vector<Slice>& S, int w, i64 here, Count& C) {
        Waiting& W = wait[w];
        W.out.clear();
        for (size_t k = 0; k < W.here.size(); ++k) {
            const auto& h = W.here[k];
            if (S[h.first].mate[h.second].read != Mate::WAITS) continue;
            const Read& r = S[h.first].read[h.second];
            keep(W.code, S[h.first], r, W.one);
            W.find(r.name, Waiting::HERE | (u32)k).at = store(W, place(r.chrom, r.next));
        }
        W.here.clear();
        for (int k = 0; k < (int)W.chunk.size(); ++k) {
            auto& x = W.chunk[k];
            const bool late = x.last < here;
            if (!x.byte || (x.left && !late && (k == W.open || 4 * x.left >= x.all))) continue;
            // of a chunk of which little is left, the rest moves on
            const std::unique_ptr<u8[]> byte = std::move(x.byte);
            const int used = x.used;
            int left = x.left;
            if (k == W.open) W.open = -1;
            const u8* p = byte.get();
            for (int at = 0; left && at < used;) {
                const int n = p[at] | p[at + 1] << 8;
                const u64 name = Waiting::name(p + at + 2);
                size_t z = W.first(name);
                const u32 me = (u32)k * Waiting::SIZE + at + 2;
                while (W.slot[z].at != me && W.slot[z].at != Waiting::FREE) z = W.next(z);
                if (W.slot[z].at == me) {
                    --left;
                    const Read r = open(p + at + 2, W.one);
                    if (place(r.chrom, r.next) < here) {
                        Pile P;
                        const Read q = open(p + at + 2, W.one, P);
                        single(P, q, W.alone.emplace(r.chrom, Molecules(cells)).first->second, C);
                        W.leave(W.slot[z]);
                    } else {
                        W.code.assign(p + at + 2, p + at + n);
                        W.slot[z].at = store(W, place(r.chrom, r.next));
                    }
                }
                at += n;
            }
            auto& y = W.chunk[k];  // others may have been added
            y.used = y.all = y.left = 0, y.last = -1;
            W.empty.push_back(k);
        }
        for (auto& x : W.alone)
            if (x.second.size()) W.out.push_back({x.first, Coded(x.second)});
        W.alone.clear();
    }
    static u32 store(Waiting& W, i64 mate) {  // the coded read; its length goes before it
        const int n = W.code.size() + 2;
        if (n > 0xffff) fail("a read with too many introns");
        if (W.open < 0 || W.chunk[W.open].used + n > Waiting::SIZE) {
            if (W.empty.empty()) W.empty.push_back(W.chunk.size()), W.chunk.emplace_back();
            W.open = W.empty.back(), W.empty.pop_back();
            if ((size_t)W.open * Waiting::SIZE >= Waiting::HERE) fail("too many reads wait for their mates");
            W.chunk[W.open].byte.reset(new u8[Waiting::SIZE]);
        }
        auto& x = W.chunk[W.open];
        u8* p = &x.byte[x.used];
        p[0] = n & 255, p[1] = n >> 8;
        memcpy(p + 2, W.code.data(), W.code.size());
        const u32 at = (u32)W.open * Waiting::SIZE + x.used + 2;
        x.used += n, ++x.all, ++x.left, x.last = std::max(x.last, mate);
        return at;
    }
};

}  // namespace weft::rg
