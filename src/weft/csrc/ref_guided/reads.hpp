// From alignments to molecules. The reads of a batch are taken apart in parallel, mates find each other by their
// names, and what they show is one molecule.
#pragma once
#include "bam.hpp"
#include "mend.hpp"
#include "molecules.hpp"

namespace weft::rg {

// Compact chimeric split-alignment record (collected strictly on 0x800 or SA:Z:-tagged records -> 0 B on zero-0x800 BAMs)
struct SplitPiece {
    u64 qhash = 0;          // 64-bit hash of (file, pure qname, mate bit) — immune to HI:i: & cross-BAM qname collisions
    u64 umi = 0;            // UMI hash when --umi is active (0 otherwise)
    int chrom = -1;         // sample chromosome index (S.chrom)
    int start = 0;          // 0-based genomic start
    int end = 0;            // 0-based half-open genomic end
    int first_blk_end = 0;  // end of first aligned exon block before any CIGAR N intron (prevents intron collapse)
    int last_blk_start = 0; // start of last aligned exon block after any CIGAR N intron
    int qstart = 0;         // 0-based query start on forward read strand
    int qend = 0;           // 0-based query end on forward read strand
    u32 cell = 0;           // cell barcode ID when --cell-matrix / --umi active (0 otherwise)
    u8 align_s = 0;         // genomic alignment strand: 0='+', 1='-'
    u8 lib_s = 2;           // resolved transcript strand: 0='+', 1='-', 2=unknown/unstranded
    u8 mapq = 0;            // BAM MAPQ
    u8 flags = 0;           // bit0=is_supp, bit1=has_sa, bit2=is_single, bit3=is_r1, bit4=has_umi
};

// Compact discordant mate half-record (emitted symmetrically on R1 & R2 ONLY when THAT mate has MAPQ >= 20!)
struct CrossMate {
    u64 pair_key = 0;  // 64-bit hash of (file, pure qname) — joins R1 + R2 to verify BOTH mates have MAPQ >= 20
    int chrom = -1;
    int pos = 0;
    u8 strand = 0;     // 0='+', 1='-'
    u8 is_r1 = 0;      // 1=R1 (0x40), 0=R2 (0x80)
    u8 mapq = 0;
    u8 pad = 0;
};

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
        double elsewhere[2] = {};  // other places of reads that lie in several, as the aligner says; and those in the file
        vector<int> raw_end;       // max raw un-trimmed alignment end (start + covers) per sample chrom BEFORE tails()
        bool saw_supp_no_sa = false;
        void add(const Count& o) {
            for (int l = 0; l <= LONG; ++l) length[l] += o.length[l];
            records += o.records, used += o.used, pairs += o.pairs, joined += o.joined, single += o.single;
            bases += o.bases, wrong += o.wrong - 1, aligned += o.aligned - 100, whole += o.whole, whole_bases += o.whole_bases, silent += o.silent;
            for (int k : {0, 1}) spliced[k] += o.spliced[k], same[k] += o.same[k], elsewhere[k] += o.elsewhere[k];
            if (o.raw_end.size() > raw_end.size()) raw_end.resize(o.raw_end.size(), 0);
            for (size_t i = 0; i < o.raw_end.size(); ++i) raw_end[i] = std::max(raw_end[i], o.raw_end[i]);
            saw_supp_no_sa = saw_supp_no_sa || o.saw_supp_no_sa;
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
        bool other;    // an alignment beside the first one of the read
        bool both;     // what is wrong counts for it and its mate
        Link link;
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
        const u8* waited = nullptr;  // the mate, if it came before, or its place in the present batch
        const Pile* pile = nullptr;
        int read = ALONE;
        static constexpr int ALONE = -1, WAITS = -2, LEAVES = -3, WAITED = -4;  // LEAVES: the mate takes it with it
    };
    struct Slice : Pile {
        vector<Mate> mate;
        vector<pair<int, Coded>> out;  // by chromosome
        vector<SplitPiece> splits;
        vector<CrossMate> cross;
        i64 from = 0, to = 0;          // places of the first and the last record
        bool sorted = true;
    };
    const Bam& B;
    const Genome& G;
    const Guide& guide;
    const vector<int>& number;  // of the chromosomes in the genome
    const Mend mend;            // introns that the aligner put beside annotated ones
    Cells* const cells;         // if they are of interest
    const int D;                // differences below this many bases are wobble of the alignment, not structure
    const u64 file;             // its number, times 4

    // An operation of an alignment; one for an intron that is none is a deletion
    static u32 op(const u8* cigar, int i) {
        u32 v;
        memcpy(&v, cigar + 4 * (size_t)i, 4);
        return (v & 15) == 3 && v >> 4 < Molecules::INTRON ? v - 1 : v;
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
    // Beyond an intron of so many bases, operation i of the alignment: do more bases of the read fit there than if it went
    // straight on? From genome position x and read position y on, up to its end or to the next intron
    bool beyond(int c, const u8* cigar, int n, const u8* seq, int i, int step, int x, int y, int size) const {
        int more = 0;
        for (i += step; i >= 0 && i < n && more < RIGHT; i += step) {
            const int l = op(cigar, i) >> 4, o = op(cigar, i) & 15;
            if (o > 2 && o < 7) break;
            if (o != 1 && o != 2)
                for (int z = 0; z < l && more < RIGHT; ++z) {
                    const int at = step > 0 ? x + z : x - 1 - z, b = bits(seq, step > 0 ? y + z : y - 1 - z);
                    more += (b == 1 << G.base(c, at)) - (b == 1 << G.base(c, at - step * size));
                }
            if (o != 1) x += step * l;
            if (o != 2) y += step * l;
        }
        return more > 0;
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
            const int l = two(b[i].second), r = two(b[i + 1].first - 2);
            more += ((l == GT || l == GC) && r == AG) || (l == AT && r == AC);
            more -= (l == CT && (r == AC || r == GC)) || (l == GT && r == AT);
        }
        return more > 0 ? 0 : more < 0 ? 1 : 2;
    }
    // the strand on which the introns of an alignment appear in the guide annotation
    u8 guide_strand(int c, const Block* b, int n) const {
        int more = 0;
        for (int i = 0; i + 1 < n; ++i) {
            const Block in(b[i].second, b[i + 1].first);
            const bool f = guide.shows(c, 0, in), r = guide.shows(c, 1, in);
            more += (f && !r) - (r && !f);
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
        if ((flag & 0x4) || a.chrom < 0) return;
        const bool is_supp = (flag & 0x800) != 0;
        if (is_supp && (flag & 0x100)) return;
        a.other = flag & 0x100;
        const u8 *q = p + 32, *cigar = q + name, *seq = cigar + 4 * (size_t)ops;
        a.doubt = p[9] >= SURE ? 0 : p[9] ? 1 : 2;
        a.places = 1;
        int n = ops, wrong = -1;
        bool both = false;  // that number is of both mates
        a.strand = 2;
        Owner owner;
        u64 h = 1469598103934665603ULL;
        for (int i = 0; i + 1 < name; ++i) h = (h ^ q[i]) * 1099511628211ULL;
        const u64 qname_h = h;
        const u64 id = mix(h);
        int chain[2] = {0, 0};  // scores of the best place and of the second one, from minimap2
        bool counted = false;   // the aligner says how many places there are
        const u8* t = seq + ((size_t)bases + 1) / 2 + bases;
        bool told = false, has_sa = false, has_umi = false;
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
                if (cells && cells->umi[0] == k0 && cells->umi[1] == k1 && cells->count && Cells::read(s, l, owner)) has_umi = true;
                if (k0 == 'S' && k1 == 'A' && l > 0) has_sa = true;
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
                    a.places = std::min(65535, std::max(1, iv)), a.doubt = a.places > 1 ? 2 : p[9] < SURE, counted = true;
                if ((k0 == 'N' || k0 == 'n') && k1 == 'M') wrong = iv, both = k0 == 'n' && flag & 1;
                if (k0 == 's' && (k1 == '1' || k1 == '2')) chain[k1 == '2'] = iv;
                if (k0 == 'H' && k1 == 'I') h = mix(h ^ (u64)(u32)iv);  // alignment index: mate shares the same number
            }
        }
        a.name = mix(h);
        i64 covers = 0, holds = 0, bare = 0;  // bases of the genome and of the read, and those that are not aligned
        for (int i = 0; i < n; ++i) {
            const int l = op(cigar, i) >> 4, z = op(cigar, i) & 15;
            covers += 0x18d >> z & 1 ? l : 0, holds += 0x193 >> z & 1 ? l : 0, bare += z == 4 || z == 5 ? l : 0;
        }
        if (a.other || (counted ? a.places > 1 : 2 * chain[1] > chain[0] || a.doubt == 2))
            a.both = both, a.link = {id >> 16 << 16 | file, (u16)std::clamp(wrong, 0, 65535), (u16)std::min<i64>(bare, 65535)};
        const int start = Bam::i32(p + 4);  // no alignment leaves its chromosome or its read
        if (start < 0 || start + covers > B.size[a.chrom] || (!is_supp && bases && holds != bases)) return;
        const int c = number[a.chrom];
        const u64 file_salt = (u64)(u32)(file >> 2) * 0x9e3779b97f4a7c15ULL;
        if ((is_supp || has_sa) && !a.other && c >= 0 && n > 0) {
            int lclip = 0, rclip = 0, qaln = 0;
            i64 rpos = start, fbe = -1, lbs = start;
            bool saw_n = false;
            for (int i = 0; i < n; ++i) {
                const int l = op(cigar, i) >> 4, z = op(cigar, i) & 15;
                if (z == 4 || z == 5) {
                    if (qaln == 0) lclip += l;
                    else rclip += l;
                } else if (z == 0 || z == 1 || z == 7 || z == 8) {
                    qaln += l;
                }
                if (z == 3) {  // CIGAR N intron
                    if (!saw_n) fbe = rpos, saw_n = true;
                    rpos += l;
                    lbs = rpos;
                } else if (0x18d >> z & 1) {
                    rpos += l;
                }
            }
            if (qaln >= 15) {
                const bool rev = (flag & 16) != 0;
                const bool one = !(flag & 1), first = one || (flag & 64);
                const int qs = rev ? rclip : lclip;
                const int raw_end = (int)std::min<i64>(INT32_MAX, start + covers);
                const int first_end = (fbe >= 0) ? (int)std::min<i64>(INT32_MAX, fbe) : raw_end;
                const int last_start = saw_n ? (int)std::min<i64>(INT32_MAX, lbs) : start;
                const u64 qh = mix(qname_h ^ file_salt ^ (first ? 0x9e3779b97f4a7c15ULL : 0xbf58476d1ce4e5b9ULL));
                const u8 fl = (u8)((is_supp ? 1 : 0) | (has_sa ? 2 : 0) | (one ? 4 : 0) | (first ? 8 : 0) |
                                   (has_umi ? 16 : 0));
                S.splits.push_back({qh, owner.umi, c, start, raw_end, first_end, last_start,
                                    qs, qs + qaln, owner.cell, (u8)rev, (u8)2, p[9], fl});
                if (is_supp && !has_sa) C.saw_supp_no_sa = true;
            }
        }
        if (is_supp) return;
        // Symmetric discordant mate half-records (collected on BOTH R1 and R2 ONLY when THIS read has MAPQ >= 20!)
        // Excludes normal 0..2.5 Mb inward linear spliced introns -> ~0 B on concordant BAMs, 100% mate-swap invariant!
        if (!a.other && c >= 0 && (flag & 0x1) && !(flag & 0x8) && ((flag & 0x40) || (flag & 0x80)) && p[9] >= 20) {
            const int mc_bam = Bam::i32(p + 20), mp = Bam::i32(p + 24);
            const int mc = (mc_bam >= 0 && mc_bam < (int)number.size()) ? number[mc_bam] : -1;
            if (mc >= 0 && mp >= 0) {
                const u8 s1 = (flag & 16) ? 1 : 0, s2 = (flag & 32) ? 1 : 0;
                const bool inter = (mc != c);
                const bool inv = (!inter && s1 == s2);
                const bool outw = (!inter && ((start < mp && s1 == 1 && s2 == 0) || (mp < start && s1 == 0 && s2 == 1))
                                   && std::abs(mp - start) >= 200);
                const bool far = (!inter && std::abs(mp - start) > 2500000);
                if (inter || inv || outw || far) {
                    const u64 pk = mix(qname_h ^ file_salt);
                    const u8 is_r1 = (flag & 0x40) ? 1 : 0;
                    S.cross.push_back({pk, c, start, s1, is_r1, p[9], 0});
                }
            }
        }
        const size_t o = S.block.size();
        int x = start, from = x, y = 0, aligned = 0;
        if (c >= 0) {
            if ((size_t)c >= C.raw_end.size()) C.raw_end.resize((size_t)c + 1, 0);
            const int raw_hi = (int)std::min<i64>(INT32_MAX, start + covers);
            if (raw_hi > C.raw_end[c]) C.raw_end[c] = raw_hi;
        }
        const bool lies = c >= 0 && !G.empty() && G.size(c), known = lies && bases && !a.other;
        for (int i = 0; i < n; ++i) {
            const int l = op(cigar, i) >> 4, z = op(cigar, i) & 15;
            if (z == 3) {
                if (x > from) {
                    S.block.push_back({from, x}), aligned += x - from;
                    // an aligner that knows an annotation puts its introns even where a read fits as well straight on
                    S.right.push_back(!known ? UNTOLD
                                      : beyond(c, cigar, n, seq, i, -1, x, y, l) && beyond(c, cigar, n, seq, i, 1, x + l, y, l)
                                          ? 1 + std::min(right(c, cigar, n, seq, i, -1, x, y), right(c, cigar, n, seq, i, 1, x + l, y))
                                          : Molecules::MUTE);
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
        if (!told && S.block.size() > o + 1) {
            if (lies) a.strand = strand(c, S.block.data() + o, S.block.size() - o);
            if (a.strand == 2 && !guide.empty()) a.strand = guide_strand(c, S.block.data() + o, S.block.size() - o);
        }
        a.whole = !(flag & 1) && aligned > SHORT;
        a.tail = S.tail.size();
        if (known && bases >= Tail::IN) tails(c, cigar, n, seq, bases, wrong, o, a, S);
        if (known && !mend.empty() && S.block.size() > o + 1) annotated(c, cigar, n, seq, bases, start, o, a, S);
        a.first = o, a.n = S.block.size() - o;
        if (!a.n) return;
        a.at = start, a.next = Bam::i32(p + 24);
        const bool one = !(flag & 1), first = one || (flag & 64);
        a.one = one, a.reverse = flag & 16, a.dir = a.reverse == first, a.second = !first;
        a.pair = !one && !(flag & 8) && Bam::i32(p + 20) == a.chrom && a.next >= 0;
        if (a.places > 1) C.elsewhere[a.other] += a.other ? 1 : a.places - 1;
        if (!a.other) {
            ++C.used;
            if (wrong >= 0) C.wrong += wrong, C.aligned += aligned;
            if (a.strand < 2)
                ++C.spliced[one], C.same[one] += a.strand == a.dir;
            else
                C.silent += a.n > 1;
        }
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
                    for (int z : beside) w.right.push_back((1 + z) | Molecules::MOVED);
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
             const Tail* t, const Owner* o, const Link& link, int chrom, Molecules& M) const {
        const int n = x.b.size();
        const u64 h = Molecules::content(x.b.data(), n, cut, strand, B.size[chrom]);
        const int info = (strand < 2 ? strand : 2 | dir) | whole << 3 | (int)(h >> 61) << 4 | one << 7 | Molecules::bits(doubt);
        M.add(x.b.data(), x.right.data(), n, {(int)cut, (u16)info, 1, 0, places, ends, link}, t, o, 1);
    }
    void single(const Pile& P, const Read& r, Molecules& M, Count& C) const {
        const Blocks x = blocks(P, r);
        Link link = r.link;
        if (link.name && !r.one) link.name += 1 + r.second;  // the mates of a pair are not taken for each other
        put(x, x.b.size(), r.strand, r.dir, r.doubt, r.places, r.whole, r.one, r.ends, P.tail.data() + r.tail,
            P.owner.data() + r.owner, link, r.chrom, M);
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
        if (b.b < a.b || (b.b == a.b && rb->reverse < ra->reverse)) std::swap(a, b), std::swap(pa, pb), std::swap(ra, rb);
        const int strand = std::min(p.strand, q.strand);
        const u8 doubt = std::max(p.doubt, q.doubt);
        const u16 places = std::max(p.places, q.places);
        const Link link{std::max(p.link.name, q.link.name),
                        p.both ? std::max(p.link.off, q.link.off) : (u16)std::min(65535, p.link.off + q.link.off),
                        (u16)std::min(65535, p.link.bare + q.link.bare)};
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
            put(x, cut, strand, p.dir, doubt, places, false, false, ends, v, &owner, link, p.chrom, M);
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
    // Reads whose mates come later, each in a few bytes. They lie by the place where both have come, in classes that are the
    // narrower the closer it is: a radix heap. So those whose mates come now are found without a look at the others, however
    // many wait; and only the bytes that came last are in memory. If the reads do not come by place, all wait for the end,
    // and lie by a part of the name
    class Later {
        static constexpr int BITS = 4, WAYS = 1 << BITS, LEVELS = 64 / BITS;  // a place in digits
        static constexpr size_t MUCH = 1 << 20;                              // bytes: more are written to the file
        struct Class {
            vector<Kept> old;
            vector<u8> fresh;
        };
        array<array<Class, WAYS>, LEVELS> all;  // by the first digit that differs from the last place, and what it is
        u64 last = 0;                           // none of them has a mate before it
        size_t here = 0;                        // bytes in memory
        bool sorted = true;
        vector<u8> room;
        u64 due(const u8* p) const {
            const Read r = head(p);
            return sorted ? both(r) : mix(r.name) % PARTS;
        }

      public:
        static constexpr u64 PARTS = 1 << 12, END = ~0ULL;
        void add(const u8* p, size_t n) {
            const u64 at = due(p);
            const int z = at == last ? 0 : (63 - std::countl_zero(at ^ last)) / BITS;
            auto& x = all[z][at >> BITS * z & (WAYS - 1)].fresh;
            here -= x.size(), Coded::number(x, n), x.insert(x.end(), p, p + n), here += x.size();
            if (here <= MUCH) return;
            Class* most = &all[0][0];
            for (auto& v : all)
                for (auto& c : v)
                    if (c.fresh.size() > most->fresh.size()) most = &c;
            here -= most->fresh.size(), most->old.emplace_back(most->fresh), vector<u8>().swap(most->fresh);
        }
        template <class Fn>
        void take(u64 to, Fn fn) {  // all whose mates come up to a place
            vector<Class> v;
            for (int z = 0; z < LEVELS; ++z)
                for (u64 d = 0; d < WAYS; ++d) {
                    Class& c = all[z][d];
                    const u64 above = z + 1 < LEVELS ? last >> BITS * (z + 1) << BITS * (z + 1) : 0;
                    if ((c.old.empty() && c.fresh.empty()) || (above | d << BITS * z) > to) continue;
                    here -= c.fresh.size(), v.push_back(std::move(c)), c = Class();
                }
            last = to;
            for (auto& c : v) {
                auto each = [&](const u8* p, size_t bytes) {
                    for (const u8* end = p + bytes; p < end;) {
                        const size_t n = Coded::number(p);
                        due(p) > to ? add(p, n) : fn(p, n);
                        p += n;
                    }
                };
                for (auto& x : c.old) each(x.read(0, x.size(), room), x.size()), x = Kept();
                each(c.fresh.data(), c.fresh.size());
            }
        }
        void any_order() {  // from now on
            auto v = std::move(all);
            all = {}, last = here = 0, sorted = false;
            auto again = [&](const u8* p, size_t bytes) {
                for (const u8* end = p + bytes; p < end;) {
                    const size_t n = Coded::number(p);
                    add(p, n), p += n;
                }
            };
            for (auto& w : v)
                for (auto& c : w) {
                    for (auto& x : c.old) again(x.read(0, x.size(), room), x.size()), x = Kept();
                    again(c.fresh.data(), c.fresh.size()), vector<u8>().swap(c.fresh);
                }
        }
    };
    struct Come {
        u32 key;
        u32 size;   // so many bytes
        size_t at;  // from here on
    };
    struct Waiting {
        Later later;
        vector<pair<int, int>> ask;      // slice and read of those in the present batch that have mates,
        vector<pair<u32, u32>> slot;     // and a table of them: what mates have in common, and the number from 1 on
        vector<pair<u32, size_t>> mate;  // of one of them, and where it is in these bytes
        vector<u8> found, code;
        vector<Come> come;               // those that can be put together now
        vector<u8> bytes;
        Molecules one;
        Pile pile, other;
        std::map<int, Molecules> alone;  // reads whose mates never come, by chromosome
        vector<pair<int, Coded>> out;
    };
    static u32 key(const Read& r) {  // the same for both mates
        return mix(mix(r.name + r.other) ^ ((u64)(u32)std::min(r.at, r.next) << 32 | (u32)std::max(r.at, r.next))) >> 32;
    }
    // One that waits: name, place, how it lies, chromosome, place of the mate, and the molecule that it shows
    void keep(vector<u8>& o, const Pile& P, const Read& r, Molecules& M) const {
        o.resize(12);
        memcpy(&o[0], &r.name, 8), memcpy(&o[8], &r.at, 4);
        o.push_back(r.reverse | r.second << 1 | r.dir << 2 | r.other << 3 | r.both << 4);
        Coded::number(o, r.chrom);
        Coded::number(o, (u64)((u32)r.next - (u32)r.at));
        M.clear(), M.owned = cells;
        M.add(P.block.data() + r.first, P.right.data() + r.first, r.n,
              {r.n, (u16)(r.strand | Molecules::bits(r.doubt)), 1, 0, r.places, r.ends, r.link}, P.tail.data() + r.tail,
              P.owner.data() + r.owner, 1);
        Coded::put(o, M, 0, 1, 0, M[0]->first - r.at, r.link, cells ? &M.owner : nullptr);
    }
    static Read head(const u8*& p) {  // all but the molecule
        Read r{};
        memcpy(&r.name, p, 8), memcpy(&r.at, p + 8, 4);
        p += 12;
        r.reverse = *p & 1, r.second = *p >> 1 & 1, r.dir = *p >> 2 & 1, r.other = *p >> 3 & 1, r.both = *p >> 4 & 1, ++p;
        r.chrom = Coded::number(p), r.next = (int)((u32)r.at + (u32)Coded::number(p));
        return r;
    }
    static bool mates(const Read& a, const Read& b) {
        return a.name == b.name && a.second != b.second && a.other == b.other && a.chrom == b.chrom && a.at == b.next && a.next == b.at;
    }
    Read open(const u8* p, Molecules& M) const {
        Read r = head(p);
        int start = r.at;
        M.clear(), M.owned = cells;
        Coded::get(p, nullptr, M, start);
        r.n = M.blocks(0), r.strand = M.strand(0), r.doubt = M.doubt(0), r.places = M.places[0], r.ends = M.ends[0], r.pair = true;
        r.link = M.link[0];
        return r;
    }
    Read open(const u8* p, Molecules& M, Pile& P) const {  // the same as if it had just been read
        const Read r = open(p, M);
        P.block = M.block, P.right = M.right, P.tail = M.tail, P.owner = M.owner;
        return r;
    }
    static i64 place(int chrom, int at) { return (i64)chrom << 32 | (u32)at; }
    static i64 both(const Read& r) { return place(r.chrom, std::max(r.at, r.next)); }  // where it and its mate have come
    vector<Waiting> wait;  // by a part of the names
    int part(u64 name) const { return (name >> 8) % wait.size(); }

  public:
    Reads(const Bam& B_, const Genome& G_, const Guide& guide_, const vector<int>& number_, Cells* cells_, int D_, int th, int file_)
        : B(B_), G(G_), guide(guide_), number(number_), mend(G_, guide_), cells(cells_), D(D_), file((u64)file_ % (1 << 14) * 4), wait(th) {}
    // The molecules of a file, by chromosome, and then those of other alignments than the first one of a read
    vector<vector<Coded>> all(Bam& file, Count& total, vector<SplitPiece>* out_splits = nullptr,
                              vector<CrossMate>* out_cross = nullptr) {
        const int th = wait.size();
        vector<vector<Coded>> out(list(0, true) * 2);
        vector<Count> C(th);
        vector<Slice> S(4 * th);
        bool sorted = true;
        i64 here = 0;  // the place that the file has come to
        auto order = [&](bool now) {
            if (sorted && !now) each_of(th, th, [&](size_t w) { wait[w].later.any_order(); });
            sorted = now;
        };
        auto collect = [&](auto& v) {
            for (auto& s : v)
                for (auto& x : s.out) out[x.first].push_back(std::move(x.second));
        };
        order(file.sorted);
        while (file.next()) {
            const size_t n = B.record.size();
            each_of(S.size(), th, [&](size_t s) {
                S[s].clear(), S[s].out.clear(), S[s].splits.clear(), S[s].cross.clear(), S[s].from = S[s].to = -1, S[s].sorted = true;
                for (size_t i = n * s / S.size(); i < n * (s + 1) / S.size(); ++i) {
                    const u8* p = B.record[i];
                    const i64 at = Bam::i32(p) < 0 ? INT64_MAX : place(Bam::i32(p), Bam::i32(p + 4));
                    S[s].sorted &= at >= S[s].to, S[s].to = at;
                    if (S[s].from < 0) S[s].from = at;
                    parse(p, S[s], C[omp_get_thread_num()]);
                }
                S[s].mate.assign(S[s].read.size(), {});
            });
            bool still = sorted;
            for (auto& s : S) {
                if (s.from < 0) continue;
                still &= s.sorted && s.from >= here, here = s.to;
            }
            order(still);
            each_of(th, th, [&](size_t w) { match(S, w, sorted, here, C[omp_get_thread_num()]); });
            each_of(S.size(), th, [&](size_t s) { build(S[s], C[omp_get_thread_num()]); });
            collect(S), collect(wait);
            if (out_splits)
                for (auto& s : S)
                    out_splits->insert(out_splits->end(), s.splits.begin(), s.splits.end());
            if (out_cross)
                for (auto& s : S)
                    out_cross->insert(out_cross->end(), s.cross.begin(), s.cross.end());
        }
        each_of(th, th, [&](size_t w) { close(wait[w], sorted, C[omp_get_thread_num()]); });
        collect(wait);
        vector<Waiting>(th).swap(wait);
        for (auto& c : C) total.add(c);
        return out;
    }
    // Targeted fallback pass ONLY for non-standard synthetic BAMs emitting 0x800 without SA:Z: on primary
    static void fill_missing_sa_primaries(Bam& file, int file_idx, const vector<int>& number, Cells* cells,
                                          vector<SplitPiece>& splits) {
        std::unordered_set<u64> want, have_prim;
        for (const auto& sp : splits) {
            if (sp.flags & 1) want.insert(sp.qhash);
            else have_prim.insert(sp.qhash);
        }
        for (u64 qh : have_prim) want.erase(qh);
        if (want.empty()) return;
        const u64 file_salt = (u64)((u32)file_idx % (1u << 14)) * 0x9e3779b97f4a7c15ULL;
        while (file.next()) {
            for (const u8* p : file.record) {
                const u8* e = p + Bam::i32(p - 4);
                const int chrom = Bam::i32(p), name = p[8], ops = p[12] | p[13] << 8,
                          bases = Bam::i32(p + 16), flag = p[14] | p[15] << 8;
                if ((flag & 0x904) || chrom < 0 || chrom >= (int)number.size() || name < 1 || bases < 0 ||
                    32 + name + 4 * (i64)ops + ((i64)bases + 1) / 2 + bases > e - p) continue;
                const u8 *q = p + 32, *cigar = q + name, *seq = cigar + 4 * (size_t)ops;
                u64 h = 1469598103934665603ULL;
                for (int i = 0; i + 1 < name; ++i) h = (h ^ q[i]) * 1099511628211ULL;
                const bool one = !(flag & 1), first = one || (flag & 64);
                const u64 qh = mix(h ^ file_salt ^ (first ? 0x9e3779b97f4a7c15ULL : 0xbf58476d1ce4e5b9ULL));
                if (!want.count(qh)) continue;
                Owner owner;
                bool has_umi = false;
                const u8* t = seq + ((size_t)bases + 1) / 2 + bases;
                int n = ops;
                while (t + 3 < e) {
                    const char k0 = t[0], k1 = t[1], ty = t[2];
                    t += 3;
                    if (ty == 'A' || ty == 'c' || ty == 'C') { if (t + 1 > e) break; t += 1; }
                    else if (ty == 's' || ty == 'S') { if (t + 2 > e) break; t += 2; }
                    else if (ty == 'i' || ty == 'I' || ty == 'f') { if (t + 4 > e) break; t += 4; }
                    else if (ty == 'Z' || ty == 'H') {
                        const char* s = (const char*)t;
                        while (t < e && *t) ++t;
                        const size_t l = (const char*)t - s;
                        if (cells && cells->tag[0] == k0 && cells->tag[1] == k1) owner.cell = cells->find(string(s, l));
                        if (cells && cells->umi[0] == k0 && cells->umi[1] == k1 && cells->count && Cells::read(s, l, owner)) has_umi = true;
                        if (t < e) ++t;
                    } else if (ty == 'B' && t + 5 <= e) {
                        const char s = *t;
                        const i64 m = Bam::i32(t + 1), sz = 5 + m * (s == 'c' || s == 'C' ? 1 : s == 's' || s == 'S' ? 2 : 4);
                        if (m < 0 || sz > e - t) break;
                        if (k0 == 'C' && k1 == 'G' && s == 'I') cigar = t + 5, n = (int)m;
                        t += sz;
                    } else break;
                }
                const int start = Bam::i32(p + 4), c = number[chrom];
                if (start < 0 || c < 0) continue;
                i64 covers = 0, rpos = start, fbe = -1, lbs = start;
                int lclip = 0, rclip = 0, qaln = 0;
                bool saw_n = false;
                for (int i = 0; i < n; ++i) {
                    const int l = op(cigar, i) >> 4, z = op(cigar, i) & 15;
                    if (0x18d >> z & 1) covers += l;
                    if (z == 4 || z == 5) { if (qaln == 0) lclip += l; else rclip += l; }
                    else if (z == 0 || z == 1 || z == 7 || z == 8) qaln += l;
                    if (z == 3) { if (!saw_n) fbe = rpos, saw_n = true; rpos += l; lbs = rpos; }
                    else if (0x18d >> z & 1) rpos += l;
                }
                if (qaln >= 15 && start + covers <= file.size[chrom]) {
                    const bool rev = (flag & 16) != 0;
                    const int qs = rev ? rclip : lclip;
                    const int raw_end = (int)std::min<i64>(INT32_MAX, start + covers);
                    const int first_end = (fbe >= 0) ? (int)std::min<i64>(INT32_MAX, fbe) : raw_end;
                    const int last_start = saw_n ? (int)std::min<i64>(INT32_MAX, lbs) : start;
                    const u8 fl = (u8)((one ? 4 : 0) | (first ? 8 : 0) | (has_umi ? 16 : 0));
                    splits.push_back({qh, owner.umi, c, start, raw_end, first_end, last_start,
                                      qs, qs + qaln, owner.cell, (u8)rev, (u8)2, p[9], fl});
                }
            }
        }
    }

  private:
    // Other alignments than the first ones have lists of their own, after those of all chromosomes
    int list(int chrom, bool other) const { return chrom + other * (int)B.chrom.size(); }
    Molecules& alone(Waiting& W, const Read& r) const {
        Molecules& M = W.alone.emplace(list(r.chrom, r.other), Molecules((bool)cells)).first->second;
        if (M.size() == Molecules::SPLIT) W.out.push_back({list(r.chrom, r.other), Coded(M)}), M.clear();
        return M;
    }
    void leave(Waiting& W) const {
        for (auto& x : W.alone)
            if (x.second.size()) W.out.push_back({x.first, Coded(x.second)});
        W.alone.clear();
    }
    // Puts those together that have come with their mates; the others are alone. A read can have several alignments at one
    // place: then the mates go together by what these are, not by which came first
    void together(Waiting& W, Count& C) const {
        Count none;
        auto byte = [&](const Come& x) { return &W.bytes[x.at]; };
        struct Same {  // of both mates
            u64 name;
            int chrom;
            array<int, 2> at;
            bool second;
            auto tie() const { return std::tie(name, chrom, at); }
        };
        auto same = [&](const Come& x) {
            const u8* p = byte(x);
            const Read r = head(p);
            return Same{r.name, r.chrom, {r.second ? r.next : r.at, r.second ? r.at : r.next}, r.second};
        };
        auto put = [&](const Come& x, const Come* y) {
            const Read r = open(byte(x), W.one, W.pile);
            Count& c = r.other ? none : C;
            if (!y) return single(W.pile, r, alone(W, r), c);
            const Read q = open(byte(*y), W.one, W.other);
            two(W.pile, r, W.other, q, alone(W, r), c);
        };
        auto& v = W.come;
        std::sort(v.begin(), v.end(), [](const Come& a, const Come& b) { return std::tie(a.key, a.at) < std::tie(b.key, b.at); });
        for (size_t i = 0, j; i < v.size(); i = j) {
            for (j = i + 1; j < v.size() && v[j].key == v[i].key; ++j) {}
            if (j - i > 2)
                std::sort(&v[i], &v[i] + (j - i), [&](const Come& a, const Come& b) {
                    const Same s = same(a), t = same(b);
                    if (s.tie() != t.tie()) return s.tie() < t.tie();
                    return s.second != t.second ? t.second : std::lexicographical_compare(byte(a), byte(a) + a.size, byte(b), byte(b) + b.size);
                });
            for (size_t a = i, c; a < j; a = c) {
                const Same s = same(v[a]);
                size_t b = a;  // the first one of the other mates
                for (c = a; c < j; ++c) {
                    const Same t = same(v[c]);
                    if (t.tie() != s.tie()) break;
                    b += t.second == s.second;
                }
                for (size_t k = 0; k < std::max(b - a, c - b); ++k) k < b - a ? put(v[a + k], b + k < c ? &v[b + k] : nullptr) : put(v[b + k], nullptr);
            }
        }
        v.clear(), W.bytes.clear();
    }
    void come(Waiting& W, const Read& r, const u8* p, size_t bytes) const {
        W.come.push_back({key(r), (u32)bytes, W.bytes.size()}), W.bytes.insert(W.bytes.end(), p, p + bytes);
    }
    // Those of the present batch find their mates among those that waited for this place, or in the batch itself. If the
    // file is sorted, one whose mate should have come is alone; the others wait. Other alignments than the first one of a
    // read wait till all that lie at both places have come
    void match(vector<Slice>& S, int w, bool sorted, i64 here, Count& C) {
        Waiting& W = wait[w];
        W.out.clear(), W.ask.clear(), W.mate.clear(), W.found.clear();
        for (int z = 0; z < (int)S.size(); ++z)
            for (int i = 0; i < (int)S[z].read.size(); ++i)
                if (S[z].read[i].pair && part(S[z].read[i].name) == w) W.ask.push_back({z, i});
        auto read = [&](u32 k) -> const Read& { return S[W.ask[k].first].read[W.ask[k].second]; };
        auto mate = [&](u32 k) -> Mate& { return S[W.ask[k].first].mate[W.ask[k].second]; };
        const size_t mask = std::bit_ceil(2 * W.ask.size() + 1) - 1;
        W.slot.assign(mask + 1, {0, 0});
        // the first one of the batch, up to one of them, that is the mate of a read and has none: its number from 1 on
        auto find = [&](const Read& r, u32 before) {
            const u32 x = key(r);
            for (size_t z = x & mask; const u32 k = W.slot[z].second; z = (z + 1) & mask)
                if (W.slot[z].first == x && k <= before && mate(k - 1).read == Mate::ALONE && mates(read(k - 1), r)) return k;
            return 0u;
        };
        const u32 n = W.ask.size();
        for (u32 k = 0; k < n; ++k) {
            if (read(k).other) continue;
            const u32 x = key(read(k));
            size_t z = x & mask;
            while (W.slot[z].second) z = (z + 1) & mask;
            W.slot[z] = {x, k + 1};
        }
        if (sorted)
            W.later.take(here, [&](const u8* p, size_t bytes) {
                const u8* q = p;
                const Read r = head(q);
                if (r.other && both(r) < here) {
                    come(W, r, p, bytes);
                } else if (const u32 k = r.other ? 0 : find(r, n)) {
                    mate(k - 1).read = Mate::WAITED, W.mate.push_back({k - 1, W.found.size()}), W.found.insert(W.found.end(), p, p + bytes);
                } else if (both(r) < here) {
                    const Read x = open(p, W.one, W.pile);
                    single(W.pile, x, alone(W, x), C);
                } else {
                    W.later.add(p, bytes);
                }
            });
        for (auto& x : W.mate) mate(x.first).waited = &W.found[x.second];
        for (u32 k = 0; k < n; ++k) {
            Mate& m = mate(k);
            if (m.read != Mate::ALONE || read(k).other) continue;
            if (const u32 j = find(read(k), k)) {
                m.pile = &S[W.ask[j - 1].first], m.read = W.ask[j - 1].second, mate(j - 1).read = Mate::LEAVES;
            }
        }
        for (u32 k = 0; k < n; ++k) {
            const Read& r = read(k);
            Mate& m = mate(k);
            const bool now = sorted && both(r) < here;
            if (m.read != Mate::ALONE || (now && !r.other)) continue;
            m.read = Mate::WAITS, keep(W.code, S[W.ask[k].first], r, W.one);
            now ? come(W, r, W.code.data(), W.code.size()) : W.later.add(W.code.data(), W.code.size());
        }
        together(W, C), leave(W);
    }
    // At the end of the file
    void close(Waiting& W, bool sorted, Count& C) const {
        W.out.clear();
        for (u64 part = sorted ? Later::END : 0; part == Later::END || part < Later::PARTS; ++part) {
            W.later.take(part, [&](const u8* p, size_t bytes) {
                const u8* q = p;
                come(W, head(q), p, bytes);
            });
            together(W, C);
            if (sorted) break;
        }
        leave(W);
    }
    void build(Slice& s, Count& C) const {
        Molecules one, M[2] = {Molecules((bool)cells), Molecules((bool)cells)};
        Count none;
        Pile pile;
        for (size_t i = 0, j; i < s.read.size(); i = j) {
            for (j = i; j < s.read.size() && s.read[j].chrom == s.read[i].chrom; ++j) {
                const Read& r = s.read[j];
                const Mate& m = s.mate[j];
                Molecules& to = M[r.other];
                Count& count = r.other ? none : C;
                if (m.waited)
                    two(pile, open(m.waited, one, pile), s, r, to, count);
                else if (m.pile)
                    two(*m.pile, m.pile->read[m.read], s, r, to, count);
                else if (m.read == Mate::ALONE)
                    single(s, r, to, count);
            }
            for (int k : {0, 1})
                if (M[k].size()) s.out.push_back({list(s.read[i].chrom, k), Coded(M[k])}), M[k].clear();
        }
    }
};

}  // namespace weft::rg
