// The sample: sequenced molecules (fragments) on every chromosome, what is measured over all of them, and how they are
// divided into halves.
#pragma once
#include "bam.hpp"

namespace weft::rg {
#ifndef SALT
#define SALT 0  // another number divides the sample and the genome into other parts; only for tests
#endif
static constexpr int WAYS = 7;  // of dividing the sample into halves

struct Cfg {
    int th = 8;  // threads
    int D = 9;   // differences below this many bases are wobble of the alignment, not structure
    int stranded = 0;  // 0=auto, 1=forward, 2=reverse, 3=unstranded
    bool use_umi = false;
    bool need_cells = false;
    string umi_tag = "UB";
    string cb_tag = "CB";
};

// The molecules of one chromosome. A pair whose mates do not overlap has a gap of unknown content after its first cut
// blocks.
struct Fragments {
    vector<Block> block;
    vector<u8> right;  // for each block: right bases beside the intron after it (see Bam)
    vector<u32> first{0};
    vector<u16> cut;
    vector<u8> info;  // bits 0-1: strand of the transcript, 2 if unknown; bit 2: strand if read 1 has the direction of
                      // the transcript; bit 3: the reads fit in several places; bits 4-6: part of the sample; bit 7:
                      // one read, not a pair; later: one that shows a whole molecule
    vector<u32> key;  // of its content
    vector<u32> at;   // 1 + the place of its tails, 0 if it has none; empty if none has
    vector<Tails> tails;
    vector<u32> cell;  // optional cell_id (1-based into Sample::cell_names, 0 if untagged); empty if !need_cells
    vector<u16> nh;    // optional NH multi-mapping count (>= 1); empty if all molecules on chrom have NH == 1
    vector<u64> umi;   // optional encoded UMI bits (only populated during multi-BAM use_umi before cross-file dedup)
    vector<u8> umi_len;
    float weight(size_t i) const { return i < nh.size() && nh[i] > 1 ? 1.0f / (float)nh[i] : 1.0f; }
    size_t size() const { return info.size(); }
    int strand(size_t i) const { return info[i] & 3; }
    bool several(size_t i) const { return info[i] & 8; }
    bool single(size_t i) const { return info[i] & 128; }
    bool whole(size_t i) const { return info[i] & 128; }
    // The sample is divided into 8 parts, and these into halves in 7 ways, any two of which share half of each half.
    // Equal fragments stay together: copies of one molecule are no independent evidence.
    int side(size_t i, int way) const { return std::popcount((unsigned)(info[i] >> 4 & (way + 1))) & 1; }
    // The key of a molecule and that of its mirror image on the other strand of the chromosome are the same
    static u64 content(const vector<Block>& b, size_t c, int strand, int chromosome) {
        const size_t n = b.size();
        u64 h = mix(strand * 1000003ULL + c), g = mix((strand < 2 ? 1 - strand : 2) * 1000003ULL + (c < n ? n - c : n));
        for (size_t i = 0; i < n; ++i) {
            const Block &x = b[i], &y = b[n - 1 - i];
            h = mix(h ^ ((u64)(u32)x.first << 32 | (u32)x.second));
            g = mix(g ^ ((u64)(u32)(chromosome - y.second) << 32 | (u32)(chromosome - y.first)));
        }
        return mix(h + g + SALT);
    }
    static u64 hash_bytes(const string& s) {
        u64 h = 14695981039346656037ULL;
        for (unsigned char c : s) h = (h ^ c) * 1099511628211ULL;
        return mix(h);
    }
    void add(const vector<Block>& b, const vector<u8>& r, size_t c, int strand, int dir, bool sev, bool one,
             int chromosome, const Tails* t, u32 cell_id = 0, bool keep_cell = false, u16 places_ = 1,
             u64 mol_salt = 0) {
        u64 h = content(b, c, strand, chromosome);
        if (mol_salt) h = mix(h ^ mol_salt);
        block.insert(block.end(), b.begin(), b.end());
        right.insert(right.end(), r.begin(), r.end());
        first.push_back(block.size());
        cut.push_back(c);
        info.push_back(strand | dir << 2 | sev << 3 | (h >> 61) << 4 | one << 7);
        key.push_back((u32)h);
        if (keep_cell) cell.push_back(cell_id);
        if (places_ > 1 || !nh.empty()) {
            nh.resize(size() - 1, 1);
            nh.push_back(std::max<u16>(1, places_));
        }
        if (!t) return;
        tails.push_back(*t);
        at.resize(size(), 0), at.back() = tails.size();
    }
    void take(const Fragments& o, size_t i, u32 from, u32 to) {  // some blocks of a molecule
        const u32 gap = o.first[i] + o.cut[i];
        block.insert(block.end(), o.block.begin() + from, o.block.begin() + to);
        if (!o.right.empty()) right.insert(right.end(), o.right.begin() + from, o.right.begin() + to);
        first.push_back(block.size());
        cut.push_back(gap > from && gap < to ? gap - from : to - from);
        const bool all = from == o.first[i] && to == o.first[i + 1];
        info.push_back(all ? o.info[i] : o.info[i] & 127), key.push_back(o.key[i]);  // a part is no whole molecule
        if (!o.cell.empty() || !cell.empty()) {
            const u32 cv = i < o.cell.size() ? o.cell[i] : 0u;
            cell.resize(size() - 1, 0);
            cell.push_back(cv);
        }
        if (!o.nh.empty() || !nh.empty()) {
            const u16 nv = i < o.nh.size() ? o.nh[i] : (u16)1;
            nh.resize(size() - 1, 1);
            nh.push_back(nv);
        }
        if (!o.umi.empty() || !umi.empty()) {
            const u64 uv = i < o.umi.size() ? o.umi[i] : 0ULL;
            const u8 lv = i < o.umi_len.size() ? o.umi_len[i] : (u8)0;
            umi.resize(size() - 1, 0ULL);
            umi_len.resize(size() - 1, 0);
            umi.push_back(uv), umi_len.push_back(lv);
        }
        if (all && i < o.at.size() && o.at[i]) at.resize(size(), 0), at.back() = o.at[i];
    }
    void take_copy_tail(const Fragments& o, size_t i) {  // whole molecule into an independent Fragments (copies Tails)
        const u32 from = o.first[i], to = o.first[i + 1];
        block.insert(block.end(), o.block.begin() + from, o.block.begin() + to);
        if (!o.right.empty()) right.insert(right.end(), o.right.begin() + from, o.right.begin() + to);
        first.push_back(block.size());
        cut.push_back(o.cut[i]);
        info.push_back(o.info[i]), key.push_back(o.key[i]);
        if (!o.cell.empty()) cell.push_back(o.cell[i]);
        if (!o.nh.empty()) nh.push_back(o.nh[i]);
        if (i < o.at.size() && o.at[i]) {
            tails.push_back(o.tails[o.at[i] - 1]);
            at.resize(size(), 0), at.back() = tails.size();
        }
    }
    void put(const vector<Block>& b, u8 info_, u32 key_, u32 cell_id = 0, bool keep_cell = false,
             u16 places_ = 1, bool keep_nh = false) {
        block.insert(block.end(), b.begin(), b.end());
        right.resize(block.size(), 0);
        first.push_back(block.size());
        cut.push_back(b.size());
        info.push_back(info_), key.push_back(key_);
        if (keep_cell) cell.push_back(cell_id);
        if (keep_nh) nh.push_back(std::max<u16>(1, places_));
    }
    void sort() {  // by position, so that neighbours in memory are neighbours on the chromosome
        vector<u32> order(size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](u32 a, u32 b) {
            const u32 a0 = first[a], a1 = first[a + 1], b0 = first[b], b1 = first[b + 1];
            const int x = block[a0].first, y = block[b0].first;
            if (x != y) return x < y;
            if (key[a] != key[b]) return key[a] < key[b];
            if (info[a] != info[b]) return info[a] < info[b];
            const u32 na = a1 - a0, nb = b1 - b0;
            if (na != nb) return na < nb;
            for (u32 k = 0; k < na; ++k)
                if (block[a0 + k] != block[b0 + k]) return block[a0 + k] < block[b0 + k];
            if (cut[a] != cut[b]) return cut[a] < cut[b];
            return a < b;
        });
        Fragments g;
        g.block.reserve(block.size()), g.right.reserve(right.size());
        g.first.reserve(first.size());
        g.cut.reserve(size()), g.info.reserve(size()), g.key.reserve(size());
        for (u32 i : order) g.take(*this, i, first[i], first[i + 1]);
        g.tails = std::move(tails);
        *this = std::move(g);
    }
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

struct Trust {  // probability that an intron of the reads is real
    int left, right;
    float real, reads;
    bool operator<(const Trust& o) const { return std::tie(left, right) < std::tie(o.left, o.right); }
};

struct Alone {  // a gene without introns
    int lo, hi, strand;
    int track;          // the strand of the molecules that show it, 2 if they do not tell
    int before, after;  // where the exons of others end and begin that lie beside it in the same covered sequence
    double n[2];        // fragments, and whole molecules
    double p;           // probability
};

struct Sample {
    vector<string> chrom;
    vector<int> size;  // of the chromosomes
    Genome G;
    vector<Fragments> F;          // by chromosome
    vector<vector<Trust>> trust;  // by strand of a chromosome; introns that are not listed are real
    vector<vector<Alone>> alone;  // by chromosome
    double length = 200;          // mean length of a molecule, as far as it is seen
    double fragment = 200;        // the same for pairs and short reads
    double longest = 600;         // 99.5% of these are shorter
    double whole = 0;             // mean length of the reads that show a whole molecule
    double wholes = 0;
    bool unstranded_no_ref = false;
    vector<string> cell_names;  // 1-based cell_id -> canonical sorted CB barcode string
    vector<vector<pair<int, int>>> guide;  // by 2*chrom + strand: sorted unique annotated introns            // how many of these there are for one fragment per place on their transcripts
    vector<double>
        places_;  // number of places for one of these on a transcript, by its length: for those that fit on it
    double places(double l) const {
        const size_t i = (size_t)l;
        return i < places_.size() ? places_[i] : places_.back() + (l - (places_.size() - 1.0));
    }
};

namespace reading {
struct Read {
    u64 name;
    u32 first, tails;  // the latter as in Fragments
    u16 n;
    u8 strand, dir, several;
    bool one;  // not a pair
    u16 places = 1;
    u64 umi = 0;
    u32 cb_idx = 0;  // 1-based index into local cb table, 0 if none
    u8 umi_len = 0;
};
struct Blocks {
    vector<Block> b;
    vector<u8> right;  // see Fragments
};
struct Pile : Blocks {  // alignments of a chromosome that wait for their mates
    vector<Read> r;
    vector<Tails> tails;
    vector<string> cb_pool;
    std::unordered_map<string, u32> cb_map;
    u32 intern_cb(const string& s) {
        if (s.empty()) return 0;
        auto it = cb_map.find(s);
        if (it != cb_map.end()) return it->second;
        u32 id = (u32)cb_pool.size() + 1;
        cb_pool.push_back(s);
        cb_map.emplace(s, id);
        return id;
    }
};
static inline bool hamming1_2bit(u64 a, u64 b) {
    u64 x = a ^ b;
    u64 diff = (x | (x >> 1)) & 0x5555555555555555ULL;
    return std::popcount(diff) == 1;
}
static inline bool frag_splice_compat(const vector<Block>& a, size_t cut_a,
                                      const vector<Block>& b, size_t cut_b) {
    if (a.empty() || b.empty()) return false;
    // Require at least one overlapping exon block so disjoint loci never fuse
    bool any_ov = false;
    for (const auto& xa : a)
        for (const auto& xb : b)
            if (xa.first < xb.second && xb.first < xa.second) { any_ov = true; break; }
    if (!any_ov) return false;
    auto check = [&](const vector<Block>& u, size_t cu, const vector<Block>& v, size_t cv) {
        // Real introns of u (excluding mate gap cu) must not overlap any exon of v,
        // and any real intron of u spanned within one contiguous mate of v must also exist as a real intron of v.
        auto v_mate_span = [&](size_t m0, size_t m1, int l, int r) -> bool {
            if (m0 >= m1) return false;
            return v[m0].first < r && l < v[m1 - 1].second;
        };
        for (size_t i = 0; i + 1 < u.size(); ++i) {
            if (i + 1 == cu) continue;  // mate gap is NOT a splice intron!
            const int l = u[i].second, r = u[i + 1].first;
            for (const auto& xb : v)
                if (xb.first < r && l < xb.second) return false;
            const bool in_m1 = v_mate_span(0, std::min(cv, v.size()), l, r);
            const bool in_m2 = cv < v.size() && v_mate_span(cv, v.size(), l, r);
            if (in_m1 || in_m2) {
                bool found = false;
                for (size_t j = 0; j + 1 < v.size(); ++j)
                    if (j + 1 != cv && v[j].second == l && v[j + 1].first == r) { found = true; break; }
                if (!found) return false;
            }
        }
        return true;
    };
    if (!check(a, cut_a, b, cut_b) || !check(b, cut_b, a, cut_a)) return false;
    // Also verify merged representation needs at most 1 unsequenced mate gap (cut)
    vector<Block> segs = a;
    segs.insert(segs.end(), b.begin(), b.end());
    std::sort(segs.begin(), segs.end());
    vector<Block> m;
    for (const auto& s : segs) {
        if (!m.empty() && s.first <= m.back().second) m.back().second = std::max(m.back().second, s.second);
        else m.push_back(s);
    }
    int non_intron_gaps = 0;
    for (size_t k = 0; k + 1 < m.size(); ++k) {
        const int l = m[k].second, r = m[k + 1].first;
        bool is_iv = false;
        for (size_t i = 0; i + 1 < a.size(); ++i)
            if (i + 1 != cut_a && a[i].second == l && a[i + 1].first == r) { is_iv = true; break; }
        if (!is_iv)
            for (size_t j = 0; j + 1 < b.size(); ++j)
                if (j + 1 != cut_b && b[j].second == l && b[j + 1].first == r) { is_iv = true; break; }
        if (!is_iv) ++non_intron_gaps;
    }
    return non_intron_gaps <= 1;
}
static inline void merge_compat_frags(const vector<Block>& a, const vector<u8>& ra, size_t cut_a,
                                      const vector<Block>& b, const vector<u8>& rb, size_t cut_b,
                                      vector<Block>& ob, vector<u8>& oright, size_t& ocut) {
    // Union of exon blocks (never bridging across an unsequenced mate gap!)
    vector<Block> segs = a;
    segs.insert(segs.end(), b.begin(), b.end());
    std::sort(segs.begin(), segs.end());
    ob.clear();
    for (const auto& s : segs) {
        if (!ob.empty() && s.first <= ob.back().second) ob.back().second = std::max(ob.back().second, s.second);
        else ob.push_back(s);
    }
    // Map every real intron (excluding cut_a and cut_b) to its best right-base count
    std::map<pair<int, int>, u8> best_r;
    auto push_in = [&](const vector<Block>& x, const vector<u8>& rx, size_t cx) {
        for (size_t i = 0; i + 1 < x.size(); ++i) {
            if (i + 1 == cx) continue;
            const pair<int, int> key(x[i].second, x[i + 1].first);
            const u8 rv = i < rx.size() ? rx[i] : Bam::UNTOLD;
            auto it = best_r.find(key);
            if (it == best_r.end()) best_r[key] = rv;
            else if (rv != Bam::UNTOLD && (it->second == Bam::UNTOLD || rv > it->second)) it->second = rv;
        }
    };
    push_in(a, ra, cut_a), push_in(b, rb, cut_b);
    oright.assign(ob.size(), Bam::UNTOLD);
    ocut = ob.size();
    for (size_t k = 0; k + 1 < ob.size(); ++k) {
        auto it = best_r.find({ob[k].second, ob[k + 1].first});
        if (it != best_r.end()) oright[k] = it->second;
        else ocut = k + 1;  // preserve unsequenced paired-end mate gap!
    }
}
static constexpr int LONG = 2000;  // longer distances between mates on one exon are not used to measure the fragments

// One reading of a molecule whose mates overlap, if they agree on the introns: one that a mate does not have must lie
// beyond its ends, but for a few bases
static bool join(const Blocks& a, const Blocks& b, int D, Blocks& m) {
    vector<tuple<int, int, int>> in;  // introns, and the right bases beside them, less than none first
    auto agree = [&](const Blocks& x, const Blocks& y) {  // y with the introns of x
        for (size_t i = 0; i + 1 < x.b.size(); ++i) {
            const int l = x.b[i].second, r = x.b[i + 1].first;
            bool has = r < y.b[0].first + D || l > y.b.back().second - D;
            for (size_t k = 0; k + 1 < y.b.size() && !has; ++k) has = y.b[k].second == l && y.b[k + 1].first == r;
            if (!has) return false;
            in.push_back({l, r, x.right[i] == Bam::UNTOLD ? 1 : -x.right[i]});
        }
        return true;
    };
    if (!agree(a, b) || !agree(b, a)) return false;
    std::sort(in.begin(), in.end());  // of the two views of an intron the one with more right bases counts
    in.erase(std::unique(
                 in.begin(), in.end(),
                 [](auto& x, auto& y) { return std::get<0>(x) == std::get<0>(y) && std::get<1>(x) == std::get<1>(y); }),
             in.end());
    m.b.assign(1, {std::min(a.b[0].first, b.b[0].first), 0});
    m.right.clear();
    for (auto& [l, r, k] : in) {
        if (l <= m.b.back().first) return false;
        m.b.back().second = l;
        m.b.push_back({r, 0});
        m.right.push_back(k > 0 ? Bam::UNTOLD : -k);
    }
    m.b.back().second = std::max(a.b.back().second, b.b.back().second);
    m.right.push_back(Bam::UNTOLD);
    return true;
}
struct Count {
    vector<double> length = vector<double>(LONG + 1, 0);  // of the pairs that show it, and of short single reads
    size_t pairs = 0, joined = 0, single = 0, whole = 0;
    double bases = 0, whole_bases = 0;  // of the single reads, and of those that show a whole molecule
    void add(const Count& o) {
        for (int l = 0; l <= LONG; ++l) length[l] += o.length[l];
        pairs += o.pairs, joined += o.joined, single += o.single, bases += o.bases;
    }
};
struct UmiMeta {
    u64 umi;
    u32 cell;
    u8 len;
};
static void dedup_umi_inplace(Fragments& F, const vector<UmiMeta>& umeta, int chromosome,
                              bool need_cells, const vector<string>& cb_names, bool keep_umi = false) {
    struct Clus {
        u64 umi;
        u8 len;
        u32 cell;
        u8 strand, dir;
        bool sev, one;
        u16 places;
        int cnt;
        vector<Block> b;
        vector<u8> right;
        size_t cut;
        bool has_tail;
        Tails tail;
    };
    Fragments G;
    vector<size_t> valid;
    valid.reserve(F.size());
    for (size_t i = 0; i < F.size(); ++i) {
        if (umeta[i].len == 0) {
            G.take_copy_tail(F, i);
            if (keep_umi) G.umi.resize(G.size(), 0ULL), G.umi_len.resize(G.size(), 0);
        } else {
            valid.push_back(i);
        }
    }
    std::sort(valid.begin(), valid.end(), [&](size_t a, size_t b) {
        const int sa = F.strand(a), sb = F.strand(b);
        if (sa != sb) return sa < sb;
        const int da = sa == 2 ? ((F.info[a] >> 2) & 1) : 0;
        const int db = sb == 2 ? ((F.info[b] >> 2) & 1) : 0;
        if (da != db) return da < db;
        if (umeta[a].cell != umeta[b].cell) return umeta[a].cell < umeta[b].cell;
        if (umeta[a].len != umeta[b].len) return umeta[a].len < umeta[b].len;
        if (umeta[a].umi != umeta[b].umi) return umeta[a].umi < umeta[b].umi;
        const u32 a0 = F.first[a], a1 = F.first[a + 1], b0 = F.first[b], b1 = F.first[b + 1];
        const u32 na = a1 - a0, nb = b1 - b0;
        for (u32 k = 0; k < std::min(na, nb); ++k)
            if (F.block[a0 + k] != F.block[b0 + k]) return F.block[a0 + k] < F.block[b0 + k];
        if (na != nb) return na < nb;
        return F.cut[a] < F.cut[b];
    });
    for (size_t a = 0; a < valid.size();) {
        const int st = F.strand(valid[a]);
        const int dr_g = st == 2 ? ((F.info[valid[a]] >> 2) & 1) : 0;
        const u32 cid = umeta[valid[a]].cell;
        size_t b = a;
        while (b < valid.size() && F.strand(valid[b]) == st &&
               (st != 2 || ((F.info[valid[b]] >> 2) & 1) == dr_g) && umeta[valid[b]].cell == cid)
            ++b;
        vector<Clus> cl;
        for (size_t k = a; k < b;) {
            const u64 u0 = umeta[valid[k]].umi;
            const u8 l0 = umeta[valid[k]].len;
            size_t k2 = k;
            while (k2 < b && umeta[valid[k2]].umi == u0 && umeta[valid[k2]].len == l0) ++k2;
            const size_t base_cl = cl.size();
            for (size_t z = k; z < k2; ++z) {
                const size_t fi = valid[z];
                const vector<Block> fb(&F.block[F.first[fi]], &F.block[0] + F.first[fi + 1]);
                const vector<u8> fr(&F.right[F.first[fi]], &F.right[0] + F.first[fi + 1]);
                const size_t fc = F.cut[fi];
                const u8 fdir = (F.info[fi] >> 2) & 1;
                const bool fsev = F.several(fi);
                const bool fone = F.single(fi);
                const u16 fpl = fi < F.nh.size() ? F.nh[fi] : (u16)1;
                const bool fht = fi < F.at.size() && F.at[fi] > 0;
                const Tails ft = fht ? F.tails[F.at[fi] - 1] : Tails{};
                bool merged = false;
                for (size_t ci = base_cl; ci < cl.size(); ++ci) {
                    if (frag_splice_compat(cl[ci].b, cl[ci].cut, fb, fc)) {
                        vector<Block> ob;
                        vector<u8> oright;
                        size_t ocut = 0;
                        merge_compat_frags(cl[ci].b, cl[ci].right, cl[ci].cut, fb, fr, fc, ob, oright, ocut);
                        cl[ci].b.swap(ob), cl[ci].right.swap(oright), cl[ci].cut = ocut;
                        cl[ci].cnt += 1;
                        cl[ci].sev = cl[ci].sev && fsev;
                        cl[ci].one = cl[ci].one || fone;
                        cl[ci].places = std::min(cl[ci].places, fpl);
                        if (!cl[ci].has_tail && fht) cl[ci].has_tail = true, cl[ci].tail = ft;
                        merged = true;
                        break;
                    }
                }
                if (!merged) cl.push_back({u0, l0, cid, (u8)st, fdir, fsev, fone, fpl, 1, fb, fr, fc, fht, ft});
            }
            k = k2;
        }
        std::sort(cl.begin(), cl.end(), [](const Clus& x, const Clus& y) {
            return std::tie(y.cnt, x.len, x.umi, x.b, x.cut) < std::tie(x.cnt, y.len, y.umi, y.b, y.cut);
        });
        vector<u8> dead(cl.size(), 0);
        for (size_t i = 0; i < cl.size(); ++i) {
            if (dead[i]) continue;
            for (size_t j = i + 1; j < cl.size(); ++j) {
                if (dead[j] || cl[j].len != cl[i].len || cl[j].cnt >= cl[i].cnt) continue;
                if (hamming1_2bit(cl[i].umi, cl[j].umi) &&
                    frag_splice_compat(cl[i].b, cl[i].cut, cl[j].b, cl[j].cut)) {
                    vector<Block> ob;
                    vector<u8> oright;
                    size_t ocut = 0;
                    merge_compat_frags(cl[i].b, cl[i].right, cl[i].cut, cl[j].b, cl[j].right, cl[j].cut, ob, oright, ocut);
                    cl[i].b.swap(ob), cl[i].right.swap(oright), cl[i].cut = ocut;
                    cl[i].cnt += cl[j].cnt;
                    cl[i].sev = cl[i].sev && cl[j].sev;
                    cl[i].places = std::min(cl[i].places, cl[j].places);
                    dead[j] = 1;
                }
            }
        }
        for (size_t i = 0; i < cl.size(); ++i) {
            if (dead[i]) continue;
            auto& c = cl[i];
            u64 salt = (c.cell && c.cell <= cb_names.size()) ? Fragments::hash_bytes(cb_names[c.cell - 1]) : 0ULL;
            if (c.len) salt = mix(salt ^ mix(c.umi ^ ((u64)c.len << 56)));
            G.add(c.b, c.right, c.cut, c.strand, c.dir, c.sev, c.one, chromosome,
                  c.has_tail ? &c.tail : nullptr, c.cell, need_cells, c.places, salt);
            if (keep_umi) G.umi.push_back(c.umi), G.umi_len.push_back(c.len);
        }
        a = b;
    }
    F = std::move(G);
}

static void fragments(Pile& P, Fragments& F, int chromosome, int D, Count& C,
                      bool need_cells, bool use_umi, bool keep_umi = false) {
    std::sort(P.r.begin(), P.r.end(),
              [](const Read& a, const Read& b) { return std::tie(a.name, a.first) < std::tie(b.name, b.first); });
    auto blocks = [&](const Read& r) {
        return Blocks{{P.b.begin() + r.first, P.b.begin() + r.first + r.n},
                      {P.right.begin() + r.first, P.right.begin() + r.first + r.n}};
    };
    vector<UmiMeta> umeta;
    auto map_cb = [&](u32 local_cb) -> u32 {
        return local_cb;
    };
    for (size_t i = 0; i < P.r.size();) {
        size_t j = i;
        while (j < P.r.size() && P.r[j].name == P.r[i].name) ++j;
        const Read *p = &P.r[i], *q = &P.r[j - 1];
        const bool pair_ = j - i == 2, known = p->strand < 2 && q->strand < 2;
        auto add = [&](const Blocks& x, size_t c, const Read& r, int strand, bool several) {
            const u32 cid = need_cells ? map_cb(r.cb_idx) : 0u;
            const u64 cb_salt = (use_umi && cid && cid <= P.cb_pool.size()) ? Fragments::hash_bytes(P.cb_pool[cid - 1]) : 0ULL;
            F.add(x.b, x.right, c, strand, r.dir, several, r.one, chromosome,
                  r.tails ? &P.tails[r.tails - 1] : nullptr, cid, need_cells, r.places, cb_salt);
            if (use_umi) umeta.push_back({r.umi, cid, r.umi_len});
        };
        if (!pair_ || (known ? p->strand != q->strand : p->dir != q->dir)) {
            for (; i < j; ++i) {
                const Read& r = P.r[i];
                const Blocks x = blocks(r);
                add(x, x.b.size(), r, r.strand, r.several);
                int l = 0;
                for (auto& y : x.b) l += y.second - y.first;
                ++C.single, C.bases += l;
                if (r.one && x.b.size() == 1 && l <= SHORT) ++C.length[l];
            }
            continue;
        }
        i = j;
        ++C.pairs;
        Blocks a = blocks(*p), b = blocks(*q), m;
        if (b.b[0] < a.b[0]) std::swap(a, b);
        const int strand = std::min(p->strand, q->strand);
        const bool several = p->several || q->several;
        if (a.b.back().second <= b.b[0].first) {
            const int l = b.b[0].second - a.b[0].first;
            if (a.b.size() == 1 && b.b.size() == 1 && l < LONG) ++C.length[l];
            const size_t c = a.b.size();
            a.b.insert(a.b.end(), b.b.begin(), b.b.end());
            a.right.insert(a.right.end(), b.right.begin(), b.right.end());
            add(a, c, *p, strand, several);
        } else if (join(a, b, D, m)) {
            ++C.joined;
            if (m.b.size() == 1 && m.b[0].second - m.b[0].first < LONG) ++C.length[m.b[0].second - m.b[0].first];
            add(m, m.b.size(), *p, strand, several);
        } else {
            add(a, a.b.size(), *p, strand, several);
            add(b, b.b.size(), *p, strand, several);
        }
    }
    if (use_umi && !umeta.empty())
        dedup_umi_inplace(F, umeta, chromosome, need_cells, P.cb_pool, keep_umi);
    P = Pile();
    F.sort();
}
}  // namespace reading

// the numbers of the chromosomes of a file in the sample
static vector<int> chromosomes(const Bam& B, const string& path, Sample& S) {
    vector<int> number;
    for (size_t c = 0; c < B.chrom.size(); ++c) {
        const size_t k = std::find(S.chrom.begin(), S.chrom.end(), B.chrom[c]) - S.chrom.begin();
        if (k == S.chrom.size())
            S.chrom.push_back(B.chrom[c]), S.size.push_back(B.size[c]), S.F.push_back({});
        else if (S.size[k] != B.size[c])
            fail("chromosome " + B.chrom[c] + " has another length in " + path);
        number.push_back(k);
    }
    return number;
}
// One file. The reads of a library tell the strand of their transcript, by their direction, or do not: this is learned
// from the spliced ones, for pairs and for single reads.
static void read_file(const string& path, const Cfg& cf, Sample& S, reading::Count& all, bool multi_file = false) {
    using namespace reading;
    Bam B(path, cf.th);
    const int n = B.chrom.size();
    const vector<int> number = chromosomes(B, path, S);
    vector<Fragments> F(n);
    vector<Pile> P(n);
    vector<Count> C(cf.th);
    vector<Alignment> A;
    size_t records = 0, used = 0;
    double same[2] = {}, spliced[2] = {}, silent = 0;  // of pairs, and of single reads
    int done = 0;                                      // chromosomes below this one are complete
    vector<vector<string>> local_cbs(n);
    auto finish = [&](int to) {
        if (!cf.need_cells) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(cf.th)
            for (int c = done; c < to; ++c)
                fragments(P[c], F[c], B.size[c], cf.D, C[omp_get_thread_num()], false, false, false);
        } else {
            for (int c = done; c < to; ++c) local_cbs[c] = P[c].cb_pool;
#pragma omp parallel for schedule(dynamic, 1) num_threads(cf.th)
            for (int c = done; c < to; ++c)
                fragments(P[c], F[c], B.size[c], cf.D, C[omp_get_thread_num()], true, cf.use_umi, cf.use_umi && multi_file);
        }
        done = std::max(done, to);
    };
    while (true) {
        B.batch(A, S.G, number, cf.need_cells, cf.umi_tag.c_str(), cf.cb_tag.c_str());
        if (A.empty()) break;
        int last = done;
        for (auto& a : A) {
            ++records;
            if (a.flag & 0x904 || a.chrom < 0 || a.chrom >= n || a.blocks.empty()) continue;
            if (a.mapq == 0 && !a.has_nh) continue;  // ambiguous MAPQ=0 alignment without NH
            if (a.chrom < done) fail("the header says the BAM file is sorted by coordinate, but it is not", -8);
            ++used;
            last = a.chrom;
            Pile& p = P[a.chrom];
            const u8 strand = a.strand == '+' ? 0 : a.strand == '-' ? 1 : 2;
            const bool reverse = a.flag & 16, one = !(a.flag & 1), first = one || (a.flag & 64);
            const u8 dir = reverse == first;
            if (strand < 2)
                ++spliced[one], same[one] += strand == dir;
            else
                silent += a.blocks.size() > 1;
            if (a.whole) p.tails.push_back(a.tails);
            const u32 cb_id = cf.need_cells ? p.intern_cb(a.cb) : 0u;
            const u16 pl = (u16)std::min(std::max(1, a.places), 65535);
            p.r.push_back({a.name, (u32)p.b.size(), a.whole ? (u32)p.tails.size() : 0, (u16)a.blocks.size(), strand,
                           dir, (u8)(pl > 1), one, pl, a.umi, cb_id, a.umi_len});
            p.b.insert(p.b.end(), a.blocks.begin(), a.blocks.end());
            p.right.insert(p.right.end(), a.right.begin(), a.right.end());
        }
        if (B.sorted) finish(last);
    }
    finish(n);
    for (auto& c : C) all.add(c);
    int library[2];  // 1: the read, or the first of a pair, has the direction of the transcript, -1: the opposite one
    if (cf.stranded == 1) {
        library[0] = library[1] = 1;
    } else if (cf.stranded == 2) {
        library[0] = library[1] = -1;
    } else if (cf.stranded == 3) {
        library[0] = library[1] = 0;
    } else {
        for (int k : {0, 1}) {
            const double share = spliced[k] > 0 ? same[k] / spliced[k] : 0.5;
            library[k] = share > 0.9 ? 1 : share < 0.1 ? -1 : 0;
            if (spliced[k] > 0)
                LOG("%.0f spliced %s, %.1f%% in the direction of the transcript", spliced[k],
                    k ? "single reads" : "reads of pairs", 100 * share);
        }
    }
    const bool no_strand_fallback =
        S.G.empty() && silent > spliced[0] + spliced[1] && cf.stranded != 1 && cf.stranded != 2;
    if (no_strand_fallback) {
        S.unstranded_no_ref = true;
    } else if (silent > spliced[0] + spliced[1]) {
        LOG("%.0f of %.0f spliced alignments have no strand: neither a tag (XS or ts) nor the usual splice sites",
            silent, silent + spliced[0] + spliced[1]);
    }
    LOG("%zu alignments, %zu used", records, used);
    if (cf.need_cells) {
        std::unordered_map<string, u32> gmap;
        for (size_t i = 0; i < S.cell_names.size(); ++i) gmap[S.cell_names[i]] = (u32)i + 1;
        vector<string> added;
        for (int c = 0; c < n; ++c)
            for (const auto& cb : local_cbs[c])
                if (gmap.emplace(cb, 0u).second) added.push_back(cb);
        if (!added.empty()) {
            const vector<string> old_names = S.cell_names;
            S.cell_names.insert(S.cell_names.end(), added.begin(), added.end());
            std::sort(S.cell_names.begin(), S.cell_names.end());
            gmap.clear();
            for (size_t i = 0; i < S.cell_names.size(); ++i) gmap[S.cell_names[i]] = (u32)i + 1;
            if (!old_names.empty()) {
                vector<u32> old_remap(old_names.size() + 1, 0);
                for (size_t i = 0; i < old_names.size(); ++i) old_remap[i + 1] = gmap[old_names[i]];
                for (auto& sf : S.F)
                    for (u32& cid : sf.cell) cid = (cid < old_remap.size()) ? old_remap[cid] : 0u;
            }
        }
        for (int c = 0; c < n; ++c) {
            if (F[c].cell.empty()) continue;
            vector<u32> remap(local_cbs[c].size() + 1, 0);
            for (size_t i = 0; i < local_cbs[c].size(); ++i) remap[i + 1] = gmap[local_cbs[c][i]];
            for (u32& cid : F[c].cell) cid = (cid < remap.size()) ? remap[cid] : 0u;
        }
    }
    double whole = 0, whole_bases = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(cf.th) reduction(+ : whole, whole_bases)
    for (int c = 0; c < n; ++c) {
        for (size_t i = 0; i < F[c].size(); ++i) {
            u8& x = F[c].info[i];
            const int l = library[F[c].single(i)];
            if (l && (x & 3) == 2)
                x = (x & ~3) | ((x >> 2 & 1) ^ (l < 0));
            else if (no_strand_fallback && (x & 3) == 2)
                x = (x & ~3);
            int bases = 0;
            for (u32 b = F[c].first[i]; b < F[c].first[i + 1]; ++b) bases += F[c].block[b].second - F[c].block[b].first;
            if (bases <= SHORT) x &= 127;
            if (x & 128) ++whole, whole_bases += bases;
        }
        Fragments& G = S.F[number[c]];
        if (!G.size()) {
            G = std::move(F[c]);
            continue;
        }
        for (auto& x : F[c].at)
            if (x) x += G.tails.size();
        for (size_t i = 0; i < F[c].size(); ++i) G.take(F[c], i, F[c].first[i], F[c].first[i + 1]);
        G.tails.insert(G.tails.end(), F[c].tails.begin(), F[c].tails.end());
        G.sort();
        F[c] = Fragments();
    }
    all.whole += whole, all.whole_bases += whole_bases;
}

static Sample read_sample(const vector<string>& paths, const string& genome, const Cfg& cf) {
    using namespace reading;
    Sample S;
    Count C;
    for (auto& p : paths) chromosomes(Bam(p, cf.th), p, S);
    if (!genome.empty()) {
        S.G.open(genome, S.chrom, cf.th);
        for (size_t c = 0; c < S.chrom.size(); ++c)
            if (S.G.size(c) && S.G.size(c) != S.size[c])
                fail("chromosome " + S.chrom[c] + " has another length in the genome");
    }
    const bool multi_file = paths.size() > 1;
    for (auto& p : paths) read_file(p, cf, S, C, multi_file);
    if (multi_file && cf.use_umi) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(cf.th)
        for (int c = 0; c < (int)S.F.size(); ++c) {
            if (S.F[c].umi.empty()) continue;
            vector<UmiMeta> um(S.F[c].size());
            for (size_t i = 0; i < S.F[c].size(); ++i)
                um[i] = {S.F[c].umi[i], i < S.F[c].cell.size() ? S.F[c].cell[i] : 0u, S.F[c].umi_len[i]};
            dedup_umi_inplace(S.F[c], um, S.size[c], cf.need_cells, S.cell_names, false);
            S.F[c].sort();
        }
    }
    const auto& l = C.length;
    const double shown = std::accumulate(l.begin(), l.end(), 0.0);
    if (shown > 0) {
        double s = 0, w = 0;
        for (int i = 0; i <= LONG; ++i) s += l[i] * i;
        S.fragment = s / shown;
        for (int i = 0; i <= LONG && w <= 0.995 * shown; ++i) w += l[i], S.longest = i;
    }
    if (C.pairs + C.single) S.length = (C.pairs * S.fragment + C.bases) / (C.pairs + C.single);
    if (shown == 0 && C.single > 0 && C.pairs == 0) S.fragment = std::min(S.length, (double)SHORT);
    if (C.whole) S.whole = C.whole_bases / C.whole;
    S.places_.assign(LONG + 1, 0);
    double shorter = 0, sum = 0;
    for (int i = 0; i <= LONG; ++i) {
        shorter = shown > 0 ? shorter + l[i] / shown : i >= S.fragment;
        sum += shorter;
        S.places_[i] = shorter > 0 ? sum / shorter : 1;
    }
    S.wholes = C.whole ? C.whole / std::max(1.0, (double)C.pairs + C.single - C.whole) * S.places(S.whole) : 0;
    size_t f = 0;
    for (auto& x : S.F) f += x.size();
    LOG("%zu molecules, %zu pairs of which %zu overlap; mean length %.0f", f, C.pairs, C.joined, S.length);
    return S;
}

static void load_guide_gtf(const string& path, Sample& S) {
    if (path.empty()) return;
    FILE* f = fopen(path.c_str(), "r");
    if (!f) fail("cannot open " + path, -2);
    std::unordered_map<string, int> cmap;
    for (size_t c = 0; c < S.chrom.size(); ++c) cmap[S.chrom[c]] = (int)c;
    const size_t n = S.chrom.size();
    S.guide.assign(2 * n, {});
    struct TxKey {
        int c, s;
        string tid;
        bool operator<(const TxKey& o) const { return std::tie(c, s, tid) < std::tie(o.c, o.s, o.tid); }
    };
    std::map<TxKey, vector<Block>> tx_ex;
    vector<char> line(1 << 16);
    while (fgets(line.data(), (int)line.size(), f)) {
        const char* p = line.data();
        if (*p == '#' || *p == '\n' || *p == '\0') continue;
        // Parse 9 tab-separated GTF fields
        const char* flds[9];
        int lens[9];
        int nf = 0;
        while (nf < 9) {
            flds[nf] = p;
            const char* q = p;
            while (*q && *q != '\t' && *q != '\n' && *q != '\r') ++q;
            lens[nf] = (int)(q - p);
            ++nf;
            if (*q != '\t') break;
            p = q + 1;
        }
        if (nf < 9 || lens[2] != 4 || memcmp(flds[2], "exon", 4) != 0) continue;
        auto it = cmap.find(string(flds[0], lens[0]));
        if (it == cmap.end()) continue;
        const char stc = lens[6] > 0 ? flds[6][0] : '.';
        if (stc != '+' && stc != '-') continue;
        const int s = stc == '-' ? 1 : 0;
        const int a = atoi(flds[3]) - 1, b = atoi(flds[4]);
        if (a < 0 || b <= a) continue;
        const string attr(flds[8], lens[8]);
        const size_t tp = attr.find("transcript_id \"");
        if (tp == string::npos) continue;
        const size_t t0 = tp + 15;
        const size_t t1 = attr.find('"', t0);
        if (t1 == string::npos) continue;
        tx_ex[{it->second, s, attr.substr(t0, t1 - t0)}].push_back({a, b});
    }
    fclose(f);
    for (auto& [k, ex] : tx_ex) {
        if (ex.size() < 2) continue;
        std::sort(ex.begin(), ex.end());
        const int t = 2 * k.c + k.s;
        for (size_t i = 0; i + 1 < ex.size(); ++i) {
            if (ex[i + 1].first > ex[i].second)
                S.guide[t].push_back({ex[i].second, ex[i + 1].first});
        }
    }
    for (auto& g : S.guide) {
        std::sort(g.begin(), g.end());
        g.erase(std::unique(g.begin(), g.end()), g.end());
    }
}

}  // namespace weft::rg
