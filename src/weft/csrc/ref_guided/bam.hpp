// Reads a BAM file: BGZF blocks are inflated in parallel, records are handed on in file order.
#pragma once
#include "genome.hpp"

namespace weft::rg {

static constexpr int SHORT = 300;  // bases: a longer read comes from an instrument that reads whole molecules
// The bases at the left and at the right end of a long read, outwards: the last that were aligned, and those beyond
struct Tails {
    static constexpr int IN = 16, OUT = 48;
    // An exon at the end of a read is one if it has so many right bases, less two for every wrong one; by chance in
    // less than 1%. Those of a poly(A) tail do not count: they fit wherever the genome has a few A in a row
    static constexpr int ENOUGH = 5;
    static int right(int side, int base) {
        return base != (side ? 0 : 3);
    }  // what a right base counts: A, or T at the left end
    u64 word[2][2] = {};
    u8 beyond[2] = {};
    int base(int side, int k) const { return word[side][k >> 5] >> 2 * (k & 31) & 3; }
    int size(int side) const { return IN + beyond[side]; }
};
static inline bool encode_umi_2bit(const char* s, u64& bits, u8& len) {
    bits = 0;
    int n = 0;
    for (; *s; ++s) {
        const char c = *s;
        if (c == '-') continue;
        u64 b = 4;
        if (c == 'A' || c == 'a') b = 0;
        else if (c == 'C' || c == 'c') b = 1;
        else if (c == 'G' || c == 'g') b = 2;
        else if (c == 'T' || c == 't') b = 3;
        else return false;
        if (n >= 32) return false;
        bits = (bits << 2) | b;
        ++n;
    }
    if (!n) return false;
    len = (u8)n;
    return true;
}
struct Alignment {
    u64 name = 0;
    int chrom = -1;
    u16 flag = 0;
    char strand = '.';     // of the transcript, from its splice sites; as the aligner says or the genome
    int places = 1;        // reported places of the read (NH)
    u8 mapq = 255;         // BAM MAPQ
    bool has_nh = false;   // whether NH tag was present
    vector<Block> blocks;  // aligned stretches between introns
    vector<u8> right;      // for each of these: right bases in a row beside the intron after it, see Bam
    bool whole = false;    // a long read
    Tails tails;
    string cb;             // optional cell barcode (only when need_cells)
    u64 umi = 0;           // optional 2-bit UMI (only when need_cells)
    u8 umi_len = 0;        // 0 if absent or invalid (e.g. contains 'N')
};

class Bam {
  public:
    // At a wrong place the first bases beside an intron differ from the genome. Counted are the right ones in a row, on
    // the side that has fewer, up to RIGHT: so many are right by chance in one place of a million
    static constexpr int RIGHT = 10, UNTOLD = 255;
    vector<string> chrom;
    vector<int> size;     // of the chromosomes
    bool sorted = false;  // by coordinate, says the header
    Bam(const string& path, int threads) : th(threads) {
        f = fopen(path.c_str(), "rb");
        if (!f) fail("cannot open " + path, -2);
        u8 hdr[12];
        const size_t got = fread(hdr, 1, sizeof(hdr), f);
        if (got < 12 || hdr[0] != 31 || hdr[1] != 139) fail("not a BAM file: " + path, -4);
        bool is_bgzf = false;
        if (hdr[3] & 4) {
            const int extra = hdr[10] | (hdr[11] << 8);
            vector<u8> ex(extra);
            if (extra > 0 && fread(ex.data(), 1, extra, f) == (size_t)extra) {
                for (int q = 0; q + 4 <= extra;) {
                    const int slen = ex[q + 2] | (ex[q + 3] << 8);
                    if (q + 4 + slen > extra) break;
                    if (ex[q] == 'B' && ex[q + 1] == 'C' && slen == 2) is_bgzf = true;
                    q += 4 + slen;
                }
            }
        }
        if (is_bgzf) {
            fseek(f, 0, SEEK_SET);
            setvbuf(f, nullptr, _IOFBF, 1 << 22);
        } else {
            fclose(f);
            f = nullptr;
            gz = gzopen(path.c_str(), "rb");
            if (!gz) fail("cannot open " + path, -2);
            gzbuffer(gz, 1 << 20);
        }
        if (!need(12) || memcmp(&out[at], "BAM\1", 4)) fail("not a BAM file: " + path, -4);
        const int text = i32(at + 4);
        if (text < 0 || !need(12 + (size_t)text)) fail("broken BAM header", -4);
        const string head((char*)&out[at + 8], text);
        sorted = head.find("SO:coordinate") != string::npos;
        const int n = i32(at + 8 + text);
        if (n < 0) fail("broken BAM header", -4);
        at += 12 + (size_t)text;
        for (int i = 0; i < n; ++i) {
            if (!need(4)) fail("broken BAM header", -4);
            const int l = i32(at);
            if (l < 1 || !need(8 + (size_t)l)) fail("broken BAM header", -4);
            chrom.push_back(string((char*)&out[at + 4], l - 1));
            size.push_back(i32(at + 4 + l));
            at += 8 + (size_t)l;
        }
    }
    ~Bam() {
        if (f) fclose(f);
        if (gz) gzclose(gz);
    }
    Bam(const Bam&) = delete;
    Bam& operator=(const Bam&) = delete;
    // all complete records that are in memory; empty at the end of the file
    void batch(vector<Alignment>& A, const Genome& G, const vector<int>& number,
               bool need_cells = false, const char* umi_tag = "UB", const char* cb_tag = "CB") {
        A.clear();
        vector<size_t> o;
        while (true) {
            size_t p = at;
            while (p + 4 <= out.size()) {
                const int size = i32(p);
                if (size < 32) fail("broken BAM record", -4);
                if (p + 4 + size > out.size()) break;
                o.push_back(p + 4);
                p += 4 + (size_t)size;
            }
            if (!o.empty()) {
                A.resize(o.size());
#pragma omp parallel for schedule(static) num_threads(th)
                for (size_t i = 0; i < o.size(); ++i)
                    parse(o[i], i32(o[i] - 4), G, number, need_cells, umi_tag, cb_tag, A[i]);
                at = p;
                return;
            }
            if (!more()) {
                if (at < out.size()) fail("the BAM file ends within a record");
                return;
            }
        }
    }

  private:
    FILE* f = nullptr;
    gzFile gz = nullptr;
    int th;
    vector<u8> raw, out;  // compressed bytes not used yet, inflated bytes from position at on
    size_t at = 0;
    bool eof = false;
    int i32(size_t p) const {
        int v;
        memcpy(&v, &out[p], 4);
        return v;
    }
    bool more() {
        if (gz) {
            if (eof) return false;
            out.erase(out.begin(), out.begin() + at);
            at = 0;
            const size_t base = out.size(), want = 1 << 22;
            out.resize(base + want);
            const int r = gzread(gz, &out[base], (unsigned)want);
            if (r < 0) fail("broken gzip BAM data", -4);
            out.resize(base + (size_t)r);
            if (r == 0) {
                int errnum = 0;
                gzerror(gz, &errnum);
                if (errnum != Z_OK && errnum != Z_STREAM_END) fail("broken gzip BAM data", -4);
                eof = true;
                return false;
            }
            return true;
        }
        if (eof && raw.empty()) return false;
        const size_t want = (size_t)th << 21, have = raw.size();
        raw.resize(have + want);
        const size_t r = fread(&raw[have], 1, want, f);
        raw.resize(have + r);
        if (r < want) eof = true;
        if (raw.empty()) return false;
        struct Bgzf {
            size_t in;
            int size;
            size_t out;
            u32 full;
            u32 crc;
        };
        vector<Bgzf> v;
        size_t p = 0, total = 0;
        while (p + 18 <= raw.size()) {
            if (raw[p] != 31 || raw[p + 1] != 139 || !(raw[p + 3] & 4)) fail("broken BGZF block", -4);
            const int extra = raw[p + 10] | raw[p + 11] << 8;
            int size = -1;
            if (p + 12 + (size_t)extra > raw.size()) break;
            const size_t ex_end = p + 12 + (size_t)extra;
            for (size_t q = p + 12; q + 4 <= ex_end;) {
                const int slen = raw[q + 2] | raw[q + 3] << 8;
                if (q + 4 + (size_t)slen > ex_end) fail("broken BGZF block", -4);
                if (raw[q] == 'B' && raw[q + 1] == 'C' && slen == 2) size = raw[q + 4] | raw[q + 5] << 8;
                q += 4 + (size_t)slen;
            }
            if (size < extra + 19) fail("broken BGZF block", -4);
            if (p + size + 1 > raw.size()) break;
            u32 crc, full;
            memcpy(&crc, &raw[p + size + 1 - 8], 4);
            memcpy(&full, &raw[p + size + 1 - 4], 4);
            v.push_back({p + 12 + extra, size + 1 - 12 - extra - 8, total, full, crc});
            total += full;
            p += size + 1;
        }
        if (v.empty() && eof) fail("the BAM file ends within a block", -4);
        out.erase(out.begin(), out.begin() + at);
        at = 0;
        const size_t base = out.size();
        out.resize(base + total);
        bool bad = false;
#pragma omp parallel for schedule(dynamic, 16) num_threads(th) reduction(|| : bad)
        for (size_t i = 0; i < v.size(); ++i) {
            if (!v[i].full) {
                if (v[i].crc != 0) bad = true;
                continue;
            }
            z_stream z{};
            inflateInit2(&z, -15);
            z.next_in = &raw[v[i].in];
            z.avail_in = v[i].size;
            z.next_out = &out[base + v[i].out];
            z.avail_out = v[i].full;
            if (inflate(&z, Z_FINISH) != Z_STREAM_END || z.avail_out != 0) bad = true;
            inflateEnd(&z);
            if (!bad && (u32)crc32(0L, &out[base + v[i].out], v[i].full) != v[i].crc) bad = true;
        }
        if (bad) fail("broken BGZF data", -4);
        raw.erase(raw.begin(), raw.begin() + p);
        return true;
    }
    bool need(size_t n) {
        while (out.size() - at < n)
            if (!more()) return false;
        return true;
    }
    // the right bases in a row on one side of an intron, operation i of the alignment, from genome position x and read
    // position y on
    static int right(const Genome& G, int chrom, const u8* cigar, int n, const u8* seq, int bases, int i, int step,
                     int x, int y) {
        int k = 0;
        for (i += step; i >= 0 && i < n && k < RIGHT; i += step) {
            u32 v;
            memcpy(&v, cigar + 4 * (size_t)i, 4);
            const int l = v >> 4, op = v & 15;
            if (op == 3) {  // a short exon: on to the next one
                x += step * l;
                continue;
            }
            if (op != 0 && op != 7 && op != 8) break;
            for (int z = 0; z < l && k < RIGHT; ++z, ++k) {
                const int g = step > 0 ? x + z : x - 1 - z, r = step > 0 ? y + z : y - 1 - z;
                if (r < 0 || r >= bases) return k;
                if ((seq[r >> 1] >> (r & 1 ? 0 : 4) & 15) != 1 << G.base(chrom, g)) return k;
            }
            x += step * l, y += step * l;
        }
        return k;
    }
    // Do the bases of the last exon show it? Operations i to last of the alignment, from genome position x and read
    // position y on
    static bool shown(const Genome& G, int chrom, const u8* cigar, const u8* seq, int bases, int i, int last, int step,
                      int x, int y) {
        int score = 0;
        for (; step > 0 ? i <= last : i >= last; i += step) {
            u32 v;
            memcpy(&v, cigar + 4 * (size_t)i, 4);
            const int l = v >> 4, op = v & 15;
            if (op == 1) {
                score -= 2 * l, y += step * l;
            } else if (op == 2) {
                score -= 2 * l, x += step * l;
            } else if (op == 0 || op == 7 || op == 8) {
                for (int z = 0; z < l; ++z, x += step, y += step) {
                    const int g = G.base(chrom, step > 0 ? x : x - 1), r = step > 0 ? y : y - 1;
                    if (r < 0 || r >= bases) return false;
                    score += (seq[r >> 1] >> (r & 1 ? 0 : 4) & 15) == 1 << g ? Tails::right(step > 0, g) : -2;
                    if (score >= Tails::ENOUGH) return true;
                }
            }
        }
        return false;
    }
    // the strand on which the introns of an alignment have the usual bases at their ends
    static char strand(const Genome& G, int chrom, const vector<Block>& b) {
        auto two = [&](int x) {
            return string{"ACGTN"[G.base(chrom, x)], "ACGTN"[G.base(chrom, x + 1)]};
        };
        int more = 0;  // introns that have them on the forward strand, less those that have them on the other
        for (size_t i = 0; i + 1 < b.size(); ++i) {
            if (b[i + 1].first < b[i].second + 4) continue;
            const string l = two(b[i].second), r = two(b[i + 1].first - 2);
            more += ((l == "GT" || l == "GC") && r == "AG") || (l == "AT" && r == "AC");
            more -= (l == "CT" && (r == "AC" || r == "GC")) || (l == "GT" && r == "AT");
        }
        return more > 0 ? '+' : more < 0 ? '-' : '.';
    }
    void parse(size_t p, int size, const Genome& G, const vector<int>& number,
               bool need_cells, const char* umi_tag, const char* cb_tag, Alignment& a) const {
        const size_t e = p + (size_t)size;
        a.chrom = i32(p);
        a.mapq = out[p + 9];
        const int name = out[p + 8], ops = out[p + 12] | out[p + 13] << 8, bases = i32(p + 16);
        a.flag = out[p + 14] | out[p + 15] << 8;
        if (name < 1 || bases < 0 || a.chrom >= (int)chrom.size()) {
            a.chrom = -1;
            return;
        }
        size_t q = p + 32;
        const size_t body = (size_t)name + 4 * (size_t)ops + ((size_t)bases + 1) / 2 + (size_t)bases;
        if (q + body > e) {
            a.chrom = -1;
            return;
        }
        u64 h = 1469598103934665603ULL;
        for (int i = 0; i + 1 < name; ++i) h = (h ^ out[q + i]) * 1099511628211ULL;
        a.name = mix(h);
        q += (size_t)name;
        const u8 *cigar = &out[q], *seq = cigar + 4 * (size_t)ops;
        int n = ops;
        size_t t = q + 4 * (size_t)ops + ((size_t)bases + 1) / 2 + (size_t)bases;
        while (t + 3 <= e) {
            const char k0 = out[t], k1 = out[t + 1], ty = out[t + 2];
            t += 3;
            auto parse_int = [&](int& val) -> bool {
                if (ty == 'c' || ty == 'C') {
                    if (t + 1 > e) return false;
                    val = ty == 'c' ? (int)(int8_t)out[t] : (int)out[t];
                    return true;
                }
                if (ty == 's' || ty == 'S') {
                    if (t + 2 > e) return false;
                    val = ty == 's' ? (int)(int16_t)(out[t] | out[t + 1] << 8) : (int)(out[t] | out[t + 1] << 8);
                    return true;
                }
                if (ty == 'i' || ty == 'I') {
                    if (t + 4 > e) return false;
                    val = i32(t);
                    return true;
                }
                return false;
            };
            if (ty == 'A' || ty == 'c' || ty == 'C') {
                if (t + 1 > e) break;
                int v = 1;
                if (k0 == 'N' && k1 == 'H' && parse_int(v)) a.has_nh = true, a.places = std::max(1, v);
                if (ty == 'A' && k0 == 'X' && k1 == 'S' && (out[t] == '+' || out[t] == '-')) a.strand = out[t];
                if (ty == 'A' && k0 == 't' && k1 == 's' && (out[t] == '+' || out[t] == '-'))
                    a.strand = (out[t] == '+') == !(a.flag & 16) ? '+' : '-';
                t += 1;
            } else if (ty == 's' || ty == 'S') {
                if (t + 2 > e) break;
                int v = 1;
                if (k0 == 'N' && k1 == 'H' && parse_int(v)) a.has_nh = true, a.places = std::max(1, v);
                t += 2;
            } else if (ty == 'i' || ty == 'I' || ty == 'f') {
                if (t + 4 > e) break;
                int v = 1;
                if (ty != 'f' && k0 == 'N' && k1 == 'H' && parse_int(v)) a.has_nh = true, a.places = std::max(1, v);
                t += 4;
            } else if (ty == 'Z' || ty == 'H') {
                const size_t z0 = t;
                while (t < e && out[t]) ++t;
                if (t >= e) break;  // missing NUL terminator
                if (ty == 'Z' && t > z0) {
                    const char c0 = (char)out[z0];
                    if (k0 == 'X' && k1 == 'S' && (c0 == '+' || c0 == '-')) a.strand = c0;
                    if (k0 == 't' && k1 == 's' && (c0 == '+' || c0 == '-'))
                        a.strand = (c0 == '+') == !(a.flag & 16) ? '+' : '-';
                    if (need_cells) {
                        const char* zs = (const char*)&out[z0];
                        if (cb_tag && cb_tag[0] && cb_tag[1] && k0 == cb_tag[0] && k1 == cb_tag[1]) {
                            a.cb.assign(zs, t - z0);
                        } else if (umi_tag && umi_tag[0] && umi_tag[1] && k0 == umi_tag[0] && k1 == umi_tag[1]) {
                            u64 ub = 0;
                            u8 ul = 0;
                            if (encode_umi_2bit(zs, ub, ul)) a.umi = ub, a.umi_len = ul;
                        }
                    }
                }
                ++t;
            } else if (ty == 'B') {
                if (t + 5 > e) break;
                const char s = out[t];
                const size_t esz = (s == 'c' || s == 'C') ? 1 : (s == 's' || s == 'S') ? 2 : (s == 'i' || s == 'I' || s == 'f') ? 4 : 0;
                const int m = i32(t + 1);
                if (!esz || m < 0 || (size_t)m > (e - (t + 5)) / esz) break;
                if (k0 == 'C' && k1 == 'G' && (s == 'I' || s == 'i')) cigar = &out[t + 5], n = m;
                t += 5 + (size_t)m * esz;
            } else {
                break;
            }
        }
        const i64 x0 = i32(p + 4);
        if (x0 < 0) {
            a.chrom = -1;
            return;
        }
        {
            i64 x64 = x0, y64 = 0;
            for (int i = 0; i < n; ++i) {
                u32 v;
                memcpy(&v, cigar + 4 * (size_t)i, 4);
                const i64 l = v >> 4;
                const int op = v & 15;
                if (op == 0 || op == 2 || op == 3 || op == 7 || op == 8) x64 += l;
                if (op == 0 || op == 1 || op == 4 || op == 7 || op == 8) y64 += l;
                if (x64 > INT32_MAX || y64 > INT32_MAX) {
                    a.chrom = -1;
                    return;
                }
            }
            if (bases > 0 && y64 != bases) {
                a.chrom = -1;
                return;
            }
        }
        int x = (int)x0, from = x, y = 0;
        const int c = (a.chrom < 0 || a.chrom >= (int)number.size()) ? -1 : number[a.chrom];
        const bool told = c >= 0 && !G.empty() && G.size(c) && bases;
        for (int i = 0; i < n; ++i) {
            u32 v;
            memcpy(&v, cigar + 4 * (size_t)i, 4);
            const int l = v >> 4, op = v & 15;
            if (op == 3) {
                if (x > from) {
                    a.blocks.push_back({from, x});
                    a.right.push_back(!told ? UNTOLD
                                            : std::min(right(G, c, cigar, n, seq, bases, i, -1, x, y),
                                                       right(G, c, cigar, n, seq, bases, i, 1, x + l, y)));
                }
                x += l;
                from = x;
            }
            if (op == 0 || op == 2 || op == 7 || op == 8) x += l;
            if (op == 0 || op == 1 || op == 4 || op == 7 || op == 8) y += l;
        }
        if (x > from) a.blocks.push_back({from, x});
        a.right.resize(a.blocks.size(), UNTOLD);
        if (told && a.strand != '+' && a.strand != '-') a.strand = strand(G, c, a.blocks);
        int aligned = 0;
        for (auto& z : a.blocks) aligned += z.second - z.first;
        a.whole = !(a.flag & 1) && aligned > SHORT;
        if (!a.whole || bases < Tails::IN) return;
        auto op = [&](int i) {
            u32 v;
            memcpy(&v, cigar + 4 * (size_t)i, 4);
            return v;
        };
        int begin = 0, end = 0, outer_i[2] = {0, n - 1};
        for (int s : {0, 1}) {
            const int step = s ? 1 : -1;
            int& i = outer_i[s];
            while (i >= 0 && i < n && !((0x181 >> (op(i) & 15)) & 1)) {
                if ((0x12 >> (op(i) & 15)) & 1) (s ? end : begin) += (int)(op(i) >> 4);
                i -= step;
            }
        }
        if (told && a.blocks.size() > 1) {  // the end of a read is no exon if its bases do not show it
            size_t none[2] = {0, 0}, m = a.blocks.size();
            for (int s : {0, 1}) {
                const int step = s ? 1 : -1;
                int i = outer_i[s];
                for (; i >= 0 && i < n && none[s] + 1 < m; ++none[s]) {
                    int j = i, r = 0;  // the intron beside the last exon, and the bases of this
                    for (; j >= 0 && j < n && (op(j) & 15) != 3; j -= step)
                        if (0x183 >> (op(j) & 15) & 1) r += op(j) >> 4;  // aligned or inserted
                    if (j < 0 || j >= n) break;
                    const Block& bx = a.blocks[s ? m - 1 - none[s] : none[s]];
                    if (shown(G, c, cigar, seq, bases, j + step, i, step, s ? bx.first : bx.second,
                              s ? bases - end - r : begin + r))
                        break;
                    (s ? end : begin) += r;
                    for (i = j; i >= 0 && i < n && (op(i) & 15) == 3;) i -= step;
                }
            }
            auto keep = [&](auto& v) {
                v.erase(v.end() - none[1], v.end()), v.erase(v.begin(), v.begin() + none[0]);
            };
            if (none[0] + none[1] >= m) return a.blocks.clear();
            keep(a.blocks), keep(a.right), a.right.back() = UNTOLD;
            if (a.blocks.size() == 1) a.strand = '.';
        }
        static const u8 code[16] = {0, 0, 1, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0};
        for (int s : {0, 1}) {
            const int far = std::min(s ? end : begin, Tails::OUT),
                      first = s ? bases - end - Tails::IN : begin + Tails::IN - 1;
            a.tails.beyond[s] = far;
            for (int k = 0; k < Tails::IN + far; ++k) {
                const int z = s ? first + k : first - k;
                if (z < 0 || z >= bases) continue;
                a.tails.word[s][k >> 5] |= (u64)code[seq[z >> 1] >> (z & 1 ? 0 : 4) & 15] << 2 * (k & 31);
            }
        }
    }
};

}  // namespace weft::rg
