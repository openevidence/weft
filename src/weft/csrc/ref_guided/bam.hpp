// Reads a BAM file: some BGZF blocks at a time are inflated in parallel, and the records that they hold stay in memory
// until more are asked for.
#pragma once
#include <fcntl.h>
#include <unistd.h>
#include "base.hpp"

namespace weft::rg {

class Bytes {  // a row of bytes that are written before they are read
    std::unique_ptr<u8[]> b;
    size_t room = 0, n = 0;

  public:
    size_t size() const { return n; }
    u8& operator[](size_t i) { return b[i]; }
    const u8& operator[](size_t i) const { return b[i]; }
    void replace(size_t used, size_t more) {  // the first ones by others at the end
        const size_t left = n - used;
        if (left + more > room) {
            room = left + more + (left + more) / 8;
            std::unique_ptr<u8[]> o(new u8[room]);
            if (left) memcpy(o.get(), &b[used], left);
            b.swap(o);
        } else if (left && used) {
            memmove(&b[0], &b[used], left);
        }
        n = left + more;
    }
    void shorten(size_t to) { n = to; }
};

class Bam {
  public:
    vector<string> chrom;
    vector<int> size;           // of the chromosomes
    bool sorted = false;        // by coordinate, says the header
    vector<const u8*> record;   // the present ones, each after its size
    Bam(const string& path, int threads) : th(threads) {
        f.number = ::open(path.c_str(), O_RDONLY);
        if (f.number < 0) fail("cannot open " + path, CANNOT_OPEN);
        if (!in_blocks()) {
            const int d = dup(f.number);
            if (d < 0) fail("cannot open " + path, CANNOT_OPEN);
            gz.reset(gzdopen(d, "rb"));
            if (!gz) {
                close(d);
                fail("not a BAM file: " + path);
            }
            if (gzdirect(gz.get())) fail("not a BAM file: " + path);
        }
        if (!need(12) || memcmp(&out[at], "BAM\1", 4)) fail("not a BAM file: " + path);
        const int text = i32(&out[at + 4]);
        if (text < 0 || !need(12 + (size_t)text)) fail("broken BAM header");
        const string head((char*)&out[at + 8], text);
        sorted = head.find("SO:coordinate") != string::npos;
        const int n = i32(&out[at + 8 + text]);
        if (n < 0) fail("broken BAM header");
        at += 12 + (size_t)text;
        for (int i = 0; i < n; ++i) {
            if (!need(4)) fail("broken BAM header");
            const int l = i32(&out[at]);
            if (l < 1 || !need(8 + (size_t)l)) fail("broken BAM header");
            chrom.push_back(string((char*)&out[at + 4], l - 1));
            size.push_back(i32(&out[at + 4 + l]));
            at += 8 + (size_t)l;
        }
    }
    static int i32(const u8* p) {
        int v;
        memcpy(&v, p, 4);
        return v;
    }
    // the next complete records; are there any?
    bool next() {
        record.clear();
        while (true) {
            for (auto& x : piece) {
                if (at == x.from) {  // most often a record begins where a block does: its thread has found them all
                    for (u32 k : x.begin) record.push_back(&out[x.from + k + 4]);
                    at = x.next;
                } else {
                    while (at < x.end && complete(at)) record.push_back(&out[at + 4]), at += 4 + (size_t)i32(&out[at]);
                }
                if (at < x.end) break;
            }
            piece.clear();
            while (complete(at)) record.push_back(&out[at + 4]), at += 4 + (size_t)i32(&out[at]);
            if (!record.empty()) return true;
            if (more()) continue;
            if (at < out.size()) fail("the BAM file ends within a record");
            return false;
        }
    }

  private:
    // the records that begin in an inflated block, if one begins where it does
    struct Piece {
        size_t from = 0, end = 0, next = 0;  // of the block; and where the first one after them begins
        vector<u32> begin;
    };
    vector<Piece> piece;
    bool complete(size_t p) const {
        if (p + 4 > out.size()) return false;
        const int size = i32(&out[p]);
        if (size < 32) fail("broken BAM record");
        return p + 4 + size <= out.size();
    }
    struct File {
        int number = -1;
        ~File() {
            if (number >= 0) close(number);
        }
    } f;
    struct Close {
        void operator()(gzFile f) const { gzclose(f); }
    };
    std::unique_ptr<gzFile_s, Close> gz;  // only for a file that is compressed as a whole, not in blocks
    int th;
    i64 place = 0;   // in the file
    Bytes raw, out;  // compressed bytes from position used on, inflated ones from position at on
    size_t used = 0, at = 0;
    bool eof = false;
    // The size of the BGZF block that begins here, or 0 if it does not say so; extra: the bytes before its data
    static int block(const u8* p, int extra) {
        int size = 0;
        for (int q = 12; q + 4 <= 12 + extra;) {
            const int n = p[q + 2] | p[q + 3] << 8;
            if (q + 4 + n > 12 + extra) return 0;
            if (p[q] == 'B' && p[q + 1] == 'C' && n == 2) size = (p[q + 4] | p[q + 5] << 8) + 1;
            q += 4 + n;
        }
        return size >= extra + 20 ? size : 0;
    }
    bool in_blocks() const {
        vector<u8> p(12 + 65535);
        ssize_t n;
        do {
            n = pread(f.number, p.data(), p.size(), 0);
        } while (n < 0 && errno == EINTR);
        if (n < 12 || p[0] != 31 || p[1] != 139 || !(p[3] & 4)) return false;
        const int extra = p[10] | p[11] << 8;
        return n >= 12 + extra && block(p.data(), extra);
    }
    size_t read(u8* to, size_t n) {  // the next bytes of the file, as many as there are
        size_t all = 0;
        bool bad = false;
#pragma omp parallel for schedule(static, 1) num_threads(th) reduction(+ : all) reduction(|| : bad)
        for (int t = 0; t < th; ++t) {
            size_t a = n * t / th;
            const size_t end = n * (t + 1) / th;
            while (a < end) {
                const ssize_t r = pread(f.number, to + a, end - a, place + a);
                if (r < 0 && errno == EINTR) continue;
                if (r < 0) {
                    bad = true;
                    break;
                }
                if (r == 0) break;
                a += r, all += r;
            }
        }
        if (bad) fail("cannot read the BAM file");
        place += all;
        return all;
    }
    bool more() {
        if (gz) {
            const size_t want = 1 << 22, base = out.size() - at;
            out.replace(at, want), at = 0;
            const int r = gzread(gz.get(), &out[base], want);
            int error = Z_OK;
            if (r <= 0) gzerror(gz.get(), &error);
            if (r < 0 || error < 0) fail("broken gzip data");
            out.shorten(base + r);
            return r > 0;
        }
        // each thread gets so many bytes at a time: a file of any depth takes no more memory
        const size_t want = (size_t)th << 19, most = (size_t)th << 21;
        if (!eof && raw.size() - used < want) {
            const size_t have = raw.size() - used, ask = want - have;
            raw.replace(used, ask), used = 0;
            const size_t r = read(&raw[have], ask);
            raw.shorten(have + r), eof = r < ask;
        }
        if (raw.size() == used) return false;
        struct Bgzf {
            size_t in;
            int size;
            size_t out;
            u32 full, sum;
        };
        vector<Bgzf> v;
        size_t p = used, total = 0;
        while (p + 18 <= raw.size() && total < most) {
            if (raw[p] != 31 || raw[p + 1] != 139 || !(raw[p + 3] & 4)) fail("broken BGZF block");
            const int extra = raw[p + 10] | raw[p + 11] << 8;
            if (p + 12 + extra > raw.size()) break;
            const int size = block(&raw[p], extra);
            if (!size) fail("broken BGZF block");
            if (p + size > raw.size()) break;
            const u32 sum = i32(&raw[p + size - 8]), full = i32(&raw[p + size - 4]);
            if (full > 1 << 16) fail("broken BGZF block");
            v.push_back({p + 12 + extra, size - 12 - extra - 8, total, full, sum});
            total += full;
            p += size;
        }
        if (v.empty()) fail("the BAM file ends within a block");
        used = p;
        const size_t base = out.size() - at;
        out.replace(at, total), at = 0;
        bool bad = false;
        piece.assign(v.size(), {});
#pragma omp parallel num_threads(th) reduction(|| : bad)
        {
            z_stream z{};
            inflateInit2(&z, -15);
#pragma omp for schedule(dynamic, 1)
            for (size_t i = 0; i < v.size(); ++i) {
                if (!v[i].full) {
                    if (v[i].sum != 0) bad = true;
                    continue;
                }
                inflateReset(&z);
                z.next_in = &raw[v[i].in];
                z.avail_in = v[i].size;
                z.next_out = &out[base + v[i].out];
                z.avail_out = v[i].full;
                if (inflate(&z, Z_FINISH) != Z_STREAM_END || z.avail_out || crc32(0, z.next_out - v[i].full, v[i].full) != v[i].sum) {
                    bad = true;
                    continue;
                }
                Piece& x = piece[i];
                x.from = x.next = base + v[i].out, x.end = x.from + v[i].full;
                while (x.next + 4 <= x.end) {
                    const int size = i32(&out[x.next]);
                    if (size < 32 || x.next + 4 + size > x.end) break;
                    x.begin.push_back(x.next - x.from), x.next += 4 + (size_t)size;
                }
            }
            inflateEnd(&z);
        }
        if (bad) fail("broken BGZF data");
        return true;
    }
    bool need(size_t n) {
        while (out.size() - at < n)
            if (!more()) return false;
        return true;
    }
};

}  // namespace weft::rg
