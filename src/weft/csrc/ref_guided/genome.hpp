// The sequences of the chromosomes, and what can be read from them.
#pragma once
#include <fcntl.h>
#include <unistd.h>
#include <atomic>
#include "base.hpp"

namespace weft::rg {

// 0 to 3, or 4 where the base is not known; 5: no base
static const array<u8, 256> CODE = [] {
    array<u8, 256> c;
    c.fill(4);
    for (int i = 0; i < 4; ++i) c["ACGT"[i]] = c["acgt"[i]] = i;
    c[(u8)'\n'] = c[(u8)'\r'] = 5;
    return c;
}();

static inline void letters(const char* s, int n, char* o) {  // the same without an array, for many at once
    for (int i = 0; i < n; ++i) {
        const u8 c = s[i] & 0xdf, k = c >> 1 & 3;  // A, C, T, G
        o[i] = ((c == 'A') | (c == 'C') | (c == 'G') | (c == 'T')) ? (k ^ (k >> 1)) : 4;
    }
}

// Reads a FASTA file, compressed or not, from its beginning to its end
class Fasta {
    struct Close {
        void operator()(gzFile f) const { gzclose(f); }
    };
    std::unique_ptr<gzFile_s, Close> f;
    vector<char> buf;
    size_t at = 0, end = 0;
    i64 before = 0;  // bytes of the file before those in memory
    bool fill() {
        before += end;
        const int r = gzread(f.get(), buf.data(), buf.size());
        if (r < 0) fail("cannot read the genome");
        at = 0, end = r;
        return r > 0;
    }

  public:
    string name, bases;       // of the present sequence
    i64 first = 0, size = 0;  // where its first base is in the file, and how many it has
    i64 width = 0, line = 0;  // bases and bytes of its lines; 0 if these differ
    explicit Fasta(const string& path) : buf(1 << 22) {
        f.reset(gzopen(path.c_str(), "rb"));
        if (!f) fail("cannot open " + path, CANNOT_OPEN);
        gzbuffer(f.get(), 1 << 20);
        while (at < end || fill()) {
            const char* p = (const char*)memchr(&buf[at], '>', end - at);
            at = p ? p - buf.data() : end;
            if (p) return;
        }
    }
    bool plain() const { return gzdirect(f.get()); }
    // the next sequence, its bases only if they are to be kept; the reader stands on a '>'
    bool next(bool keep) {
        name.clear(), bases.clear(), size = 0;
        if (at == end && !fill()) return false;
        ++at;
        for (bool named = false; at < end || fill();) {
            const char c = buf[at++];
            if (c == '\n') break;
            named |= c == ' ' || c == '\t' || c == '\r';
            if (!named) name += c;
        }
        first = before + at;
        i64 lines = 0, n = 0, bytes = 0;  // the present line
        bool even = true, last = false;   // all lines are alike but the last one, which may be shorter
        auto close = [&] {
            if (!lines++) width = n, line = bytes;
            even &= !(last && n) && n <= width;
            last |= n != width || bytes != line;
            n = bytes = 0;
        };
        while ((at < end || fill()) && (bytes || buf[at] != '>')) {
            const char* p = (const char*)memchr(&buf[at], '\n', end - at);
            const size_t from = at;
            at = p ? p - buf.data() + 1 : end;
            size_t k = at - from;
            if (keep) {
                const size_t had = bases.size();
                bases.resize(had + k);
                char* o = &bases[had];
                for (size_t i = from; i < at; ++i) *o = CODE[(u8)buf[i]], o += *o != 5;
                bases.resize(o - bases.data());
                k = bases.size() - had;
            } else {
                while (k && CODE[(u8)buf[from + k - 1]] == 5) --k;
            }
            n += k, size += k, bytes += at - from;
            if (p) close();
        }
        if (bytes) close();
        if (!even || !lines) width = 0;
        return true;
    }
};

// The chromosomes of a sample. Their bases are taken from the file when they are asked for, and each thread keeps those
// around the last places where it was. If the file is compressed, or its lines differ in length, all of it is held in
// memory, in two bits a base
class Genome {
    static constexpr int PIECE = 1024;
    struct Part {
        i64 first = 0, width = 0, line = 0;  // see Fasta
        int size = 0;
        vector<u64> held;       // the bases, if they are held in memory
        vector<Block> unknown;  // and those among them that are not known
    };
    vector<Part> part;  // by chromosome
    struct File {
        int number = -1;
        ~File() {
            if (number >= 0) close(number);
        }
        i64 read(char* to, i64 at, i64 n) const {  // as many of these bytes as there are
            i64 k = 0;
            while (k < n) {
                const ssize_t r = pread(number, to + k, n - k, at + k);
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) break;
                k += r;
            }
            return k;
        }
    };
    std::unique_ptr<File> file;  // unless all is in memory
    u64 name = 0;                // no other genome has it

    void from_file(const Part& P, int from, int to, char* o) const {
        // The next bases are likely to be near these: each thread keeps some blocks of the file
        static constexpr i64 SIZE = 1 << 15;
        struct Bytes {
            u64 genome = 0;
            i64 number = -1, n = 0;
            vector<char> b;
        };
        auto& kept = Own::the<array<Bytes, 8>>();
        auto at = [&](i64 x) {
            return P.first + x / P.width * P.line + x % P.width;
        };
        const char* begin = o;
        const i64 end = at(to - 1) + 1;
        for (i64 a = at(from); a < end;) {
            Bytes& x = kept[a / SIZE % kept.size()];
            if (x.genome != name || x.number != a / SIZE) {
                x.b.resize(SIZE), x.genome = name, x.number = a / SIZE;
                x.n = file->read(x.b.data(), x.number * SIZE, SIZE);
            }
            const i64 first = a % SIZE, last = std::min(x.n, first + end - a), column = (a - P.first) % P.line,
                      n = std::min(last - first, (column < P.width ? P.width : P.line) - column);
            if (n <= 0) fail("cannot read the genome");
            if (column < P.width) letters(&x.b[first], n, o), o += n;  // else they are the end of a line
            a += n;
        }
        if (o - begin != to - from) fail("cannot read the genome");
    }
    static void hold(Part& P, const string& s) {
        P.held.assign(s.size() / 32 + 1, 0);
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] < 4)
                P.held[i / 32] |= (u64)s[i] << 2 * (i % 32);
            else if (P.unknown.empty() || P.unknown.back().second != (int)i)
                P.unknown.push_back({i, i + 1});
            else
                ++P.unknown.back().second;
        }
    }
    void copy(const Part& P, int from, int to, char* o) const {
        if (from >= to) return;
        if (file) return from_file(P, from, to, o);
        for (int x = from; x < to; ++x) o[x - from] = P.held[x / 32] >> 2 * (x % 32) & 3;
        for (auto x = std::upper_bound(P.unknown.begin(), P.unknown.end(), from,
                                       [](int y, const Block& b) { return y < b.second; });
             x != P.unknown.end() && x->first < to; ++x)
            std::fill(o + std::max(0, x->first - from), o + std::min(to, x->second) - from, 4);
    }
    const char* piece(size_t chrom, int k) const {
        static constexpr int MANY = 256;
        struct Near {
            u64 key = 0;
            char base[PIECE];
        };
        auto& near = Own::the<array<Near, MANY>>();
        const u64 key = name << 48 | (u64)chrom << 21 | k;
        Near& x = near[(k + 97 * chrom) % MANY];
        if (x.key != key) x.key = key, copy(part[chrom], k * PIECE, std::min(part[chrom].size, (k + 1) * PIECE), x.base);
        return x.base;
    }

  public:
    void open(const string& path, const vector<string>& chrom) {
        static std::atomic<u64> genomes{0};
        name = ++genomes;
        std::unordered_map<string, int> number;
        for (size_t c = 0; c < chrom.size(); ++c) number[chrom[c]] = c;
        size_t found = 0;
        for (bool keep : {false, true}) {
            part = vector<Part>(chrom.size());
            Fasta F(path);
            keep |= !F.plain();
            bool even = true;
            for (found = 0; even && F.next(keep);) {
                const auto c = number.find(F.name);
                if (c == number.end()) continue;
                ++found;
                Part& P = part[c->second];
                if (F.size > INT32_MAX - PIECE) fail("too long a sequence in the genome: " + F.name);
                P.first = F.first, P.width = F.width, P.line = F.line, P.size = F.size;
                even = keep || P.width || !P.size;
                if (keep) hold(P, F.bases);
            }
            if (keep) break;
            if (!even) continue;
            file.reset(new File);
            file->number = ::open(path.c_str(), O_RDONLY);
            if (file->number < 0) fail("cannot open " + path, CANNOT_OPEN);
            break;
        }
        if (!found) fail("the genome has none of the chromosomes of the reads: " + path);
        LOG("%zu of %zu chromosomes are in the genome", found, chrom.size());
    }
    bool empty() const { return part.empty(); }
    int size(size_t chrom) const { return chrom < part.size() ? part[chrom].size : 0; }
    int base(size_t chrom, int x) const {  // 0 to 3, or 4
        return chrom >= part.size() || x < 0 || x >= part[chrom].size ? 4 : piece(chrom, x / PIECE)[x % PIECE];
    }
    // the bases between two positions in the direction of transcription, 4 where they are not known; are they all
    // known?
    bool read(size_t chrom, int strand, int from, int to, string& s) const {
        const int a = strand ? -to : from, b = strand ? -from : to;
        const size_t o = s.size();
        s.resize(o + (b - a), 4);
        if (chrom >= part.size()) return false;
        const Part& P = part[chrom];
        if (a < 0 || b > P.size) return false;
        copy(P, a, b, &s[o]);
        bool known = true;
        for (size_t i = o; i < s.size(); ++i) known &= s[i] < 4;
        if (strand) {
            std::reverse(s.begin() + o, s.end());
            for (size_t i = o; i < s.size(); ++i) s[i] = s[i] > 3 ? 4 : 3 - s[i];
        }
        return known;
    }
    bool known(size_t chrom, int from, int to) const {
        string s;
        return read(chrom, 0, from, to, s);
    }
};
static inline bool stops(const char* s) {
    return s[0] == 3 && ((s[1] == 0 && (s[2] == 0 || s[2] == 2)) || (s[1] == 2 && s[2] == 0));
}
// Has it a reading frame without a stop codon all along? And how often would a sequence of the same composition?
static bool open_frame(const string& s, double& chance) {
    const int L = s.size();
    int n[5] = {};
    bool stop[3] = {};
    for (int i = 0; i < L; ++i) ++n[(int)s[i]];
    for (int i = 0; i + 2 < L; ++i)
        if (stops(&s[i])) stop[i % 3] = true;
    const double a = (double)n[0] / L, g = (double)n[2] / L, t = (double)n[3] / L, one = t * a * (a + 2 * g);
    double none = 1;
    for (int f = 0; f < 3; ++f) none *= 1 - std::pow(1 - one, std::max(0, (L - f) / 3));
    chance = 1 - none;
    return !(stop[0] && stop[1] && stop[2]);
}

}  // namespace weft::rg
