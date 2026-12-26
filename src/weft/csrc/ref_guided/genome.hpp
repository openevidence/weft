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

// Reads a FASTA file, compressed or not, from its beginning to its end
class Fasta {
    gzFile f = nullptr;
    vector<char> buf;
    size_t at = 0, end = 0;
    i64 before = 0;  // bytes of the file before those in memory
    bool fill() {
        before += end;
        const int r = gzread(f, buf.data(), buf.size());
        if (r < 0) fail("cannot read the genome");
        at = 0, end = r;
        return r > 0;
    }

  public:
    string name, bases;       // of the present sequence
    i64 first = 0, size = 0;  // where its first base is in the file, and how many it has
    i64 width = 0, line = 0;  // bases and bytes of its lines; 0 if these differ
    explicit Fasta(const string& path) : buf(1 << 22) {
        f = gzopen(path.c_str(), "rb");
        if (!f) fail("cannot read " + path, -2);
        gzbuffer(f, 1 << 20);
        while (at < end || fill()) {
            const char* p = (const char*)memchr(&buf[at], '>', end - at);
            at = p ? p - buf.data() : end;
            if (p) return;
        }
    }
    ~Fasta() { gzclose(f); }
    bool plain() const { return gzdirect(f); }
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

// The chromosomes of a sample. What lies near the reads is taken from the file when it is asked for; if this is
// compressed, or its lines differ in length, all of it is held in memory. Two bits a base
class Genome {
    static constexpr int PIECE = 4096, WORDS = PIECE / 32;
    struct Part {
        i64 first = 0, width = 0, line = 0;  // see Fasta
        int size = 0;
        // for each piece: are there unknown bases? the bases; a bit for each that is unknown
        mutable vector<std::atomic<u64*>> piece;
        Part() {}
        Part(Part&&) = default;
        ~Part() { forget(); }
        void forget() {
            for (auto& p : piece) delete[] p.exchange(nullptr);
        }
    };
    vector<Part> part;  // by chromosome
    struct File {
        int number = -1;
        ~File() {
            if (number >= 0) close(number);
        }
    };
    std::unique_ptr<File> file;  // unless all is in memory

    void from_file(const Part& P, int from, int to, char* o) const {
        static thread_local vector<char> buf;
        auto at = [&](i64 x) {
            return P.first + x / P.width * P.line + x % P.width;
        };
        const i64 a = at(from), n = at(to - 1) + 1 - a;
        buf.resize(n);
        for (i64 k = 0; k < n;) {
            const ssize_t r = pread(file->number, &buf[k], n - k, a + k);
            if (r <= 0) fail("cannot read the genome");
            k += r;
        }
        const char* begin = o;
        for (char c : buf) {
            const u8 b = CODE[(u8)c];
            if (b != 5) *o++ = b;
        }
        if (o - begin != to - from) fail("the genome has changed while it was read");
    }
    static u64* pack(const char* s, int n) {
        bool odd = n < PIECE;
        for (int i = 0; i < n; ++i) odd |= s[i] > 3;
        u64* w = new u64[1 + WORDS + (odd ? WORDS / 2 : 0)]();
        w[0] = odd;
        for (int i = 0; i < PIECE; ++i) {
            if (i < n && s[i] < 4)
                w[1 + i / 32] |= (u64)s[i] << 2 * (i % 32);
            else
                w[1 + WORDS + i / 64] |= 1ULL << (i % 64);
        }
        return w;
    }
    const u64* piece(const Part& P, int k) const {
        u64* w = P.piece[k].load(std::memory_order_acquire);
        if (w) return w;
        char s[PIECE];
        const int from = k * PIECE, n = std::min(PIECE, P.size - from);
        from_file(P, from, from + n, s);
        u64* fresh = pack(s, n);
        if (P.piece[k].compare_exchange_strong(w, fresh, std::memory_order_acq_rel)) return fresh;
        delete[] fresh;  // another thread was faster
        return w;
    }

  public:
    void open(const string& path, const vector<string>& chrom, int threads) {
        (void)threads;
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
                if (F.size > INT32_MAX) fail("too long a sequence in the genome: " + F.name);
                P.first = F.first, P.width = F.width, P.line = F.line, P.size = F.size;
                even = keep || P.width || !P.size;
                P.piece = vector<std::atomic<u64*>>((P.size + PIECE - 1) / PIECE);
                if (!keep) continue;
#pragma omp parallel for schedule(static) num_threads(threads)
                for (int k = 0; k < (int)P.piece.size(); ++k)
                    P.piece[k] = pack(&F.bases[(size_t)k * PIECE], std::min(PIECE, P.size - k * PIECE));
            }
            if (keep) break;
            if (!even) continue;
            file.reset(new File);
            file->number = ::open(path.c_str(), O_RDONLY);
            if (file->number < 0) fail("cannot read " + path, -2);
            break;
        }
        if (!found) fail("the genome has none of the chromosomes of the reads: " + path);
        LOG("%zu of %zu chromosomes are in the genome", found, chrom.size());
    }
    // what is in memory and can be read again
    void forget() {
        if (file)
            for (auto& P : part) P.forget();
    }
    bool empty() const { return part.empty(); }
    int size(size_t chrom) const { return part[chrom].size; }
    int base(size_t chrom, int x) const {  // 0 to 3, or 4; what is near it stays in memory
        const Part& P = part[chrom];
        if (x < 0 || x >= P.size) return 4;
        const u64* w = piece(P, x / PIECE);
        x %= PIECE;
        if (w[0] && w[1 + WORDS + x / 64] >> (x % 64) & 1) return 4;
        return w[1 + x / 32] >> 2 * (x % 32) & 3;
    }
    // the bases between two positions in the direction of transcription, 4 where they are not known; are they all
    // known?
    bool read(size_t chrom, int strand, int from, int to, string& s) const {
        const int a = strand ? -to : from, b = strand ? -from : to;
        const size_t o = s.size();
        s.resize(o + (b - a), 4);
        const Part& P = part[chrom];
        if (a < 0 || b > P.size) return false;
        if (a == b) return true;
        if (file)
            from_file(P, a, b, &s[o]);
        else
            for (int x = a; x < b; ++x) s[o + x - a] = base(chrom, x);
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
