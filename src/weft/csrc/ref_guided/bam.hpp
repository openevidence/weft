// Reads a BAM, CRAM, or SAM file. Binary BGZF BAM files are inflated in parallel directly from disk;
// CRAM, SAM, and other htslib-supported formats stream directly through htslib's native multi-threaded
// C decoder over an in-memory OS pipe with zero temporary files written to disk.
#pragma once
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <thread>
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

struct HtsApi {
    void* (*hts_open)(const char*, const char*) = nullptr;
    int (*hts_close)(void*) = nullptr;
    int (*hts_set_threads)(void*, int) = nullptr;
    int (*hts_set_fai_filename)(void*, const char*) = nullptr;
    void* (*sam_hdr_read)(void*) = nullptr;
    void (*sam_hdr_destroy)(void*) = nullptr;
    int (*sam_hdr_nref)(const void*) = nullptr;
    const char* (*sam_hdr_tid2name)(const void*, int) = nullptr;
    int64_t (*sam_hdr_tid2len)(const void*, int) = nullptr;
    const char* (*sam_hdr_str)(void*) = nullptr;
    void* (*bam_init1)() = nullptr;
    void (*bam_destroy1)(void*) = nullptr;
    int (*sam_read1)(void*, void*, void*) = nullptr;
    void* (*bgzf_dopen)(int, const char*) = nullptr;
    int (*bam_write1)(void*, const void*) = nullptr;
    int (*bgzf_close)(void*) = nullptr;
    bool loaded = false;

    static const HtsApi& load(const string& hint) {
        static std::mutex mu;
        static HtsApi api;
        std::lock_guard<std::mutex> lock(mu);
        if (api.loaded) return api;
        vector<string> candidates;
        if (!hint.empty()) candidates.push_back(hint);
        candidates.push_back("libhts.so");
        candidates.push_back("libhts.so.3");
        candidates.push_back("libhts.dylib");
        void* handle = nullptr;
        auto try_handle = [&](void* h) -> bool {
            if (!h) return false;
            auto sym = [&](const char* name) { return dlsym(h, name); };
            HtsApi tmp;
            tmp.hts_open = (decltype(tmp.hts_open))sym("hts_open");
            tmp.hts_close = (decltype(tmp.hts_close))sym("hts_close");
            tmp.hts_set_threads = (decltype(tmp.hts_set_threads))sym("hts_set_threads");
            tmp.hts_set_fai_filename = (decltype(tmp.hts_set_fai_filename))sym("hts_set_fai_filename");
            tmp.sam_hdr_read = (decltype(tmp.sam_hdr_read))sym("sam_hdr_read");
            tmp.sam_hdr_destroy = (decltype(tmp.sam_hdr_destroy))sym("sam_hdr_destroy");
            tmp.sam_hdr_nref = (decltype(tmp.sam_hdr_nref))sym("sam_hdr_nref");
            tmp.sam_hdr_tid2name = (decltype(tmp.sam_hdr_tid2name))sym("sam_hdr_tid2name");
            tmp.sam_hdr_tid2len = (decltype(tmp.sam_hdr_tid2len))sym("sam_hdr_tid2len");
            tmp.sam_hdr_str = (decltype(tmp.sam_hdr_str))sym("sam_hdr_str");
            tmp.bam_init1 = (decltype(tmp.bam_init1))sym("bam_init1");
            tmp.bam_destroy1 = (decltype(tmp.bam_destroy1))sym("bam_destroy1");
            tmp.sam_read1 = (decltype(tmp.sam_read1))sym("sam_read1");
            tmp.bgzf_dopen = (decltype(tmp.bgzf_dopen))sym("bgzf_dopen");
            tmp.bam_write1 = (decltype(tmp.bam_write1))sym("bam_write1");
            tmp.bgzf_close = (decltype(tmp.bgzf_close))sym("bgzf_close");
            if (!tmp.hts_open || !tmp.hts_close || !tmp.hts_set_threads || !tmp.hts_set_fai_filename ||
                !tmp.sam_hdr_read || !tmp.sam_hdr_destroy || !tmp.sam_hdr_nref || !tmp.sam_hdr_tid2name ||
                !tmp.sam_hdr_tid2len || !tmp.sam_hdr_str || !tmp.bam_init1 || !tmp.bam_destroy1 ||
                !tmp.sam_read1 || !tmp.bgzf_dopen || !tmp.bam_write1 || !tmp.bgzf_close)
                return false;
            tmp.loaded = true;
            api = tmp;
            return true;
        };
        for (const auto& c : candidates) {
            handle = dlopen(c.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (try_handle(handle)) return api;
            if (handle) dlclose(handle);
        }
        if (try_handle(RTLD_DEFAULT)) return api;
        fail("htslib shared library (from pysam or system libhts) is required to read CRAM/SAM files");
    }
};

class Bam {
  public:
    vector<string> chrom;
    vector<int> size;           // of the chromosomes
    bool sorted = false;        // by coordinate, says the header
    vector<const u8*> record;   // the present ones, each after its size

    Bam(const Bam&) = delete;
    Bam& operator=(const Bam&) = delete;

    Bam(const string& path, int threads, const string& ref_path = "", const string& htslib_path = "")
        : th(std::max(1, threads)), src_path(path), ref_fa(ref_path), hts_hint(htslib_path) {
        f.number = ::open(path.c_str(), O_RDONLY);
        if (f.number < 0) fail("cannot open " + path, CANNOT_OPEN);
        u8 magic[2] = {};
        ssize_t n_mag;
        do {
            n_mag = pread(f.number, magic, 2, 0);
        } while (n_mag < 0 && errno == EINTR);
        const bool is_gz = (n_mag == 2 && magic[0] == 31 && magic[1] == 139);
        if (!is_gz) {
            close(f.number);
            f.number = -1;
            open_hts();
            return;
        }
        if (!in_blocks()) {
            const int d = dup(f.number);
            if (d < 0) fail("cannot open " + path, CANNOT_OPEN);
            gz.reset(gzdopen(d, "rb"));
            if (!gz) {
                close(d);
                fail("not a BAM file: " + path);
            }
            if (gzdirect(gz.get())) {
                gz.reset();
                close(f.number);
                f.number = -1;
                open_hts();
                return;
            }
        }
        if (!need(12)) fail("not a BAM file: " + path);
        if (memcmp(&out[at], "BAM\1", 4) != 0) {
            // Gzipped non-BAM (e.g. .sam.gz): stream via htslib without temp disk files
            gz.reset();
            if (f.number >= 0) close(f.number), f.number = -1;
            raw = Bytes(), out = Bytes(), piece.clear(), used = at = 0, place = 0, eof = false;
            open_hts();
            return;
        }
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

    ~Bam() { close_hts(); }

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
    string src_path, ref_fa, hts_hint;
    const HtsApi* hts = nullptr;
    void* hts_fp = nullptr;
    void* hts_hdr = nullptr;
    int pipe_rd = -1;
    bool hts_started = false;
    std::atomic<bool> hts_stop{false};
    string hts_err;
    std::thread hts_worker;
    i64 place = 0;   // in the file
    Bytes raw, out;  // compressed bytes from position used on, inflated ones from position at on
    size_t used = 0, at = 0;
    bool eof = false;

    void open_hts() {
        hts = &HtsApi::load(hts_hint);
        hts_fp = hts->hts_open(src_path.c_str(), "r");
        if (!hts_fp) fail("cannot open alignment file: " + src_path, CANNOT_OPEN);
        if (!ref_fa.empty()) {
            // Bind reference FASTA only for CRAM files (magic "CRAM") so SAM + .fa.gz never triggers faidx warnings.
            char mag4[4] = {};
            const int probe_fd = ::open(src_path.c_str(), O_RDONLY);
            bool is_cram = false;
            if (probe_fd >= 0) {
                is_cram = (::pread(probe_fd, mag4, 4, 0) == 4 && memcmp(mag4, "CRAM", 4) == 0);
                ::close(probe_fd);
            }
            if (is_cram) (void)hts->hts_set_fai_filename(hts_fp, ref_fa.c_str());
        }
        hts_hdr = hts->sam_hdr_read(hts_fp);
        if (!hts_hdr) {
            hts->hts_close(hts_fp);
            hts_fp = nullptr;
            fail("not a valid BAM/CRAM/SAM file: " + src_path);
        }
        const char* hstr = hts->sam_hdr_str(hts_hdr);
        sorted = hstr && strstr(hstr, "SO:coordinate") != nullptr;
        const int n = hts->sam_hdr_nref(hts_hdr);
        if (n < 0) {
            close_hts();
            fail("broken alignment header: " + src_path);
        }
        chrom.reserve(n), size.reserve(n);
        for (int i = 0; i < n; ++i) {
            const char* nm = hts->sam_hdr_tid2name(hts_hdr, i);
            const int64_t ln = hts->sam_hdr_tid2len(hts_hdr, i);
            if (!nm || ln < 0 || ln > INT32_MAX) {
                close_hts();
                fail("broken chromosome entry in header: " + src_path);
            }
            chrom.emplace_back(nm);
            size.push_back((int)ln);
        }
    }

    void start_hts_stream() {
        hts_started = true;
        if (th > 1) (void)hts->hts_set_threads(hts_fp, th);
        int fds[2] = {-1, -1};
        if (::pipe(fds) != 0) fail("cannot create in-memory pipe for CRAM/SAM streaming");
        fcntl(fds[0], F_SETFD, FD_CLOEXEC);
        fcntl(fds[1], F_SETFD, FD_CLOEXEC);
#ifdef F_SETPIPE_SZ
        (void)fcntl(fds[1], F_SETPIPE_SZ, 1 << 20);
#endif
        pipe_rd = fds[0];
        const int pipe_wr = fds[1];
        hts_worker = std::thread([this, pipe_wr]() {
            void* out_bgzf = hts->bgzf_dopen(pipe_wr, "wu");
            if (!out_bgzf) {
                ::close(pipe_wr);
                hts_err = "failed to initialize uncompressed BAM pipe writer";
                return;
            }
            void* b = hts->bam_init1();
            if (!b) {
                hts->bgzf_close(out_bgzf);
                hts_err = "out of memory allocating bam1_t";
                return;
            }
            while (!hts_stop.load(std::memory_order_relaxed)) {
                const int r = hts->sam_read1(hts_fp, hts_hdr, b);
                if (r < 0) {
                    if (r < -1)
                        hts_err = "failed to decode alignment record in " + src_path +
                                  " (if reading CRAM, ensure --ref points to an uncompressed or bgzip-compressed matching FASTA)";
                    break;
                }
                if (hts->bam_write1(out_bgzf, b) < 0) {
                    if (!hts_stop.load(std::memory_order_relaxed))
                        hts_err = "failed writing decoded alignment record to in-memory stream";
                    break;
                }
            }
            hts->bam_destroy1(b);
            hts->bgzf_close(out_bgzf);  // closes pipe_wr -> clean EOF on pipe_rd
        });
    }

    void close_hts() {
        hts_stop.store(true, std::memory_order_relaxed);
        if (pipe_rd >= 0) {
            u8 drain[16384];
            while (true) {
                const ssize_t r = ::read(pipe_rd, drain, sizeof(drain));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) break;
            }
            ::close(pipe_rd);
            pipe_rd = -1;
        }
        if (hts_worker.joinable()) hts_worker.join();
        if (hts_hdr && hts) hts->sam_hdr_destroy(hts_hdr), hts_hdr = nullptr;
        if (hts_fp && hts) hts->hts_close(hts_fp), hts_fp = nullptr;
    }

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
        if (hts_fp) {
            if (!hts_started) start_hts_stream();
            if (pipe_rd < 0) return false;
            const size_t want = 1 << 22, base = out.size() - at;
            out.replace(at, want), at = 0;
            size_t got = 0;
            while (got < want) {
                const ssize_t r = ::read(pipe_rd, &out[base + got], want - got);
                if (r < 0 && errno == EINTR) continue;
                if (r < 0) fail("cannot read from CRAM/SAM stream");
                if (r == 0) {
                    ::close(pipe_rd);
                    pipe_rd = -1;
                    if (hts_worker.joinable()) hts_worker.join();
                    if (!hts_err.empty()) fail(hts_err);
                    break;
                }
                got += (size_t)r;
                if (got >= (1u << 20)) break;  // yield 1 MiB+ batches promptly for OpenMP consumers
            }
            out.shorten(base + got);
            return got > 0;
        }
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
