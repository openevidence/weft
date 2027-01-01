// WEFT Paired-End De Novo Engine — Base layer:
// Portable C++20 / OpenMP-optional I/O, anonymous disk spools, symmetric adapter-aware mate merging,
// lossless 512-shard external k-mer counting (unstranded & native directed stranded), and empirical laws.
#pragma once

#ifdef _OPENMP
#include <omp.h>
#endif
#include <zlib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace wpe {

using std::array;
using std::pair;
using std::string;
using std::tuple;
using std::vector;
using u64 = uint64_t;
using u32 = uint32_t;
using u8 = uint8_t;

static inline int wpe_tid() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
static inline int wpe_max_threads() {
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

static inline double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static inline u64 mix(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static constexpr int K = 25;
static constexpr u64 KM = (1ULL << (2 * K)) - 1;

static inline u64 bswap64_portable(u64 x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(x);
#else
    x = ((x & 0x00000000FFFFFFFFULL) << 32) | ((x & 0xFFFFFFFF00000000ULL) >> 32);
    x = ((x & 0x0000FFFF0000FFFFULL) << 16) | ((x & 0xFFFF0000FFFF0000ULL) >> 16);
    return ((x & 0x00FF00FF00FF00FFULL) << 8) | ((x & 0xFF00FF00FF00FF00ULL) >> 8);
#endif
}

static inline int popcnt64_portable(u64 x) { return std::popcount(x); }

static inline u64 rcbits(u64 x, int k) {
    x = ~x;
    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
    x = bswap64_portable(x);
    return x >> (64 - 2 * k);
}

static inline u64 canon(u64 x) {
    u64 r = rcbits(x, K);
    return x < r ? x : r;
}

static inline string revcomp(const string& s) {
    string r(s.size(), 'N');
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[s.size() - 1 - i];
        r[i] = c == 'A' ? 'T' : c == 'C' ? 'G' : c == 'G' ? 'C' : c == 'T' ? 'A' : 'N';
    }
    return r;
}

static constexpr char AL[5] = "ACGT";
static const double EDIT = 2.0 * std::log(3.0) / std::log(4.0);
static constexpr double PRIOR = 3.0;
static constexpr double QUARTER = 4.0;

static constexpr array<u8, 256> make_base_table() {
    array<u8, 256> t{};
    for (int i = 0; i < 256; ++i) t[i] = 4;
    t[(u8)'A'] = t[(u8)'a'] = 0;
    t[(u8)'C'] = t[(u8)'c'] = 1;
    t[(u8)'G'] = t[(u8)'g'] = 2;
    t[(u8)'T'] = t[(u8)'t'] = t[(u8)'U'] = t[(u8)'u'] = 3;
    return t;
}
static constexpr array<u8, 256> BASE_LUT = make_base_table();

struct Cfg {
    int th = 8;
    int minlen = 200;
    double reach = 200.0;
    int stranded_mode = 0;  // 0 = unstranded, 1 = forward (FR: R1 sense), 2 = reverse (RF: R2 sense)
    double mininfo = 11.5;
    double eps_est = 0.005;
    double t0 = 0.0;
    bool verbose = false;
    string tmp_dir;

    int D = 9;
    double enough = 2.0;
    double likely = 0.01;
    double per = 30.0;
    double cap = 4.0;
    int gapmax = 600;
    double footprint = 0;
    double deepc = 8.0;

    bool is_stranded() const { return stranded_mode == 1 || stranded_mode == 2; }
};

struct ParseError : std::runtime_error { using std::runtime_error::runtime_error; };
struct OpenError : std::runtime_error { using std::runtime_error::runtime_error; };
struct DiskSpaceError : std::runtime_error { using std::runtime_error::runtime_error; };
struct CountMismatchError : std::runtime_error { using std::runtime_error::runtime_error; };

static inline string resolve_tmp_dir(const string& override_dir) {
    auto usable_dir = [](const char* p) -> bool {
        if (!p || !p[0]) return false;
#if defined(_WIN32)
        return true;
#else
        struct stat st{};
        return ::stat(p, &st) == 0 && S_ISDIR(st.st_mode) && ::access(p, W_OK | X_OK) == 0;
#endif
    };
    if (!override_dir.empty()) return override_dir;
    if (const char* env_w = std::getenv("WEFT_TMPDIR"); usable_dir(env_w)) return string(env_w);
    if (const char* env_t = std::getenv("TMPDIR"); usable_dir(env_t)) return string(env_t);
#if defined(_WIN32)
    return ".";
#else
    return "/tmp";
#endif
}

struct Scratch {
    std::FILE* f = nullptr;

    [[noreturn]] static void fail(const char* what) {
        const int e = errno;
        const string msg = string(what) + ": " + std::strerror(e);
        if (e == ENOSPC || e == EDQUOT) throw DiskSpaceError(msg);
        throw std::runtime_error(msg);
    }

    explicit Scratch(const string& tmp_dir = "") {
#if defined(_WIN32)
        (void)tmp_dir;
        f = std::tmpfile();
        if (!f) throw DiskSpaceError("cannot create temporary scratch file");
#else
        string dir = resolve_tmp_dir(tmp_dir);
        while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
        string tmpl = dir + "/weft_pe_XXXXXX";
        vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        int fd = ::mkstemp(buf.data());
        if (fd < 0) {
            const int e = errno;
            const string msg = "cannot create temporary scratch file in " + dir + ": " + std::strerror(e);
            if (e == ENOSPC || e == EDQUOT) throw DiskSpaceError(msg);
            throw std::runtime_error(msg);
        }
        if (::unlink(buf.data()) != 0) {
            const int e = errno;
            ::close(fd);
            throw std::runtime_error("cannot unlink temporary scratch file: " + string(std::strerror(e)));
        }
        f = ::fdopen(fd, "w+b");
        if (!f) {
            ::close(fd);
            throw DiskSpaceError("cannot fdopen temporary scratch file");
        }
#endif
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    void swap(Scratch& o) noexcept { std::swap(f, o.f); }
    ~Scratch() { if (f) std::fclose(f); }
    void flush() { if (std::fflush(f)) fail("flush scratch"); }
    void start() {
        flush();
#if defined(_WIN32)
        if (_fseeki64(f, 0, SEEK_SET)) fail("seek scratch");
#else
        if (::fseeko(f, 0, SEEK_SET)) fail("seek scratch");
#endif
    }
    template <class T> void put(const T* ptr, size_t n) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (n && std::fwrite(ptr, sizeof(T), n, f) != n) fail("write scratch");
    }
    template <class T> void get(T* ptr, size_t n) const {
        static_assert(std::is_trivially_copyable_v<T>);
        if (n && std::fread(ptr, sizeof(T), n, f) != n) fail("read scratch");
    }
    template <class T> void put(const vector<T>& v) {
        const size_t n = v.size();
        put(&n, 1);
        put(v.data(), n);
    }
    template <class T> void get(vector<T>& v) const {
        size_t n = 0;
        get(&n, 1);
        v.resize(n);
        get(v.data(), n);
    }
    template <class T> void read_at(u64 offset, T* p, size_t n) const {
        auto dst = reinterpret_cast<char*>(p);
        size_t bytes = sizeof(T) * n;
        while (bytes) {
#if defined(_WIN32)
            if (_fseeki64(f, (long long)offset, SEEK_SET)) fail("seek scratch interval");
            size_t r = std::fread(dst, 1, bytes, f);
            if (r == 0) fail("read scratch interval");
            offset += r; dst += r; bytes -= r;
#else
            ssize_t r = ::pread(fileno(f), dst, bytes, (off_t)offset);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) fail("read scratch interval");
            offset += (u64)r; dst += r; bytes -= (size_t)r;
#endif
        }
    }
};

struct Reads {
    vector<u8> b, q;
    vector<u64> off{0};
    size_t n() const { return off.size() - 1; }
    const u8* p(size_t i) const { return b.empty() ? nullptr : b.data() + off[i]; }
    int len(size_t i) const { return (int)(off[i + 1] - off[i]); }
    void write(Scratch& s) const { s.put(b); s.put(q); s.put(off); }
    void read(Scratch& s) { s.get(b); s.get(q); s.get(off); }
};

struct MultiReader {
    vector<string> paths;
    size_t fidx = 0;
    gzFile f = nullptr;
    vector<char> buf;
    size_t p = 0, end = 0;
    string line;
    char kind = 0;
    bool has_pending = false;

    explicit MultiReader(const vector<string>& ps) : paths(ps), buf(1UL << 20) {}
    MultiReader(const MultiReader&) = delete;
    ~MultiReader() { close_cur(); }

    void close_cur() {
        if (f) { gzclose(f); f = nullptr; }
        p = end = 0;
        kind = 0;
        has_pending = false;
    }
    bool open_next_file() {
        close_cur();
        if (fidx >= paths.size()) return false;
        const string& path = paths[fidx++];
        f = gzopen(path.c_str(), "rb");
        if (!f) throw OpenError("cannot open input file: " + path);
        gzbuffer(f, (unsigned)buf.size());
        return true;
    }
    bool next_line() {
        line.clear();
        for (;;) {
            if (p == end) {
                int n = gzread(f, buf.data(), (unsigned)buf.size());
                if (n <= 0) {
                    int err = Z_OK;
                    const char* why = gzerror(f, &err);
                    if (n < 0 || (err != Z_OK && err != Z_STREAM_END))
                        throw ParseError(string("gzip read error: ") + (why ? why : "corrupted stream"));
                    if (line.empty()) return false;
                    break;
                }
                p = 0;
                end = (size_t)n;
            }
            const char* e = (const char*)std::memchr(buf.data() + p, '\n', end - p);
            const size_t stop = e ? (size_t)(e - buf.data()) : end;
            line.append(buf.data() + p, stop - p);
            p = stop + (e != nullptr);
            if (e) break;
        }
        if (!line.empty() && line.back() == '\r') line.pop_back();
        return true;
    }
    bool next_record(string& seq, string& qual) {
        seq.clear();
        qual.clear();
        for (;;) {
            if (!f && !open_next_file()) return false;
            while (!has_pending) {
                if (!next_line()) {
                    if (!open_next_file()) return false;
                    continue;
                }
                if (!line.empty()) { has_pending = true; break; }
            }
            has_pending = false;
            if (!kind) kind = line[0];
            if ((kind != '@' && kind != '>') || line[0] != kind)
                throw ParseError("expected FASTA '>' or FASTQ '@' header");
            if (kind == '>') {
                while (next_line()) {
                    if (line.empty()) continue;
                    if (line[0] == '>') { has_pending = true; break; }
                    seq.append(line);
                    if (seq.size() > (size_t)INT_MAX / 2)
                        throw std::length_error("read length exceeds overlap coordinate range");
                }
                return true;
            } else {
                bool saw_plus = false;
                while (next_line()) {
                    if (!line.empty() && line[0] == '+') { saw_plus = true; break; }
                    seq.append(line);
                    if (seq.size() > (size_t)INT_MAX / 2)
                        throw std::length_error("read length exceeds overlap coordinate range");
                }
                if (!saw_plus) throw ParseError("truncated FASTQ record: missing '+' separator");
                if (seq.empty()) {
                    if (!next_line()) throw ParseError("truncated FASTQ record: missing quality line");
                    if (!line.empty()) throw ParseError("FASTQ quality length mismatch on empty read");
                    return true;
                }
                while (qual.size() < seq.size()) {
                    if (!next_line()) throw ParseError("truncated FASTQ record: missing quality line");
                    qual.append(line);
                }
                if (qual.size() != seq.size())
                    throw ParseError("FASTQ quality length does not match sequence length");
                return true;
            }
        }
    }
    void block(Reads& r) {
        r.b.clear();
        r.q.clear();
        r.off.assign(1, 0);
        string seq, qual;
        for (size_t i = 0; i < 16384; ++i) {
            if (!next_record(seq, qual)) break;
            size_t beg = 0, stop = seq.size();
            if (qual.size() == seq.size() && stop > 0) {
                size_t hi_cnt = 0;
                for (size_t j = 0; j < stop; ++j)
                    if ((int)(unsigned char)qual[j] - 33 > 2) ++hi_cnt;
                if (hi_cnt >= (size_t)K) {
                    while (stop > 0 && (int)(unsigned char)qual[stop - 1] - 33 <= 2) --stop;
                    while (beg < stop && (int)(unsigned char)qual[beg] - 33 <= 2) ++beg;
                }
            }
            for (size_t j = beg; j < stop; ++j) {
                r.b.push_back(BASE_LUT[(unsigned char)seq[j]]);
                int qv = (qual.size() == seq.size()) ? ((int)(unsigned char)qual[j] - 33) : 30;
                if (qv < 0) qv = 0;
                if (qv > 93) qv = 93;
                r.q.push_back((u8)qv);
            }
            r.off.push_back(r.b.size());
        }
    }
};

struct Library {
    Scratch data;
    size_t pairs = 0, blocks = 0;
    u64 bases = 0;
    double mean_rlen = 100.0;
    double eps_est = 0.005;
    u64 ov_bases = 0, arm_words = 0, arms = 0;

    explicit Library(const string& tmp_dir = "") : data(tmp_dir) {}

    void append(const Reads& a, const Reads& b, const vector<u8>& whole) {
        a.write(data); b.write(data); data.put(whole);
        ++blocks;
        pairs += a.n();
        bases += a.b.size() + b.b.size();
        if (!whole.empty()) for (const Reads* r : {&a,&b})
            for (size_t i=0;i<r->n();++i) if (r->len(i)>=K) {
                arm_words+=(u64)(r->len(i)-K+1);++arms;
            }
    }
    template <class F> void scan(F&& visit) {
        data.start();
        Reads a, b;
        vector<u8> whole;
        for (size_t j = 0; j < blocks; ++j) {
            a.read(data); b.read(data); data.get(whole);
            visit(a, b, whole);
        }
    }
    void load(const vector<string>& f1, const vector<string>& f2, int th) {
        (void)th;
        MultiReader ra(f1), rb(f2);
        Reads a, b;
        for (;;) {
            std::exception_ptr ex, ey;
#pragma omp parallel sections num_threads(std::min(2, std::max(1, th)))
            {
#pragma omp section
                { try { ra.block(a); } catch (...) { ex = std::current_exception(); } }
#pragma omp section
                { try { rb.block(b); } catch (...) { ey = std::current_exception(); } }
            }
            if (ex) std::rethrow_exception(ex);
            if (ey) std::rethrow_exception(ey);
            if (a.n() != b.n()) throw CountMismatchError("paired input files contain different numbers of reads");
            if (!a.n()) break;
            append(a, b, {});
        }
        mean_rlen = pairs > 0 ? (double)bases / (2.0 * (double)pairs) : 100.0;
    }
};

// Evidence against independent within-arm permutations, conditioned on
// missing observations, lengths and letter counts on both arms.
struct PairedCode {
    vector<double> fact;
    explicit PairedCode(size_t n):fact(n+2) {
        for(size_t i=1;i<fact.size();++i)fact[i]=fact[i-1]+std::log((double)i);
    }
    double orderings(array<int,4>& n,int length) const {
        std::sort(n.begin(),n.end());
        double f=fact[length];
        for(int k:n)f-=fact[k];
        return f;
    }
    // Integrate the copying probability over its full unit interval.
    // Equivalently integrate the mismatch rate from 0 to 3/4. Above
    // 3/4 observed mismatches no positive copying evidence is possible.
    double unrestricted(int m,int e) const {
        return fact[e]+fact[m-e]-fact[m+1]-e*std::log(3.)+std::log(4./3.);
    }
    double likelihood(int m,int e) const {
        // I_(3/4)(e+1,m-e+1) = 1 - Pr[Binom(m+1,3/4) <= e].
        const auto n=m+1;
        const auto term=std::exp(fact[n]-fact[e]-fact[n-e]+e*std::log(3.)-n*std::log(4.));
        double sum=1,prev=1;
        for(int j=e;j>0;--j){
            prev*=j/(3.*(n-j+1));
            if(sum+prev==sum)break;
            sum+=prev;
        }
        return unrestricted(m,e)+std::log1p(-term*sum);
    }
    double arrangements(const u8* a,const u8* b,int len,int m)const{
        array<int,4> x{},y{};
        for(int j=0;j<len;++j){
            if(a[j]>3 || b[-j]>3)continue;
            ++x[a[j]];++y[3-b[-j]];
        }
        return std::max(orderings(x,m),orderings(y,m));
    }
    bool accept(const u8* a,const u8* b,int len,int m,int e,double address) const {
        if(!m || 4LL*e>=3LL*m || unrestricted(m,e)+m*std::log(4.)<=address)return false;
        return arrangements(a,b,len,m)+likelihood(m,e)>address;
    }
};

// A candidate RNA fragment alignment may also be a fortuitous match
// between different transcripts. Fit the disagreement rate from the whole
// pilot, giving observations with the same (known, different) counts one
// common responsibility. Unordered quality pairs need not be calibrated.
struct Disagreements {
    using Mask = array<int,2>;
    using Quality = pair<u8,u8>;
    struct Group {
        u64 n=0;
        std::map<Quality,array<u64,2>> counts;
        long double background=0;
    };
    std::map<Mask,Group> groups;
    u64 bases=0;
    void observe(const Reads& A,const Reads& B,size_t i,int d,Mask mask){
        auto& group=groups[mask];++group.n;
        const int a=std::max(0,d),b=std::max(0,-d);
        const int length=std::min(A.len(i)-a,B.len(i)-b);
        Mask check{};
        for(int j=0;j<length;++j){
            const size_t s=A.off[i]+a+j,t=B.off[i+1]-1-b-j;
            if(A.b[s]>3 || B.b[t]>3)continue;
            const bool different=A.b[s]+B.b[t]!=3;
            ++group.counts[std::minmax(A.q[s],B.q[t])][different];
            ++check[0];check[1]+=different;
        }
        if(check!=mask)throw std::logic_error("inconsistent RNA overlap counts");
        bases+=mask[0];
    }
    using Profile=std::map<Quality,array<long double,2>>;
    struct Fit {
        Profile weighted;
        long double score=0,count=0,known=0,different=0;
    };
    // One membership weight per group. Average the observed log
    // probabilities over its members before computing that weight;
    // this is a grouped approximation, not individual classification.
    // All Bernoulli updates use Jeffreys predictive counts.
    Fit expectation(const Profile& profile,long double prior)const{
        const auto hit=std::log(prior),miss=std::log1p(-prior);
        Profile law;
        Fit out;out.score=(hit+miss)/2;
        for(const auto& [q,x]:profile){
            auto& f=law[q];
            for(int i:{0,1})f[i]=std::log((x[i]+0.5L)/(x[0]+x[1]+1));
            out.score+=(f[0]+f[1])/2;
        }
        for(const auto& [k,g]:groups){
            long double code=0;
            for(const auto& [q,x]:g.counts){
                const auto& f=law.at(q);
                code+=x[0]*f[0]+x[1]*f[1];
            }
            const auto a=hit+code/g.n,b=miss+g.background;
            const auto small=std::exp(-std::abs(a-b));
            const auto p=(a>=b?1:small)/(1+small);
            out.score+=g.n*(std::max(a,b)+std::log1p(small));
            out.count+=g.n*p;out.known+=g.n*p*k[0];out.different+=g.n*p*k[1];
            for(const auto& [q,x]:g.counts){
                auto& v=out.weighted[q];v[0]+=p*x[0];v[1]+=p*x[1];
            }
        }
        if(!std::isfinite(out.score))throw std::logic_error("nonfinite RNA error likelihood");
        return out;
    }
    double rate(){
        Profile raw;
        u64 n=0;
        for(auto& [k,g]:groups){
            // The alternative has its own unknown disagreement frequency,
            // integrated over the complete Bernoulli Jeffreys distribution.
            const auto [m,e]=k;
            g.background=std::lgamma(e+0.5L)+std::lgamma(m-e+0.5L)
                         -std::lgamma(m+1.0L)-2*std::lgamma(0.5L);
            n+=g.n;
            for(const auto& [q,x]:g.counts){
                auto& v=raw[q];v[0]+=x[0];v[1]+=x[1];
            }
        }
        // Equal initial odds and the empirical pilot profile. The
        // predictive updates maximize the augmented score, which includes
        // half a log count probability for each Bernoulli outcome. Stop
        // when there is no representable improvement.
        auto fit=expectation(raw,0.5L);
        for(;;){
            auto next=expectation(fit.weighted,(fit.count+0.5L)/(n+1.L));
            if(next.score<=fit.score)break;
            fit=std::move(next);
        }
        return (double)((fit.different+0.5L)/(fit.known+1));
    }
};

// Score the same possible positions again under the fitted RNA library
// rather than choosing a new mismatch frequency at each position.
struct LibraryCode : PairedCode {
    double same,different;
    LibraryCode(size_t n,double p):PairedCode(n),same(std::log1p(-p)),different(std::log(p/3)){}
    bool accept(const u8* a,const u8* b,int len,int m,int e,double address)const{
        if(!m || 4LL*e>=3LL*m)return false;
        const double score=(m-e)*same+e*different;
        if(score+m*std::log(4.)<=address)return false;
        return arrangements(a,b,len,m)+score>address;
    }
};

static void merge_mates(Library& lib, const vector<string>& f1, const vector<string>& f2, const Cfg& cf) {
    Library raw(cf.tmp_dir);
    raw.load(f1, f2, cf.th);
    lib.mean_rlen = raw.mean_rlen;
    const size_t all = raw.pairs;
    if (all == 0) return;

    Disagreements channel;
    // 4-way RC-symmetric adapter overhang detection:
    // A true sequencing adapter has low overhang 8-mer diversity (eff_ov < 4.0) paired with high
    // adjacent interior 8-mer diversity (eff_ctx >= 8.0, proving the overhang sits on many distinct
    // transcript ends rather than 1-3 amplicons or one abundant fixed-length RNA). Exact u64 counts
    // make eff_ov and eff_ctx strictly invariant under (R1, R2) <-> (rc(R1), rc(R2)).
    struct SideHist {
        vector<u64> ov, ctx;
        u64 n = 0;
        SideHist() : ov(65536, 0), ctx(65536, 0) {}
        void add(u32 o, u32 c) { ++ov[o]; ++ctx[c]; ++n; }
        bool is_adapter() const {
            if (n < 8) return false;
            double sov = 0.0, sctx = 0.0;
            for (u64 x : ov)  if (x) sov  += (double)x * (double)x;
            for (u64 x : ctx) if (x) sctx += (double)x * (double)x;
            const double m2 = (double)n * (double)n;
            const double eff_ov  = sov  > 0.0 ? (m2 / sov)  : 0.0;
            const double eff_ctx = sctx > 0.0 ? (m2 / sctx) : 0.0;
            return eff_ov < 4.0 && eff_ctx >= 8.0;
        }
    };
    // Pool mate A and reverse-complemented mate B overhangs per side (3' and 5') so trimming
    // is strictly invariant under both all-RC and arbitrary per-pair R1/R2 swaps.
    SideHist h_3, h_5;

    auto classify=[&](const auto& model,const Reads& A,const Reads& B,
                      vector<u8>& whole,vector<int>& D,vector<Disagreements::Mask>& observed){
        const size_t N=A.n();whole.assign(N,0);D.assign(N,0);observed.resize(N);
        struct Pl {
            vector<u64> lo, hi, nn;
            void set(const u8* s, int L, bool rc) {
                const int w = L / 64 + 2;
                lo.assign(w, 0); hi.assign(w, 0); nn.assign(w, 0);
                for (int i = 0; i < L; ++i) {
                    u8 c = rc ? s[L - 1 - i] : s[i];
                    if (c > 3) { nn[i >> 6] |= 1ULL << (i & 63); continue; }
                    if (rc) c = 3 - c;
                    lo[i >> 6] |= (u64)(c & 1) << (i & 63);
                    hi[i >> 6] |= (u64)(c >> 1) << (i & 63);
                }
            }
            static u64 at(const vector<u64>& v, int s) {
                const int w = s >> 6, r = s & 63;
                const u64 x = w < (int)v.size() ? v[w] : 0;
                return r ? (x >> r) | (w + 1 < (int)v.size() ? v[w + 1] << (64 - r) : 0) : x;
            }
        };
        vector<std::exception_ptr> errs(cf.th);
#pragma omp parallel num_threads(cf.th)
        {
            const int tid = wpe_tid();
            Pl a, b;
#pragma omp for schedule(static)
            for (size_t i = 0; i < N; ++i) {
                if (errs[tid]) continue;
                try {
                    const int La = A.len(i), Lb = B.len(i);
                    if (!La || !Lb) continue;
                    a.set(A.p(i), La, false);
                    b.set(B.p(i), Lb, true);
                    const double pick=std::log((double)all*((double)La+Lb-1.));
                    int bd=0,be=0,bm=0,bu=0,ok=0;
                    for (int d = -(Lb - 1); d < La; ++d) {
                        const int sa = std::max(0, d), sb = std::max(0, -d), m = std::min(La - sa, Lb - sb);
                        if (m*std::log(4.)<=pick) continue;
                        int e = 0, u = 0;
                        for (int z = 0; z < m; z += 64) {
                            const u64 k = m - z >= 64 ? ~0ULL : (1ULL << (m - z)) - 1;
                            const u64 nn = (Pl::at(a.nn, sa + z) | Pl::at(b.nn, sb + z)) & k;
                            e += popcnt64_portable(((Pl::at(a.lo, sa + z) ^ Pl::at(b.lo, sb + z)) |
                                                    (Pl::at(a.hi, sa + z) ^ Pl::at(b.hi, sb + z))) &
                                                   k & ~nn);
                            u += popcnt64_portable(nn);
                            if (4LL*e>=3LL*m) break;
                        }
                        if(!model.accept(A.p(i)+sa,B.p(i)+Lb-1-sb,m,m-u,e,pick))continue;
                        bd=d;be=e;bm=m;bu=u;
                        if(++ok>1)break;
                    }
                    if(ok!=1)continue;
                    whole[i] = 1;
                    D[i] = bd;
                    observed[i]={bm-bu,be};
                } catch (...) { errs[tid] = std::current_exception(); }
            }
        }
        for (auto& e : errs) if (e) std::rethrow_exception(e);
    };
    auto extent=[](const Reads& A,const Reads& B){
        int ml=0;
        for(size_t i=0;i<A.n();++i)ml=std::max(ml,std::max(A.len(i),B.len(i)));
        return ml;
    };
    raw.scan([&](Reads& A, Reads& B, vector<u8>& whole) {
        const size_t N=A.n();vector<int> D;vector<Disagreements::Mask> observed;
        classify(PairedCode(extent(A,B)),A,B,whole,D,observed);
        auto pack8_fwd = [](const u8* s, int pos, u32& out) -> bool {
            u32 x = 0;
            for (int z = pos; z < pos + 8; ++z) {
                if (s[z] > 3) return false;
                x = (x << 2) | s[z];
            }
            out = x;
            return true;
        };
        auto pack8_rc = [](const u8* s, int L, int pos, u32& out) -> bool {
            u32 x = 0;
            for (int z = pos; z < pos + 8; ++z) {
                u8 c = s[L - 1 - z];
                if (c > 3) return false;
                x = (x << 2) | (3 - c);
            }
            out = x;
            return true;
        };
        for (size_t i = 0; i < N; ++i) {
            if (!whole[i]) continue;
            channel.observe(A,B,i,D[i],observed[i]);
            const int La = A.len(i), Lb = B.len(i), d = D[i];
            const u8 *a = A.p(i), *b = B.p(i);
            u32 ov = 0, ctx = 0;
            if (d + Lb >= 8 && La >= d + Lb + 8 && pack8_fwd(a, d + Lb, ov) && pack8_fwd(a, d + Lb - 8, ctx))
                h_3.add(ov, ctx);
            if (d <= -8 && Lb >= -d + 8 && pack8_rc(b, Lb, -d - 8, ov) && pack8_rc(b, Lb, -d, ctx))
                h_3.add((u32)rcbits(ov, 8), (u32)rcbits(ctx, 8));
            if (d >= 8 && d + 8 <= La && pack8_fwd(a, d - 8, ov) && pack8_fwd(a, d, ctx))
                h_5.add(ov, ctx);
            if (d + Lb >= La + 8 && La - d >= 8 && pack8_rc(b, Lb, La - d, ov) && pack8_rc(b, Lb, La - d - 8, ctx))
                h_5.add((u32)rcbits(ov, 8), (u32)rcbits(ctx, 8));
        }
    });

    const bool trim_3 = h_3.is_adapter();
    const bool trim_5 = h_5.is_adapter();

    // The pilot's measured base count determines the existing coverage
    // fallback. Each disagreement is shared by the two measured copies.
    const double rate=channel.rate();
    lib.ov_bases = channel.bases;
    if (lib.ov_bases >= 10000) {
        lib.eps_est = std::clamp(0.5 * rate, 0.0005, 0.05);
    } else {
        lib.eps_est = cf.eps_est;
    }

    raw.scan([&](Reads& A, Reads& B, vector<u8>& whole) {
        const size_t N=A.n();vector<int> D;vector<Disagreements::Mask> observed;
        classify(LibraryCode(extent(A,B),rate),A,B,whole,D,observed);
        auto bounds_of = [&](size_t i) -> pair<int, int> {
            const int d = D[i], La = A.len(i), Lb = B.len(i);
            const int lo = (d < 0) ? (trim_3 ? 0 : d) : ((d > 0 && trim_5) ? d : 0);
            const int hi = (d + Lb < La) ? (trim_3 ? (d + Lb) : La) : ((d + Lb > La && trim_5) ? La : (d + Lb));
            return {lo, hi};
        };
        Reads A2, B2;
        A2.off.resize(N + 1);
        B2.off.resize(N + 1);
        for (size_t i = 0; i < N; ++i) {
            int len_a = A.len(i);
            if (whole[i]) {
                auto [lo, hi] = bounds_of(i);
                if (hi <= lo) whole[i] = 0;
                else len_a = hi - lo;
            }
            A2.off[i + 1] = A2.off[i] + (u64)len_a;
            B2.off[i + 1] = B2.off[i] + (u64)(whole[i] ? 0 : B.len(i));
        }
        A2.b.resize(A2.off[N]);
        B2.b.resize(B2.off[N]);
        vector<std::exception_ptr> errs(cf.th);
#pragma omp parallel for schedule(static) num_threads(cf.th)
        for (size_t i = 0; i < N; ++i) {
            const int tid = wpe_tid();
            if (errs[tid]) continue;
            try {
                const int La = A.len(i), Lb = B.len(i);
                const u8 *a = A.p(i), *b = B.p(i);
                if (!whole[i]) {
                    if (La) std::copy_n(a, La, A2.b.begin() + A2.off[i]);
                    if (Lb) std::copy_n(b, Lb, B2.b.begin() + B2.off[i]);
                    continue;
                }
                u8* o = A2.b.data() + A2.off[i];
                const u8* qa = A.q.data() + A.off[i];
                const u8* qb = B.q.data() + B.off[i];
                const int d = D[i];
                auto [lo, hi] = bounds_of(i);
                for (int p = lo; p < hi; ++p) {
                    u8 x = 4, y = 4, u = 0, v = 0;
                    if (p >= 0 && p < La) { x = a[p]; u = qa[p]; }
                    if (p >= d && p < d + Lb) {
                        const int bi = Lb - 1 - (p - d);
                        y = b[bi];
                        if (y < 4) y = 3 - y;
                        v = qb[bi];
                    }
                    u8& dst = o[p - lo];
                    if (x == y || y > 3) dst = x;
                    else if (x > 3) dst = y;
                    else dst = u > v ? x : v > u ? y : 4;
                }
            } catch (...) { errs[tid] = std::current_exception(); }
        }
        for (auto& e : errs) if (e) std::rethrow_exception(e);
        lib.append(A2, B2, whole);
    });
}

static inline bool informative(u64 x, double mininfo) {
    static const array<double, 40> LF = [] {
        array<double, 40> f{};
        for (int i = 2; i < 40; ++i) f[i] = f[i - 1] + std::log((double)i) / std::log(4.0);
        return f;
    }();
    int c[4] = {0, 0, 0, 0};
    u64 y = x, seen = 0;
    for (int j = 0; j < K; ++j) {
        ++c[y & 3];
        if (j + 2 < K) seen |= 1ULL << (y & 63);
        y >>= 2;
    }
    if (popcnt64_portable(seen) + 2 < mininfo) return false;
    return LF[K] - LF[c[0]] - LF[c[1]] - LF[c[2]] - LF[c[3]] >= mininfo;
}

// Universal, zero-period-cutoff sequence-novelty invariant:
// Any genuine transcript of length >= minlen (including tandem-domain genes like UBB/UBC with unique UTRs)
// carries at least (minlen - K + 1) distinct canonical K-mers, and either >= (minlen - K + 1) single-copy
// K-mers or >= 50% distinct K-mers overall. Pure cyclic tandem repeats of ANY period p >= 1 unrolled around
// a graph cycle violate this invariant with zero period cap.
static inline bool has_unique_transcript_span(const string& s, int minlen) {
    const int L = (int)s.size();
    const size_t min_k = (size_t)std::max(1, minlen - K + 1);
    if (L < minlen) return false;
    vector<pair<u64, u32>> km;
    km.reserve((size_t)(L - K + 1));
    u64 f = 0;
    int valid = 0;
    for (int i = 0; i < L; ++i) {
        const u8 b = BASE_LUT[(unsigned char)s[(size_t)i]];
        if (b > 3) { valid = 0; continue; }
        f = ((f << 2) | b) & KM;
        if (++valid >= K) {
            const u64 rc = rcbits(f, K);
            km.push_back({f < rc ? f : rc, (u32)(i - K + 1)});
        }
    }
    const size_t total = km.size();
    if (total < min_k) return false;
    std::sort(km.begin(), km.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    vector<u8> is_once((size_t)(L - K + 1), 0);
    size_t uniq = 0;
    for (size_t i = 0; i < total;) {
        size_t j = i + 1;
        while (j < total && km[j].first == km[i].first) ++j;
        ++uniq;
        if (j == i + 1) is_once[km[i].second] = 1;
        i = j;
    }
    if (uniq < min_k) return false;
    if (2 * uniq >= total) return true;
    // Allow genuine tandem-domain genes (e.g. polyubiquitin UBB/UBC) that carry a contiguous
    // single-copy flank/UTR span of at least minlen bp (not isolated error SNPs inside a cycle).
    size_t cur = 0, best_run = 0;
    for (u8 o : is_once) {
        if (o) { if (++cur > best_run) best_run = cur; }
        else cur = 0;
    }
    return best_run >= min_k;
}

namespace words {

constexpr int bits = 2 * K;
constexpr int shard_bits = 9;
constexpr size_t shards = 1UL << shard_bits;
constexpr u64 mul = 0x9e3779b97f4a7c15ULL;

constexpr u64 order(u64 k) { return ((k ^ (k >> K)) * mul) & KM; }
constexpr u64 original(u64 h) {
    constexpr u64 inv = [] {
        u64 r = 1;
        for (int i = 1; i < bits; i *= 2) r *= 2 - mul * r;
        return r;
    }();
    u64 x = (h * inv) & KM;
    return x ^ (x >> K);
}
static_assert(original(order(KM)) == KM);

static inline size_t bank(u64 h) { return (size_t)(h >> (bits - shard_bits)); }

struct Encoder {
    vector<vector<u8>> bin{shards};
    vector<u64> labels;
    array<u64, shards> last{};
    u64 molecule = 0;
    double mininfo = 11.5;
    bool stranded = false;
    static constexpr int sub = K / 2, window = K - sub + 1;
    static constexpr u64 mask = (1ULL << (2 * sub)) - 1;

    static u64 word(const u8* s) {
        u64 x = 0;
        for (int j = 0; j < K; ++j) x = (x << 2) | s[j];
        return x;
    }
    void group(const u8* s, int len) {
        const int n = len - K + 1;
        if (n <= 0) return;
        int first = 0, limit = n;
        while (first < n && !informative(stranded ? word(s + first) : canon(word(s + first)), mininfo)) ++first;
        while (limit > first + 1 && !informative(stranded ? word(s + limit - 1) : canon(word(s + limit - 1)), mininfo)) --limit;
        if (first >= n) limit = 0;
        labels.resize((size_t)(len - sub + 1));
        u64 v = 0;
        for (int i = 0; i < sub - 1; ++i) v = (v << 2) | s[i];
        for (int i = 0; i <= len - sub; ++i) {
            v = ((v << 2) | s[i + sub - 1]) & mask;
            labels[(size_t)i] = mix(stranded ? v : std::min(v, rcbits(v, sub)));
        }
        auto bucket = [&](int i) {
            u64 h = labels[(size_t)i];
            for (int j = 1; j < window; ++j) h = std::min(h, labels[(size_t)(i + j)]);
            return (size_t)(h & (shards - 1));
        };
        for (int i = 0; i < n;) {
            const size_t p = bucket(i);
            const bool vote = (first <= i && i < limit);
            int j = i + 1, until = i < first ? first : vote ? limit : n;
            while (j < until && j - i <= UINT8_MAX && bucket(j) == p) ++j;
            const int end = j + K - 1;
            const u8 left = i ? s[i - 1] : 4, right = end < len ? s[end] : 4;
            auto& out = bin[p];
            size_t z = out.size();
            out.resize(z + 2 + (size_t)(end - i + 3) / 4);
            out[z++] = (u8)(j - i - 1);
            out[z++] = (u8)(((last[p] != molecule) << 7) | (vote << 6) | (left << 3) | right);
            last[p] = molecule;
            int a = i;
            for (; a + 4 <= end; a += 4)
                out[z++] = (u8)(s[a] | (s[a + 1] << 2) | (s[a + 2] << 4) | (s[a + 3] << 6));
            for (; a < end; ++a) out[z] |= (u8)(s[a] << (2 * ((a - i) % 4)));
            i = j;
        }
    }
    void record(const u8* s, int n) {
        for (int i = 0; i < n;) {
            if (s[i] > 3) { ++i; continue; }
            int j = i + 1;
            while (j < n && s[j] < 4) ++j;
            group(s + i, j - i);
            i = j;
        }
    }
    void record_rc(const u8* s, int n, vector<u8>& tmp) {
        if (n <= 0) return;
        tmp.resize((size_t)n);
        for (int i = 0; i < n; ++i) {
            u8 c = s[n - 1 - i];
            tmp[(size_t)i] = c < 4 ? (u8)(3 - c) : (u8)4;
        }
        record(tmp.data(), n);
    }
};

struct Page { u64 byte; size_t n; };
struct Runs {
    vector<vector<Page>> pages{shards};
    Scratch file;
    u64 bytes = 0;
    explicit Runs(const string& tmp_dir = "") : file(tmp_dir) {}
    void write(Library& lib, const Cfg& cf) {
        const bool str = cf.is_stranded();
        vector<Encoder> enc(cf.th);
        for (auto& e : enc) { e.mininfo = cf.mininfo; e.stranded = str; }
        vector<vector<u8>> rc_tmp(cf.th);
        lib.scan([&](const Reads& a, const Reads& b, const vector<u8>& whole) {
            vector<std::exception_ptr> errs(cf.th);
#pragma omp parallel for schedule(static) num_threads(cf.th)
            for (size_t i = 0; i < a.n(); ++i) {
                const int tid = wpe_tid();
                if (errs[tid]) continue;
                try {
                    auto& e = enc[tid];
                    ++e.molecule;
                    e.record(a.p(i), a.len(i));
                    if (!whole[i] && b.len(i) > 0) {
                        if (str) e.record_rc(b.p(i), b.len(i), rc_tmp[tid]);
                        else e.record(b.p(i), b.len(i));
                    }
                } catch (...) { errs[tid] = std::current_exception(); }
            }
            for (auto& er : errs) if (er) std::rethrow_exception(er);
            for (size_t p = 0; p < shards; ++p) {
                u64 at = bytes;
                for (auto& e : enc) {
                    auto& v = e.bin[p];
                    file.put(v.data(), v.size());
                    bytes += v.size();
                    v.clear();
                }
                if (at != bytes) pages[p].push_back({at, (size_t)(bytes - at)});
            }
        });
        file.flush();
    }
};

struct Entry {
    u64 data = ~0ULL;
    u32 count = 0, last = 0;
    u64 key() const { return data >> 8; }
};

struct Bin {
    vector<Entry> rows;
    size_t used = 0;
    u32 stamp = 0;
    bool stranded = false;
    Entry& place(u64 h) {
        const size_t mask = rows.size() - 1;
        size_t p = (size_t)(mix(h) & mask);
        while (rows[p].data != ~0ULL && rows[p].key() != h) p = (p + 1) & mask;
        return rows[p];
    }
    void grow() {
        vector<Entry> larger(rows.empty() ? 64 : 2 * rows.size());
        rows.swap(larger);
        for (auto& r : larger) if (r.data != ~0ULL) place(r.key()) = r;
    }
    void decode(const vector<u8>& bytes) {
        for (size_t i = 0; i < bytes.size();) {
            const int len = bytes[i++] + K;
            const u8 flags = bytes[i++];
            if (flags & 128) {
                if (++stamp == 0) {
                    for (auto& r : rows) r.last = 0;
                    ++stamp;
                }
            }
            const u8* seq = bytes.data() + i;
            i += (size_t)(len + 3) / 4;
            auto base = [&](int j) { return (seq[j >> 2] >> (2 * (j & 3))) & 3; };
            u64 x = 0;
            for (int j = 0; j < K - 1; ++j) x = (x << 2) | base(j);
            for (int j = K - 1; j < len; ++j) {
                x = ((x << 2) | base(j)) & KM;
                u64 h;
                bool fwd = true;
                if (stranded) {
                    h = order(x);
                } else {
                    u64 rc = rcbits(x, K);
                    fwd = (x < rc);
                    h = order(fwd ? x : rc);
                }
                if (used * 4 >= rows.size() * 3) grow();
                Entry& e = place(h);
                if (e.data == ~0ULL) { e.data = h << 8; ++used; }
                if ((flags & 64) && e.last != stamp) {
                    if (e.count == UINT32_MAX) throw std::overflow_error("more than 2^32-1 molecules at one word");
                    ++e.count;
                    e.last = stamp;
                }
                int a = j + 1 == len ? (flags & 7) : base(j + 1);
                int b = j < K ? ((flags >> 3) & 7) : base(j - K);
                a = a < 4 ? (1 << a) : 0;
                if (stranded) {
                    b = b < 4 ? (1 << b) : 0;
                    e.data |= (u64)(a | (b << 4));
                } else {
                    b = b < 4 ? (1 << (3 - b)) : 0;
                    e.data |= (u64)(fwd ? (a | (b << 4)) : (b | (a << 4)));
                }
            }
        }
    }
    void reduce(const Runs& runs, size_t j) {
        for (auto& r : rows) r = {};
        stamp = 0;
        used = 0;
        vector<u8> tmp;
        for (auto& page : runs.pages[j]) {
            tmp.resize(page.n);
            runs.file.read_at(page.byte, tmp.data(), tmp.size());
            decode(tmp);
        }
    }
};

static inline unsigned residual(size_t n) {
    return bits - std::max<unsigned>(shard_bits, (unsigned)std::bit_width(n / 8));
}

struct Fields {
    vector<u8> bytes;
    unsigned width = 0;
    size_t n = 0;
    u64 mask = 0;
    size_t size() const { return n; }
    void allocate(size_t count, unsigned w, size_t banks = 1) {
        if (!w || w > 64) throw std::overflow_error("invalid packed field width");
        n = count;
        mask = ~u64(0) >> (64 - w);
        width = w + 7 <= 64 ? w : 64;
        bytes.assign((n * width + 7) / 8 + banks * sizeof(u64), 0);
    }
    static u64 little(u64 x) {
        if constexpr (std::endian::native == std::endian::big) return bswap64_portable(x);
        return x;
    }
    u64 read(size_t i, size_t bank_idx = 0) const {
        size_t bit = i * width;
        u64 x;
        std::memcpy(&x, bytes.data() + (bit >> 3) + bank_idx * sizeof(u64), sizeof(x));
        return (little(x) >> (bit & 7)) & mask;
    }
    void write(size_t i, u64 x, size_t bank_idx = 0) {
        size_t bit = i * width;
        u8* p = bytes.data() + (bit >> 3) + bank_idx * sizeof(u64);
        u64 a;
        std::memcpy(&a, p, sizeof(a));
        a |= little((x & mask) << (bit & 7));
        std::memcpy(p, &a, sizeof(a));
    }
};

template <class T>
struct Partition {
    Scratch file;
    vector<vector<Page>> pages{shards};
    u64 written = 0;
    explicit Partition(const string& tmp_dir = "") : file(tmp_dir) {}
    void put(size_t bank_idx, const T* data, size_t n) {
        if (!n) return;
        pages[bank_idx].push_back({written, n});
        file.put(data, n);
        written += n * sizeof(T);
    }
};

template <class T, class Write>
static void gather(const vector<std::unique_ptr<Partition<T>>>& parts, int th, vector<u32>& start,
                   Fields& data, unsigned& low, unsigned payload, Write write) {
    vector<size_t> boundary(shards + 1, 0);
    for (const auto& xp : parts)
        for (size_t i = 0; i < shards; ++i)
            for (auto r : xp->pages[i]) boundary[i + 1] += r.n;
    std::partial_sum(boundary.begin(), boundary.end(), boundary.begin());
    const size_t n = boundary.back();
    if (n > UINT32_MAX) throw std::overflow_error("word rank exceeds 32 bits");
    low = residual(n);
    data.allocate(n, low + payload, shards);
    const size_t N = size_t(1) << (bits - low);
    start.assign(N + 1, 0);
    start.back() = (u32)n;
    const size_t span = N / shards;
    vector<std::exception_ptr> errors(th);
#pragma omp parallel num_threads(th)
    {
        const int id = wpe_tid();
        vector<T> rows;
#pragma omp for schedule(dynamic, 1)
        for (size_t p = 0; p < shards; ++p) {
            if (errors[id]) continue;
            try {
                rows.resize(boundary[p + 1] - boundary[p]);
                size_t at = 0;
                for (const auto& part : parts) {
                    for (auto run : part->pages[p]) {
                        part->file.read_at(run.byte, rows.data() + at, run.n);
                        at += run.n;
                    }
                }
                for (auto r : rows) ++start[(size_t)(r.key() >> low)];
                u32 j = (u32)boundary[p];
                for (size_t q = p * span; q < (p + 1) * span; ++q) start[q] = (j += start[q]);
                for (auto r : rows) write(p, --start[(size_t)(r.key() >> low)], r);
            } catch (...) { errors[id] = std::current_exception(); }
        }
    }
    for (auto& e : errors) if (e) std::rethrow_exception(e);
}

struct Table {
    unsigned low = 0;
    vector<u32> start;
    Fields key;
    vector<u8> count, edges;
    vector<pair<u32, u32>> more;
    size_t n() const { return key.size(); }
    u64 word(size_t pos) const {
        size_t p = (size_t)(std::upper_bound(start.begin(), start.end(), (u32)pos) - start.begin() - 1);
        return original(((u64)p << low) | key.read(pos, bank((u64)p << low)));
    }
    u32 find(u64 k) const {
        if (start.empty()) return UINT32_MAX;
        const u64 h = order(k);
        const u32 q = (u32)(h >> low);
        const u64 t = h & key.mask;
        const size_t bk = bank(h);
        for (u32 i = start[q]; i < start[q + 1]; ++i)
            if (key.read(i, bk) == t) return i;
        return UINT32_MAX;
    }
    u32 depth(u32 i) const {
        if (count[i]) return count[i];
        return std::lower_bound(more.begin(), more.end(), pair<u32, u32>{i, 0})->second;
    }
    void build(Library& lib, const Cfg& cf) {
        vector<std::unique_ptr<Partition<Entry>>> part(cf.th);
        for (int t = 0; t < cf.th; ++t) part[t] = std::make_unique<Partition<Entry>>(cf.tmp_dir);
        size_t m = 0;
        {
            Runs x(cf.tmp_dir);
            x.write(lib, cf);
            vector<std::exception_ptr> errors(cf.th);
#pragma omp parallel num_threads(cf.th) reduction(+ : m)
            {
                const int id = wpe_tid();
                Bin b;
                b.stranded = cf.is_stranded();
                vector<Entry> sorted;
#pragma omp for schedule(dynamic, 1)
                for (size_t p = 0; p < shards; ++p) {
                    if (errors[id]) continue;
                    try {
                        b.reduce(x, p);
                        array<size_t, shards + 1> end{};
                        for (const auto& e : b.rows) if (e.count) ++end[bank(e.key())];
                        std::partial_sum(end.begin(), end.end(), end.begin());
                        sorted.resize(end.back());
                        m += sorted.size();
                        for (const auto& e : b.rows) if (e.count) sorted[--end[bank(e.key())]] = e;
                        for (size_t j = 0; j < shards; ++j)
                            if (end[j + 1] > end[j]) part[id]->put(j, sorted.data() + end[j], end[j + 1] - end[j]);
                    } catch (...) { errors[id] = std::current_exception(); }
                }
            }
            for (auto& er : errors) if (er) std::rethrow_exception(er);
        }
        if (m > UINT32_MAX) throw std::overflow_error("word rank exceeds 32 bits");
        for (auto& x : part) x->file.flush();
        count.assign(m, 0);
        edges.assign(m, 0);
        vector<vector<pair<u32, u32>>> high(shards);
        gather(part, cf.th, start, key, low, 0, [&](size_t p, u32 i, const Entry& r) {
            key.write(i, r.key(), p);
            if (r.count > UINT8_MAX) high[p].emplace_back(i, r.count);
            else count[i] = (u8)r.count;
            edges[i] = (u8)r.data;
        });
        for (auto& v : high) {
            std::sort(v.begin(), v.end());
            more.insert(more.end(), v.begin(), v.end());
        }
    }
};

}  // namespace words

struct Law {
    struct Cl {
        int lo, hi;
        vector<pair<double, double>> c;
        double rho = 0.0, slope = 0.0;
    };
    vector<Cl> v;
    double preal(double n, double N) const {
        if (QUARTER * n > N || v.empty()) return 1.0;
        const Cl* q = nullptr;
        for (const auto& x : v) {
            if (n <= x.hi) { q = &x; break; }
        }
        if (!q) {
            q = &v.back();
            N *= q->hi / std::max(1.0, n);
        }
        if (q->c.empty()) return 1.0;
        auto it = std::upper_bound(q->c.begin(), q->c.end(), N,
                                   [](double a, const pair<double, double>& b) { return a < b.first; });
        double r = (it == q->c.begin()) ? q->c.front().second : (it - 1)->second;
        if (it != q->c.begin() && it != q->c.end()) {
            auto a = it - 1;
            if (a->first > 0.0 && it->first > a->first && a->second > 0.0 && it->second > 0.0) {
                double t = std::log(N / a->first) / std::log(it->first / a->first);
                r = a->second * std::pow(it->second / a->second, t);
            } else if (a->first > 0.0 && it->first > a->first) {
                double t = std::log(N / a->first) / std::log(it->first / a->first);
                r = a->second + t * (it->second - a->second);
            }
        }
        r = std::max(r, q->rho + q->slope * N);
        if (!(r > 0.0) || !std::isfinite(r)) return 1.0;
        double out = q->rho / r;
        if (!std::isfinite(out)) return 1.0;
        return std::clamp(out, 0.0, 1.0);
    }
};

struct LawTable {
    static int bin(double N) { return (int)(4.0 * std::log2(std::max(1.0, N))); }
    std::map<int, std::map<int, double>> e;
    std::map<int, pair<double, double>> T;
    void event(int n, double N) {
        if (n >= 1 && QUARTER * n <= N) ++e[n][bin(N)];
    }
    void expose(double N, double sites = 1.0) {
        auto& t = T[bin(N)];
        t.first += sites;
        t.second += N * sites;
    }
    Law fit(double per) const {
        Law G;
        int lo = 1;
        vector<int> ns;
        for (const auto& x : e) ns.push_back(x.first);
        size_t i = 0;
        while (i < ns.size()) {
            double t = 0.0;
            size_t j = i;
            while (j < ns.size() && t < 6.0 * per) {
                for (const auto& y : e.at(ns[j])) t += y.second;
                ++j;
            }
            if (t < 6.0 * per) break;
            const int hi = ns[j - 1];
            std::map<int, double> ev;
            for (size_t z = i; z < j; ++z)
                for (const auto& y : e.at(ns[z])) ev[y.first] += y.second;
            struct B { double k, s, d; };
            vector<B> g;
            for (const auto& y : T) {
                if (y.second.first <= 0.0) continue;
                if (y.second.second / y.second.first < QUARTER * hi) continue;
                auto z = ev.find(y.first);
                g.push_back({z == ev.end() ? 0.0 : z->second, y.second.first, y.second.second});
            }
            if (g.size() < 2) break;
            vector<B> p;
            vector<int> wide;
            for (const auto& x : g) {
                p.push_back(x);
                wide.push_back(1);
                while (p.size() > 1 && p[p.size() - 2].k * p.back().s >= p.back().k * p[p.size() - 2].s) {
                    B q = p.back();
                    int w = wide.back();
                    p.pop_back();
                    wide.pop_back();
                    p.back().k += q.k;
                    p.back().s += q.s;
                    p.back().d += q.d;
                    wide.back() += w;
                }
            }
            Law::Cl q{lo, hi, {}};
            for (const auto& x : p) q.c.push_back({x.d / x.s, x.k / x.s});
            double k0 = 0.0, s0 = 0.0;
            size_t m0 = 0;
            while (m0 < g.size() && (m0 < 2 || k0 < per)) {
                k0 += g[m0].k;
                s0 += g[m0].s;
                ++m0;
            }
            size_t m = m0, at = 0;
            {
                size_t z = 0;
                const double base_rate = (s0 > 0.0) ? (3.0 * k0 / s0) : 0.0;
                for (size_t y = 0; y < p.size(); ++y) {
                    if (p[y].s > 0.0 && p[y].k / p[y].s <= base_rate) at = z + (size_t)wide[y];
                    z += (size_t)wide[y];
                }
            }
            m = std::max(m, at);
            double S = 0.0, D = 0.0, k = 0.0;
            for (size_t z = 0; z < m; ++z) {
                S += g[z].s;
                D += g[z].d;
                k += g[z].k;
            }
            if (S <= 0.0 || D <= 0.0 || k <= 0.0) {
                q.rho = 0.0; q.slope = 0.0;
                G.v.push_back(std::move(q));
                lo = hi + 1;
                i = j;
                continue;
            }
            double r = 0.5 * k / S, c = 0.5 * k / D;
            for (int it = 0; it < 5000; ++it) {
                double a = 0.0, d = 0.0;
                for (size_t z = 0; z < m; ++z) {
                    double N = g[z].d / g[z].s;
                    double den = r + c * N;
                    double f = den > 0.0 ? (r / den) : 0.5;
                    a += g[z].k * f;
                    d += g[z].k * (1.0 - f);
                }
                double r2 = a / S, c2 = d / D;
                bool ok = std::abs(r2 - r) <= 1e-8 * r + 1e-15 && std::abs(c2 - c) <= 1e-8 * c + 1e-15;
                r = r2; c = c2;
                if (ok) break;
            }
            q.rho = r; q.slope = c;
            G.v.push_back(std::move(q));
            lo = hi + 1;
            i = j;
        }
        return G;
    }
};

static inline double digamma(double x) {
    double r = 0.0;
    while (x < 6.0) { r -= 1.0 / x; x += 1.0; }
    const double y = 1.0 / (x * x);
    return r + std::log(x) - 0.5 / x - y * (1.0 / 12.0 - y * (1.0 / 120.0 - y / 252.0));
}

static inline double diversity(double C, int T) {
    if (T <= 1) return 0.0;
    static thread_local std::unordered_map<u64, float> memo;
    const u64 key = ((u64)std::llround(std::clamp(C, 0.0, 1e11)) << 24) | (u64)std::min(T, (1 << 24) - 1);
    auto it = memo.find(key);
    if (it != memo.end()) return it->second;
    double lo = -14.0, hi = 30.0;
    for (int i = 0; i < 40; ++i) {
        const double m = 0.5 * (lo + hi), a = std::exp(m);
        if (a * (digamma(a + C + 1.0) - digamma(a)) < (double)T) lo = m;
        else hi = m;
    }
    const double a = std::exp(0.5 * (lo + hi));
    if (memo.size() > 1000000) memo.clear();
    memo[key] = (float)a;
    return (float)a;
}

}  // namespace wpe
