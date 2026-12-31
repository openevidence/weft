// What all parts use
#pragma once
#include <zlib.h>
#include <cstdarg>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace weft::rg {
#ifndef _OPENMP
static inline int omp_get_thread_num() {
    return 0;
}
#endif
using std::array;
using std::pair;
using std::string;
using std::tuple;
using std::vector;
typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;
typedef uint16_t u16;
typedef uint8_t u8;

#ifndef SALT
#define SALT 0  // another number divides the sample and the genome into other parts; only for tests
#endif

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline bool verbose() {
    static const bool v = std::getenv("WEFT_REF_VERBOSE") != nullptr;
    return v;
}
static inline double& began() {
    static double t = now();
    return t;
}
#define WEFT_RG_LOG(...)                                   \
    do {                                                   \
        if (weft::rg::verbose()) {                         \
            fprintf(stderr, "[%6.1fs] ", now() - began()); \
            fprintf(stderr, __VA_ARGS__);                  \
            fputc('\n', stderr);                           \
        }                                                  \
    } while (0)
#ifndef LOG
#define LOG(...) WEFT_RG_LOG(__VA_ARGS__)
#endif

enum Error { CANNOT_OPEN = -2, CANNOT_WRITE = -3, BROKEN = -4, NO_STRAND = -7 };
struct Fail : std::runtime_error {
    int code;
    Fail(const string& s, int c) : std::runtime_error(s), code(c) {}
};
[[noreturn]] static inline void fail(const string& s, int code = BROKEN) {
    throw Fail(s, code);
}
// fn(i) for every i below n, by several threads, each of which takes the next one. No exception can leave a parallel
// loop by itself: the first one is kept, and thrown again after it
template <class Fn>
static void each_of(size_t n, int th, Fn fn) {
    (void)th;
    std::exception_ptr first;
    std::atomic<bool> stop{false};
#pragma omp parallel for schedule(dynamic, 1) num_threads(th)
    for (size_t i = 0; i < n; ++i) {
        if (stop) continue;
        try {
            fn(i);
        } catch (...) {
#pragma omp critical(first)
            if (!first) first = std::current_exception();
            stop = true;
        }
    }
    if (first) std::rethrow_exception(first);
}
template <class Fn>
static void in_pieces(size_t n, size_t size, int th, Fn fn) {  // the same with fn(from, to), so many at a time
    each_of((n + size - 1) / size, th, [&](size_t k) { fn(k * size, std::min(n, (k + 1) * size)); });
}
// What a thread keeps from one use to the next: one of each type. At the end of a run all of it is freed
class Own {
    static vector<void (*)()>& all() {
        static thread_local vector<void (*)()> v;
        return v;
    }

  public:
    template <class T>
    static T& the() {
        static thread_local std::unique_ptr<T> x;
        if (!x) x.reset(new T()), all().push_back([] { x.reset(); });
        return *x;
    }
    static void free(int th) {
        (void)th;
#pragma omp parallel num_threads(th)
        {
            for (auto f : all()) f();
            vector<void (*)()>().swap(all());
        }
    }
};
// Memory that is free goes back to the system: large pieces at once, and small ones between two steps
static inline void tidy() {
#ifdef __GLIBC__
    static const bool large = mallopt(M_MMAP_THRESHOLD, 128 * 1024);
    (void)large;
    malloc_trim(0);
#endif
}
static inline u64 mix(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
// the logarithm of the gamma function above zero, and its first two derivatives
static double log_gamma(double x) {
    double r = 1;
    for (; x < 7; ++x) r *= x;
    const double y = 1 / (x * x);
    return (x - 0.5) * std::log(x) - x + 0.91893853320467274 +
           (1.0 / 12 - y * (1.0 / 360 - y * (1.0 / 1260 - y / 1680))) / x - std::log(r);
}
static double digamma(double x) {
    double r = 0;
    for (; x < 6; ++x) r -= 1 / x;
    const double y = 1 / (x * x);
    return r + std::log(x) - 0.5 / x - y * (1.0 / 12 - y * (1.0 / 120 - y / 252));
}
static double trigamma(double x) {
    double r = 0;
    for (; x < 6; ++x) r += 1 / (x * x);
    const double y = 1 / (x * x);
    return r + (1 + 0.5 / x + y * (1.0 / 6 - y * (1.0 / 30 - y / 42))) / x;
}
// Genes that lie close together are held out together: the part of the genome that a transcript belongs to, the same
// for the mirror image of the chromosome
static u8 part(const string& chrom, int size, int start, int end) {
    u64 h = 1469598103934665603ULL;
    for (char c : chrom) h = (h ^ (u8)c) * 1099511628211ULL;
    return mix(mix(h + start / 1000000) + mix(h + (size - end) / 1000000) + SALT) & 255;
}
// a sum that does not depend on the order of its terms
struct Sum {
    __int128 v = 0;
    void operator+=(double x) {
        const double whole = std::trunc(x);
        v += ((__int128)whole << 40) + (__int128)std::llrint((x - whole) * (1LL << 40));
    }
    operator double() const { return (double)v / (1LL << 40); }
};
struct Pool {  // neighbouring classes, from this one on
    int from;
    double n, all;
};
// n of all things of every class are so. Neighbours are put together until their share falls from one pool to the next: the
// likeliest shares that never rise
template <class At>
static vector<Pool> falling(int classes, At at) {
    vector<Pool> v;
    for (int k = 0; k < classes; ++k) {
        const pair<double, double> x = at(k);
        v.push_back({k, x.first, x.second});
        while (v.size() > 1 && v.end()[-2].n * v.back().all <= v.back().n * v.end()[-2].all) {
            const Pool p = v.back();
            v.pop_back(), v.back().n += p.n, v.back().all += p.all;
        }
    }
    return v;
}
typedef pair<int, int> Block;  // [start, end) on the chromosome
// sorts things by their key, which is not below a known one
template <class T>
static void radix(vector<T>& v, int low) {
    vector<T> o(v.size());
    for (int shift = 0; shift < 33; shift += 11) {
        vector<u32> n(2049, 0);
        for (auto& x : v) ++n[((u32)(key(x) - low) >> shift & 2047) + 1];
        if (*std::max_element(n.begin(), n.end()) == v.size()) continue;
        for (int i = 0; i < 2048; ++i) n[i + 1] += n[i];
        for (auto& x : v) o[n[(u32)(key(x) - low) >> shift & 2047]++] = x;
        v.swap(o);
    }
}
// how many elements of a sorted array are below x, looked for around the place of the last search
template <class T>
static size_t below(const vector<T>& v, T x, size_t& near) {
    const size_t n = v.size();
    size_t lo = 0, hi = n, step = 1;
    if (near < n && v[near] < x) {
        lo = near + 1;
        while (lo + step < n && v[lo + step] < x) lo += step + 1, step *= 2;
        hi = std::min(n, lo + step + 1);
    } else {
        hi = std::min(near, n);
        while (hi >= step && v[hi - step] >= x) hi -= step, step *= 2;
        lo = hi > step ? hi - step : 0;
    }
    return near = std::lower_bound(v.begin() + lo, v.begin() + hi, x) - v.begin();
}

}  // namespace weft::rg
