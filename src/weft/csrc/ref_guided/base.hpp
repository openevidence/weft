// What all parts use
#pragma once
#include <zlib.h>
#include <algorithm>
#include <bit>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <stdexcept>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace weft::rg {
#ifndef _OPENMP
static inline int omp_get_thread_num() { return 0; }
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

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline double& t0_ref() {
    static double v = 0;
    return v;
}
static inline bool verbose_log() {
    static const bool v = std::getenv("WEFT_REF_VERBOSE") != nullptr;
    return v;
}
#define WEFT_RG_LOG(...)                                      \
    do {                                                      \
        if (weft::rg::verbose_log()) {                        \
            fprintf(stderr, "[%6.1fs] ", now() - t0_ref());   \
            fprintf(stderr, __VA_ARGS__);                     \
            fputc('\n', stderr);                              \
        }                                                     \
    } while (0)
#ifndef LOG
#define LOG(...) WEFT_RG_LOG(__VA_ARGS__)
#endif
struct Fail : std::runtime_error {
    int code;
    Fail(const string& s, int c = -4) : std::runtime_error(s), code(c) {}
};
[[noreturn]] static inline void fail(const string& s, int code = -4) {
    throw Fail(s, code);
}
static inline u64 mix(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
// the derivative of the logarithm of the gamma function
static double digamma(double x) {
    double r = 0;
    for (; x < 6; ++x) r -= 1 / x;
    const double y = 1 / (x * x);
    return r + std::log(x) - 0.5 / x - y * (1.0 / 12 - y * (1.0 / 120 - y / 252));
}
typedef pair<int, int> Block;  // [start, end) on the chromosome
// sorts blocks by their begin, or numbers, that are not below a known one
static int key(const Block& b) {
    return b.first;
}
static int key(int x) {
    return x;
}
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

}  // namespace weft::rg
