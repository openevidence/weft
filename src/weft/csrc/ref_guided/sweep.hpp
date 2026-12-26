// The depth along a chromosome, while blocks of molecules come by position: how many begin and how many end at every
// place. What lies before the begin of the last molecule is complete, and is handed on.
#pragma once
#include "sample.hpp"

namespace weft::rg {

class Sweep {
    static constexpr int SIZE = 1 << 16, MASK = SIZE - 1;  // so many places from the present one on are in arrays
    struct Change {
        int at, begin, end;
        bool operator<(const Change& o) const { return at > o.at; }  // the first one is the top of the heap
    };
    vector<int> begin, end;
    vector<u64> some;    // at which of them anything begins or ends
    size_t held = 0;     // the number of these
    vector<Change> far;  // the others, a heap
    int now = 0;
    void put(const Change& c) {
        if (c.at - now >= SIZE) {
            far.push_back(c);
            std::push_heap(far.begin(), far.end());
            return;
        }
        const int k = c.at & MASK;
        u64& w = some[k >> 6];
        if (!(w >> (k & 63) & 1)) w |= 1ULL << (k & 63), ++held;
        begin[k] += c.begin, end[k] += c.end;
    }

  public:
    Sweep() : begin(SIZE, 0), end(SIZE, 0), some(SIZE / 64, 0) {}
    void add(int from, int to, int many) { put({from, many, 0}), put({to, 0, many}); }
    template <class Fn>
    void up(int to, Fn fn) {  // hands on what begins and ends at all places before this one
        while (true) {
            for (; !far.empty() && far.front().at - now < SIZE; far.pop_back()) {
                std::pop_heap(far.begin(), far.end());
                put(far.back());
            }
            if (!held && !far.empty() && far.front().at < to) {
                now = far.front().at;
                continue;
            }
            int p = now;
            if (held) {
                const u64 w = some[(p & MASK) >> 6] >> (p & 63);
                if (w) {
                    p += std::countr_zero(w);
                } else {
                    for (p += 64 - (p & 63); !some[(p & MASK) >> 6];) p += 64;
                    p += std::countr_zero(some[(p & MASK) >> 6]);
                }
            }
            if (!held || p >= to) {
                now = std::max(now, to);
                return;
            }
            const int k = p & MASK, b = begin[k], e = end[k];
            begin[k] = end[k] = 0, some[k >> 6] &= ~(1ULL << (k & 63)), --held;
            now = p + 1;
            fn(p, b, e);
        }
    }
    // All molecules of a segment, by position: add tells the blocks of one, and fn is told what happens where. The
    // molecules that begin before a place are known when it is told
    template <class From, class Add, class Fn>
    static void over(From& M, Add add, Fn fn) {
        Sweep& W = Own::the<Sweep>();  // empty between two uses
        bool first = true;
        M.each([&](const Molecules& m, size_t i) {
            const int start = m[i][0].first;
            if (first)
                W.now = start, first = false;
            else
                W.up(start, fn);
            add(W, m, i);
        });
        if (!first) W.up(INT32_MAX, fn);
    }
};

}  // namespace weft::rg
