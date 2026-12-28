// Molecules that UMIs tell apart. Reads of a cell with the same UMI come from one molecule if what they show can be
// parts of it; and those of a UMI that differs in one base from one with more reads come from the molecule of that one.
#pragma once
#include "sample.hpp"

namespace weft::rg {

class Umis {
    static constexpr int MUCH = 1 << 18;  // so many reads are looked at together
    struct View {                         // what reads show of a molecule, see Molecules
        vector<Block> b;
        vector<u8> right;
        int cut = 0;
        bool gap() const { return cut < (int)b.size(); }
        // the ends of its parts: left ones and right ones in turns
        int ends() const { return gap() ? 4 : 2; }
        int end(int k) const { return k & 1 ? b[k == 1 ? cut - 1 : b.size() - 1].second : b[k ? cut : 0].first; }
        u8 intron(int l, int r) const {  // the right bases beside it, or NONE
            for (int k = 0; k + 1 < (int)b.size(); ++k)
                if (k + 1 != cut && b[k].second == l && b[k + 1].first == r) return right[k];
            return NONE;
        }
    };
    static constexpr u8 NONE = Molecules::UNTOLD - 1;
    struct Molecule {
        u64 umi;
        u8 bases;
        u32 reads;
        View v;
        int doubt;
        u16 places;
        bool whole;
        u8 ends;
        Tail tail[4];
        bool gone = false;
        bool operator<(const Molecule& o) const {
            return std::tie(o.reads, bases, umi, v.b, v.cut) < std::tie(reads, o.bases, o.umi, o.v.b, o.v.cut);
        }
    };
    // What both show, if they can be parts of one molecule: they share some of an exon, each has the introns of the other
    // that its reads go over, and of the gaps between their exons all but one are introns
    static bool join(const View& a, const View& b, View& m) {
        bool meet = false;
        for (auto& x : a.b)
            for (auto& y : b.b) meet |= x.first < y.second && y.first < x.second;
        if (!meet) return false;
        for (int turn : {0, 1}) {
            const View &x = turn ? b : a, &y = turn ? a : b;
            const int n = y.b.size();
            for (int k = 0; k + 1 < (int)x.b.size(); ++k) {
                if (k + 1 == x.cut) continue;
                const int l = x.b[k].second, r = x.b[k + 1].first;
                for (auto& e : y.b)
                    if (e.first < r && l < e.second) return false;
                auto over = [&](int from, int to) { return from < to && y.b[from].first < r && l < y.b[to - 1].second; };
                if ((over(0, y.cut) || over(y.cut, n)) && y.intron(l, r) == NONE) return false;
            }
        }
        vector<Block> all = a.b;
        all.insert(all.end(), b.b.begin(), b.b.end());
        std::sort(all.begin(), all.end());
        m.b.clear();
        for (auto& x : all)
            if (m.b.size() && x.first <= m.b.back().second)
                m.b.back().second = std::max(m.b.back().second, x.second);
            else
                m.b.push_back(x);
        const int n = m.b.size();
        m.right.assign(n, Molecules::UNTOLD), m.cut = n;
        for (int k = 0; k + 1 < n; ++k) {
            const u8 x = a.intron(m.b[k].second, m.b[k + 1].first), y = b.intron(m.b[k].second, m.b[k + 1].first);
            if (x == NONE && y == NONE) {
                if (m.gap()) return false;
                m.cut = k + 1;
            } else {
                m.right[k] = x >= NONE ? y == NONE ? x : y : y >= NONE ? x : std::max(x, y);
            }
        }
        return true;
    }
    // One more part of a molecule, if it can be one. An end has the bases beyond it of a read that ends there
    static bool add(Molecule& m, const Molecule& o) {
        View v;
        if (!join(m.v, o.v, v)) return false;
        Tail tail[4];
        u8 ends = 0;
        int n = 0;
        for (int k = 0; k < v.ends(); ++k)
            for (const Molecule* x : {(const Molecule*)&m, &o}) {
                int z = 0;
                while (z < x->v.ends() && !((x->ends >> z & 1) && (z & 1) == (k & 1) && x->v.end(z) == v.end(k))) ++z;
                if (z == x->v.ends()) continue;
                ends |= 1 << k, tail[n++] = x->tail[std::popcount((unsigned)(x->ends & ((1 << z) - 1)))];
                break;
            }
        m.reads += o.reads, m.v = std::move(v), m.ends = ends;
        std::copy(tail, tail + 4, m.tail);
        m.doubt = std::min(m.doubt, o.doubt), m.places = std::min(m.places, o.places), m.whole |= o.whole;
        return true;
    }
    const Sample& S;
    const int c;
    Molecules N;  // the result
    void put(const View& v, int strand, const Molecule& m, u32 copies, u32 kinds, u32 cell, u64 salt) {
        const int n = v.b.size();
        u64 h = Molecules::content(v.b.data(), n, v.cut, strand, S.size[c]);
        if (salt) h = mix(h ^ salt);
        const int info = strand | (m.whole && !v.gap()) << 3 | (int)(h >> 61) << 4 | Molecules::bits(m.doubt);
        const Owner o{cell, copies};
        N.add(v.b.data(), v.right.data(), n, {v.cut, (u16)info, copies, kinds, m.places, m.ends}, m.tail, &o, 1);
    }
    Umis(const Sample& s, int chrom) : S(s), c(chrom), N(true) {}
    // The molecules of these reads
    Coded count(const Molecules& M) {
        struct Read {
            int strand;
            Owner o;
            u32 i;
        };
        vector<Read> v;
        for (size_t i = 0; i < M.size(); ++i)
            for (u32 k = M.whose[i]; k < M.whose[i + 1]; ++k)
                v.push_back({M.strand(i), M.owner[k], (u32)i});
        auto view = [&](u32 i) {
            const Block* b = M[i];
            const u8* r = &M.right[M.first[i]];
            return View{{b, b + M.blocks(i)}, {r, r + M.blocks(i)}, M.cut[i]};
        };
        std::sort(v.begin(), v.end(), [&](const Read& a, const Read& b) {
            const auto x = std::tie(a.strand, a.o), y = std::tie(b.strand, b.o);
            if (x < y || y < x) return x < y;
            if (a.i == b.i) return false;
            const Block *p = M[a.i], *q = M[b.i];
            const int n = M.blocks(a.i), m = M.blocks(b.i);
            if (n != m || !std::equal(p, p + n, q)) return std::lexicographical_compare(p, p + n, q, q + m);
            return std::tie(M.cut[a.i], a.i) < std::tie(M.cut[b.i], b.i);
        });
        auto molecule = [&](const Read& r) {
            const u32 i = r.i;
            Molecule m{r.o.umi, r.o.bases, r.o.n, view(i), M.doubt(i), M.places[i], M.whole(i), M.ends[i], {}};
            std::copy(M.tails(i), M.tails(i) + std::popcount(M.ends[i]), m.tail);
            return m;
        };
        vector<Molecule> x;
        for (size_t a = 0, b; a < v.size(); a = b) {
            const int strand = v[a].strand;
            const u32 cell = v[a].o.cell;
            const u64 name = cell ? S.cells->hash[cell] : 0;
            x.clear();
            for (b = a; b < v.size() && v[b].strand == strand && v[b].o.cell == cell;) {
                if (!v[b].o.bases) {  // without a UMI copies are no evidence
                    const Molecule m = molecule(v[b]);
                    put(m.v, strand, m, m.reads, 1, cell, name), ++b;
                    continue;
                }
                const size_t first = x.size(), e = b;
                for (; b < v.size() && v[b].strand == strand && !(v[e].o < v[b].o); ++b) {
                    const Molecule m = molecule(v[b]);
                    size_t k = first;
                    while (k < x.size() && !add(x[k], m)) ++k;
                    if (k == x.size()) x.push_back(m);
                }
            }
            // Partition x into disjoint overlapping genomic islands ([start, end) sweep-line
            // components — the exact collision domain of join()) so UMI MDL testing and
            // birthday-collision correction stay strictly local to each locus, independent
            // of unrelated genes elsewhere on the chromosome or Job splits at MUCH.
            std::sort(x.begin(), x.end(), [](const Molecule& u, const Molecule& w) {
                const int ul = u.v.b.empty() ? 0 : u.v.b.front().first;
                const int wl = w.v.b.empty() ? 0 : w.v.b.front().first;
                if (ul != wl) return ul < wl;
                const int ur = u.v.b.empty() ? 0 : u.v.b.back().second;
                const int wr = w.v.b.empty() ? 0 : w.v.b.back().second;
                if (ur != wr) return ur < wr;
                return u < w;
            });
            vector<Molecule> isl;
            for (size_t ia = 0, ib; ia < x.size(); ia = ib) {
                int max_end = x[ia].v.b.empty() ? 0 : x[ia].v.b.back().second;
                for (ib = ia + 1; ib < x.size(); ++ib) {
                    const int st = x[ib].v.b.empty() ? 0 : x[ib].v.b.front().first;
                    if (st >= max_end) break;
                    const int en = x[ib].v.b.empty() ? 0 : x[ib].v.b.back().second;
                    if (en > max_end) max_end = en;
                }
                isl.assign(x.begin() + (ptrdiff_t)ia, x.begin() + (ptrdiff_t)ib);
                std::sort(isl.begin(), isl.end());
                near(isl, S.wrong);
                // Per-island birthday-collision multiplicity correction (-ln(1 - f) / f) per UMI length,
                // distributed deterministically via cumulative rounding over canonical UMI order.
                std::array<u32, 33> alive{};
                for (const auto& m : isl)
                    if (!m.gone && m.bases < alive.size()) ++alive[m.bases];
                std::array<double, 33> mult{}, acc{};
                std::array<u64, 33> emitted{};
                for (int L = 1; L < (int)alive.size(); ++L) {
                    if (!alive[L]) continue;
                    const double space = std::pow(4.0, (double)std::min(L, 12));
                    const double f_occ = std::min((double)alive[L] / std::max(space, 1.0), 0.99);
                    mult[L] = (f_occ > 1e-6) ? (-std::log(1.0 - f_occ) / f_occ) : 1.0;
                }
                for (auto& m : isl) {
                    if (m.gone) continue;
                    u32 copies = 1;
                    if (m.bases > 0 && m.bases < alive.size()) {
                        acc[m.bases] += mult[m.bases];
                        const u64 target = (u64)std::llround(acc[m.bases]);
                        copies = (u32)std::max<u64>(1, target > emitted[m.bases] ? target - emitted[m.bases] : 1);
                        emitted[m.bases] += copies;
                    }
                    put(m.v, strand, m, copies, copies, cell, mix(name ^ mix(m.umi ^ (u64)m.bases << 56)));
                }
            }
        }
        return Coded(N);
    }
    // Scale-invariant Negative-Binomial error-channel MDL test (mirrors umi.py / weft_core.cpp):
    // returns true if c_minor is statistically a distinct real UMI rather than a 1-bp sequencing error.
    static bool distinct_umi(double c_minor, double c_parent, double eps_umi, int umi_len, size_t n_tests) {
        if (c_minor <= 0.0 || c_parent <= 0.0) return false;
        const double eps = std::max(eps_umi, 1e-4);
        const double mu0 = std::max(eps * c_parent, 1e-6);
        if (c_minor <= mu0) return false;
        constexpr double phi = 0.05;
        constexpr double r = 1.0 / phi;
        const double ll1 = c_minor * std::log(c_minor / (c_minor + r)) + r * std::log(r / (c_minor + r));
        const double ll0 = c_minor * std::log(mu0 / (mu0 + r)) + r * std::log(r / (mu0 + r));
        const double llr = std::max(0.0, ll1 - ll0);
        const double n_eff = c_parent / (1.0 + phi * eps * c_parent);
        const double penalty = 0.5 * std::log(n_eff + 1.0)
                             + std::log((double)std::max(3 * umi_len, 2))
                             + std::log((double)std::max<size_t>(n_tests, 1));
        return llr > penalty;
    }
    // Of UMIs that differ in one base, merge a lower-count neighbor only when it is explainable as a sequencing error
    static void near(vector<Molecule>& x, double eps_umi) {
        typedef tuple<u8, u64, u32> Name;
        vector<Name> name;
        for (u32 i = 0; i < x.size(); ++i) name.push_back({x[i].bases, x[i].umi, i});
        std::sort(name.begin(), name.end());
        vector<u32> like;
        const size_t n_tests = std::max<size_t>(x.size(), 1);
        for (u32 i = 0; i < x.size(); ++i) {
            if (x[i].gone) continue;
            like.clear();
            for (int k = 0; k < x[i].bases; ++k)
                for (u64 other : {1, 2, 3}) {
                    const u64 u = x[i].umi ^ other << 2 * k;
                    for (auto n = std::lower_bound(name.begin(), name.end(), Name(x[i].bases, u, i + 1));
                         n != name.end() && std::get<0>(*n) == x[i].bases && std::get<1>(*n) == u; ++n)
                        like.push_back(std::get<2>(*n));
                }
            std::sort(like.begin(), like.end());
            for (u32 j : like) {
                if (x[j].gone || x[j].reads >= x[i].reads) continue;
                if (distinct_umi((double)x[j].reads, (double)x[i].reads + (double)x[j].reads,
                                 eps_umi, (int)x[i].bases, n_tests))
                    continue;
                if (add(x[i], x[j])) x[j].gone = true;
            }
        }
    }

  public:
    static void count(Sample& S, int th) {
        const int n = S.read.size();
        vector<pair<int, int>> piece;
        for (int c = 0; c < n; ++c)
            for (int k = 0; k < (int)S.read[c].size(); ++k) piece.push_back({c, k});
        vector<vector<array<int, 3>>> all(n);
        each_of(piece.size(), th, [&](size_t j) {
            Molecules M(true);
            S.read[piece[j].first][piece[j].second].open(M);
            const auto v = islands(M, true);
#pragma omp critical(island)
            all[piece[j].first].insert(all[piece[j].first].end(), v.begin(), v.end());
        });
        // No molecule leaves an island. Large ones are looked at in parts, by cells
        struct Job {
            int chrom, from, to;
            i64 reads;
        };
        vector<Job> job;
        for (int c = 0; c < n; ++c) {
            bool fresh = true;
            for (auto& x : joined(all[c])) {
                if (fresh || job.back().reads + x[2] > MUCH) job.push_back({c, x[0], x[1], 0}), fresh = false;
                job.back().to = x[1], job.back().reads += x[2];
            }
        }
        vector<vector<Coded>> out(n);
        size_t before = 0, after = 0;
        auto keep = [&](int c, const Umis& U, Coded&& x, i64 reads) {
#pragma omp critical(out)
            {
                before += reads, after += U.N.size();
                if (x.different) out[c].push_back(std::move(x));
            }
        };
        auto overlaps = [&](const Job& j, const Coded& x) { return x.from < j.to && x.last >= j.from; };
        each_of(job.size(), th, [&](size_t j) {
            const Job& x = job[j];
            if (x.reads > MUCH) return;
            Molecules M(true);
            for (auto& p : S.read[x.chrom])
                if (overlaps(x, p)) p.open(M, x.from, x.to - 1);
            Umis U(S, x.chrom);
            Coded r = U.count(M);
            keep(x.chrom, U, std::move(r), x.reads);
        });
        for (auto& x : job) {
            if (x.reads <= MUCH) continue;
            const int parts = x.reads / MUCH + 1;
            vector<const Coded*> of;
            for (auto& p : S.read[x.chrom])
                if (overlaps(x, p)) of.push_back(&p);
            vector<vector<Coded>> split(parts);
            each_of(of.size(), th, [&](size_t k) {
                Molecules M(true);
                of[k]->open(M, x.from, x.to - 1);
                vector<vector<Owner>> own(parts);
                vector<Molecules> P(parts, Molecules(true));
                for (size_t i = 0; i < M.size(); ++i) {
                    for (u32 z = M.whose[i]; z < M.whose[i + 1]; ++z)
                        own[mix(M.owner[z].cell) % parts].push_back(M.owner[z]);
                    for (int p = 0; p < parts; ++p)
                        if (own[p].size()) {
                            P[p].add(M[i], &M.right[M.first[i]], M.blocks(i), M.about(i), M.tails(i), own[p].data(), own[p].size());
                            own[p].clear();
                        }
                }
                for (int p = 0; p < parts; ++p) {
                    if (!P[p].size()) continue;
                    Coded y(P[p]);
#pragma omp critical(split)
                    split[p].push_back(std::move(y));
                }
            });
            each_of(parts, th, [&](size_t p) {
                Molecules M(true);
                for (auto& y : split[p]) y.open(M);
                Umis U(S, x.chrom);
                Coded r = U.count(M);
                keep(x.chrom, U, std::move(r), 0);
            });
            before += x.reads;
        }
        S.read = std::move(out);
        gather(S.read, nullptr, true, th);
        LOG("%zu groups of equal reads are %zu molecules by their UMIs", before, after);
    }
};

}  // namespace weft::rg
