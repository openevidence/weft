// What the cells of the sample tell: how many molecules of each transcript every one has, and which exons far apart
// belong to one transcript.
#pragma once
#include "lines.hpp"

namespace weft::rg {

// Can a molecule come from a transcript with these exons? It has the introns of the transcript where it lies and no
// others; as elsewhere, its ends may run some bases past a splice site
static bool fits(const Molecules& M, size_t i, const vector<Block>& exon, int D) {
    const Block* b = M[i];
    const int n = M.blocks(i), cut = M.cut[i];
    if (b[n - 1].second <= exon[0].first || b[0].first >= exon.back().second) return false;
    int before = -1;
    for (int k = 0; k < n; ++k) {
        const int at = std::upper_bound(exon.begin(), exon.end(), b[k].second - 1,
                                        [](int x, const Block& e) { return x < e.first; }) -
                       exon.begin() - 1;  // the last exon that begins before its end
        const bool left = !k || k == cut, right = k + 1 == n || k + 1 == cut;  // are these ends of a read?
        const int e = std::max(0, at);
        if (e && b[k].first < exon[e].first - (left ? D - 1 : 0)) return false;
        if (e + 1 < (int)exon.size() && b[k].second > exon[e].second + (right ? D - 1 : 0)) return false;
        if (!left && (e != before + 1 || exon[before].second != b[k - 1].second || exon[e].first != b[k].first)) return false;
        before = e;
    }
    return true;
}

// The molecules of each cell, divided among the transcripts of a gene
class Matrix {
    static constexpr double USUAL = 2;  // molecules: so much the shares in the whole sample weigh in every cell
    struct Seen {
        int gene, cell, fit;
        double n;
        bool operator<(const Seen& o) const { return std::tie(gene, cell, fit) < std::tie(o.gene, o.cell, o.fit); }
    };
    static void together(vector<Seen>& v) {
        std::sort(v.begin(), v.end());
        size_t w = 0;
        for (auto& x : v)
            if (w && !(v[w - 1] < x))
                v[w - 1].n += x.n;
            else
                v[w++] = x;
        v.resize(w);
    }
    // The rows of the transcripts from one to another, all of which lie on this segment
    static string rows(const Sample& S, const Segment& G, const Lines& L, size_t from, size_t to, int D) {
        const int n = to - from;
        vector<vector<Block>> exon(n);
        vector<int> reach(n);  // the furthest end of those up to each
        std::map<int, vector<int>> gene;
        for (int k = 0; k < n; ++k) {
            exon[k] = L.v[from + k].exons();
            reach[k] = std::max(k ? reach[k - 1] : 0, exon[k].back().second);
            gene[L.id[from + k].first].push_back(k);
        }
        std::map<pair<int, vector<int>>, int> number;  // of the sets of transcripts of a gene that some molecule fits
        vector<const vector<int>*> set;
        vector<Seen> v;
        size_t many = 1 << 16;
        std::map<int, vector<int>> fit;  // of one molecule, by gene
        Source M(G, true);
        M.each([&](const Molecules& M, size_t i) {
            const u32 a = M.whose[i], z = M.whose[i + 1];
            if (a == z || (z == a + 1 && !M.owner[a].cell)) return;
            const int lo = M[i][0].first, hi = M[i][M.blocks(i) - 1].second, strand = M.strand(i);
            fit.clear();
            int k = std::partition_point(L.v.begin() + from, L.v.begin() + to, [&](const Line& t) { return t.first.first < hi; }) -
                    L.v.begin() - from;
            while (k-- > 0 && reach[k] > lo)
                if ((strand == 2 || strand == L.v[from + k].strand) && fits(M, i, exon[k], D))
                    fit[L.id[from + k].first].push_back(k);
            for (auto& f : fit) {
                std::sort(f.second.begin(), f.second.end());
                const auto x = number.emplace(f, (int)set.size());
                if (x.second) set.push_back(&x.first->first.second);
                // one that does not tell its strand is of all genes that it fits, in equal parts
                for (u32 o = a; o < z; ++o)
                    if (M.owner[o].cell)
                        v.push_back({f.first, (int)S.cells->rank[M.owner[o].cell], x.first->second,
                                     (double)M.owner[o].n / M.places[i] / fit.size()});
            }
            if (v.size() > many) together(v), many = std::max<size_t>(1 << 16, 2 * v.size());
        });
        together(v);
        string out;
        vector<double> usual, share, got;
        char row[64];
        for (size_t a = 0, b; a < v.size(); a = b) {
            for (b = a; b < v.size() && v[b].gene == v[a].gene && v[b].cell == v[a].cell; ++b) {
            }
            const auto& t = gene[v[a].gene];
            const int m = t.size();
            double all = 0, most = 0;
            for (int k : t) most = std::max<double>(most, L.v[from + k].rate);
            usual.assign(m, 1.0 / m);
            for (int k = 0; most > 0 && k < m; ++k) all += usual[k] = L.v[from + t[k]].rate / most;
            for (double& x : usual) x /= most > 0 ? all : 1;
            share = usual;
            for (int round = 0; round < 1000; ++round) {
                got.assign(m, 0);
                for (size_t z = a; z < b; ++z) {
                    double d = 0;
                    auto at = [&](int k) { return std::lower_bound(t.begin(), t.end(), k) - t.begin(); };
                    for (int k : *set[v[z].fit]) d += share[at(k)];
                    if (d > 0)
                        for (int k : *set[v[z].fit]) got[at(k)] += v[z].n * share[at(k)] / d;
                }
                double sum = USUAL, change = 0;
                for (double x : got) sum += x;
                for (int k = 0; k < m; ++k) {
                    const double x = (got[k] + USUAL * usual[k]) / sum;
                    change = std::max(change, std::fabs(x - share[k])), share[k] = x;
                }
                if (change < 1e-6) break;
            }
            for (int k = 0; k < m; ++k) {
                if (got[k] < 5e-4) continue;
                snprintf(row, sizeof row, "%.3f\n", got[k]);
                out += S.cells->name[v[a].cell - 1] + '\t' + L.transcript(from + t[k]) + '\t' + L.gene(from + t[k]) + '\t' + row;
            }
        }
        return out;
    }

  public:
    static void write(const string& path, const Sample& S, const Lines& L, int D, int th) {
        File f(path);
        fprintf(f, "cell_barcode\ttranscript_id\tgene_id\tcount\n");
        std::map<pair<int, int>, const Segment*> place;  // of the segments, by chromosome and begin
        for (auto& g : S.segment) place[{g.chrom, g.from}] = &g;
        struct Job {
            const Segment* g;
            size_t from, to;
            string rows;
        };
        vector<Job> job;
        for (size_t k = 0; k < L.v.size(); ++k) {
            const auto it = place.upper_bound({L.v[k].chrom, L.v[k].first.first});
            if (it == place.begin()) continue;
            const Segment* g = std::prev(it)->second;
            if (job.empty() || job.back().g != g) job.push_back({g, k, k, {}});
            job.back().to = k + 1;
        }
        const size_t some = 4 * th;  // segments, whose rows are in memory
        for (size_t a = 0; a < job.size(); a += some) {
            const size_t n = std::min(some, job.size() - a);
            each_of(n, th, [&](size_t k) {
                Job& x = job[a + k];
                x.rows = rows(S, *x.g, L, x.from, x.to, D);
            });
            for (size_t k = 0; k < n; ++k) fwrite(job[a + k].rows.data(), 1, job[a + k].rows.size(), f), string().swap(job[a + k].rows);
        }
        f.close();
    }
};

// Two introns before an exon and two after it: if no molecule reaches from one side to the other, the cells can tell
// which of them go together, since they have the transcripts in different shares. Where they do, the transcripts of
// the gene that come through this exon are replaced by those that the cells show
class Together {
    struct Way {  // the introns on one side of the exon that a transcript has: its exons there
        vector<Block> exon;
        bool operator<(const Way& o) const { return exon < o.exon; }
    };
    static int find(const vector<Block>& exon, const Block& bridge) {  // an inner exon, or -1
        for (int k = 1; k + 1 < (int)exon.size(); ++k)
            if (exon[k] == bridge) return k;
        return -1;
    }
    static vector<vector<Block>> unique(vector<vector<Block>>&& v) {
        std::sort(v.begin(), v.end()), v.erase(std::unique(v.begin(), v.end()), v.end());
        return std::move(v);
    }
    // the introns of a transcript, all of which these are if they lie on this side of the exon; the one beside it is
    static bool agree(const vector<Block>& in, const vector<Block>& exon, const Block& bridge, bool after) {
        vector<Block> its;
        if (after) its.push_back({bridge.second, exon[0].first});
        for (size_t k = 0; k + 1 < exon.size(); ++k) its.push_back({exon[k].second, exon[k + 1].first});
        if (!after) its.push_back({exon.back().second, bridge.first});
        const Block& beside = after ? its[0] : its.back();
        bool has = false;
        for (auto& x : in) {
            if (after ? x.first < bridge.second : x.second > bridge.first) continue;
            if (std::find(its.begin(), its.end(), x) == its.end()) return false;
            has |= x == beside;
        }
        return has;
    }
    static bool solve(const Sample& S, const Molecules& M, const Block& bridge, double level, vector<Line>& T) {
        vector<vector<Block>> left, right;
        for (auto& t : T) {
            const auto e = t.exons();
            const int k = find(e, bridge);
            if (k > 0) left.emplace_back(e.begin(), e.begin() + k), right.emplace_back(e.begin() + k + 1, e.end());
        }
        left = unique(std::move(left)), right = unique(std::move(right));
        const int l = left.size(), r = right.size();
        if (l < 2 || r < 2) return false;
        std::map<u32, array<vector<double>, 2>> cell;  // molecules on each side
        vector<Block> in;
        vector<int> fit[2];
        for (size_t i = 0; i < M.size(); ++i) {
            const Block* b = M[i];
            const int n = M.blocks(i);
            if (n < 2 || b[0].first >= bridge.second || b[n - 1].second <= bridge.first) continue;
            in.clear();
            bool past = false;
            for (int k = 0; k + 1 < n; ++k) {
                if (k + 1 == M.cut[i]) continue;
                in.push_back({b[k].second, b[k + 1].first});
                past |= in.back().first < bridge.first && in.back().second > bridge.second;
            }
            if (past) continue;
            for (auto& f : fit) f.clear();
            for (int k = 0; k < l; ++k)
                if (agree(in, left[k], bridge, false)) fit[0].push_back(k);
            for (int k = 0; k < r; ++k)
                if (agree(in, right[k], bridge, true)) fit[1].push_back(k);
            if (fit[0].size() && fit[1].size()) return false;  // molecules tell it
            for (u32 o = M.whose[i]; o < M.whose[i + 1]; ++o) {
                if (!M.owner[o].cell || (fit[0].empty() && fit[1].empty())) continue;
                auto& c = cell[S.cells->rank[M.owner[o].cell]];
                if (c[0].empty()) c[0].assign(l, 0), c[1].assign(r, 0);
                for (int s : {0, 1})
                    for (int k : fit[s]) c[s][k] += (double)M.owner[o].n / M.places[i] / fit[s].size();
            }
        }
        vector<vector<double>> X, Y, with;
        vector<uint32_t> name;
        for (auto& [k, c] : cell) {
            const double a = std::accumulate(c[0].begin(), c[0].end(), 0.0), b = std::accumulate(c[1].begin(), c[1].end(), 0.0);
            if (a >= 1 && b >= 1) X.push_back(c[0]), Y.push_back(c[1]), name.push_back(k);
        }
        if (!::weft::phase_bridge_cross_cell_matrix(X, Y, name, level, with)) return false;
        double cov = 0, rate = 0, p = 0, all = 0;
        vector<Line> next;
        const Line* like = nullptr;
        for (auto& t : T)
            if (find(t.exons(), bridge) < 0)
                next.push_back(t);
            else
                cov += t.cov, rate += t.rate, p += t.p * std::max(1e-9f, t.cov), like = like ? like : &t;
        vector<pair<vector<Block>, double>> out;
        for (int a = 0; a < l; ++a) {
            double from = 0, some = 0;
            for (auto& x : X) from += x[a];
            vector<int> on;
            for (int b = 0; b < r; ++b)
                if (with[a][b] >= 0.1) on.push_back(b);
            if (on.empty()) on.push_back(std::max_element(with[a].begin(), with[a].end()) - with[a].begin());
            for (int b : on) some += with[a][b];
            for (int b : on) {
                vector<Block> e = left[a];
                e.push_back(bridge), e.insert(e.end(), right[b].begin(), right[b].end());
                out.push_back({std::move(e), from * with[a][b] / std::max(some, 1e-12)}), all += out.back().second;
            }
        }
        if (!(all > 0)) return false;
        for (auto& [e, w] : out)
            next.emplace_back(*like, std::move(e), cov > 0 ? p / cov : like->p, rate * w / all, cov * w / all);
        T = std::move(next);
        return true;
    }

  public:
    static void phase(const Sample& S, vector<Line>& v, int th) {
        std::map<tuple<int, int, int>, vector<Line>> gene;
        for (auto& t : v) gene[{t.chrom, t.strand, t.gene}].push_back(std::move(t));
        v.clear();
        struct Job {
            vector<Line>* T;
            vector<Block> bridge;
            bool changed = false;
        };
        vector<Job> job;
        for (auto& [k, T] : gene) {
            std::map<Block, pair<std::set<int>, std::set<int>>> beside;
            for (auto& t : T) {
                const auto e = t.exons();
                for (size_t k = 1; k + 1 < e.size(); ++k)
                    beside[e[k]].first.insert(e[k - 1].second), beside[e[k]].second.insert(e[k + 1].first);
            }
            Job x{&T, {}};
            for (auto& b : beside)
                if (b.second.first.size() > 1 && b.second.second.size() > 1) x.bridge.push_back(b.first);
            if (x.bridge.size()) job.push_back(std::move(x));
        }
        each_of(job.size(), th, [&](size_t j) {
            Job& x = job[j];
            const Line& t = (*x.T)[0];
            const Segment* g = nullptr;
            for (auto& s : S.segment)
                if (s.chrom == t.chrom && s.from <= t.first.first && s.to > t.first.first) g = &s;
            if (!g) return;
            int lo = INT32_MAX, hi = 0;
            for (auto& t : *x.T) {
                const auto e = t.exons();
                lo = std::min(lo, e[0].first), hi = std::max(hi, e.back().second);
            }
            Molecules M(true);
            Source F(*g, true);
            F.each([&](const Molecules& m, size_t i) {
                if (m[i][0].first < hi && m[i][m.blocks(i) - 1].second > lo && m.strand(i) != 1 - t.strand)
                    M.add(m[i], &m.right[m.first[i]], m.blocks(i), m.about(i), m.tails(i), m.owner.data() + m.whose[i],
                          m.whose[i + 1] - m.whose[i]);
            });
            for (auto& b : x.bridge) x.changed |= solve(S, M, b, 0.01 / x.bridge.size(), *x.T);
        });
        size_t many = 0;
        for (auto& x : job) many += x.changed;
        for (auto& [k, T] : gene)
            for (auto& t : T) v.push_back(std::move(t));
        LOG("in %zu genes of %zu with such an exon the cells tell which introns go together", many, job.size());
    }
};

}  // namespace weft::rg
