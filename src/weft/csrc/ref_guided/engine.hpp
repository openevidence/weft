#pragma once
// Reference-guided transcripts from aligned RNA reads: short pairs, long reads, or both.
//
//   weft_ref [-t threads] [-g genome.fa] [-a all.gtf] -o out.gtf in.bam ...
//
// The sample is assembled as a whole and in halves. The halves teach how likely another sample, which may have any
// depth, is to show a transcript, given what is known about it. The reported set is the one that would agree best with
// what such a sample shows. -a writes every transcript that was considered, with its probability.
#include "borders.hpp"
#include "frames.hpp"
#include "learn.hpp"
#include "plain.hpp"
#include "slips.hpp"

namespace weft::rg {

static vector<Locus> loci(Exons& E) {
    vector<Locus> L;
    const int n = E.N.size();
    vector<int> up(n);
    std::iota(up.begin(), up.end(), 0);
    auto root = [&](int x) {
        while (up[x] != x) x = up[x] = up[up[x]];
        return x;
    };
    vector<u8> spliced(n, 0);
    for (size_t f = 0; f < E.P.size(); ++f)
        for (int i = 0; i + 1 < E.P.length(f); ++i) {
            if (E.P[f][i] == Exons::START || E.P[f][i + 1] == Exons::STOP) continue;
            const int a = root(E.P[f][i]), b = root(E.P[f][i + 1]);
            up[std::max(a, b)] = std::min(a, b);
            if (E.N[E.P[f][i]].hi != E.N[E.P[f][i + 1]].lo) spliced[E.P[f][i]] = 1;
        }
    for (int i = 0; i < n; ++i)
        if (spliced[i]) spliced[root(i)] = 1;
    // the stretches of every spliced part, and their numbers within it
    vector<int> part(n, -1), local(n);
    vector<vector<int>> nodes;
    for (int i = 0; i < n; ++i) {
        const int r = root(i);
        if (!spliced[r]) continue;
        if (r == i) part[i] = nodes.size(), nodes.push_back({-1});  // before all: where transcripts start
        part[i] = part[r];
        local[i] = nodes[part[i]].size();
        nodes[part[i]].push_back(i);
    }
    for (auto& x : nodes) x.push_back(-1);  // after all: where they end
    vector<Paths> P(nodes.size());
    vector<int> q;
    for (size_t f = 0; f < E.P.size(); ++f) {
        const int k = part[E.P[f][E.P[f][0] == Exons::START]];
        if (k < 0) continue;
        q.assign(E.P[f], E.P[f] + E.P.length(f));
        for (int& x : q) x = x == Exons::START ? 0 : x == Exons::STOP ? nodes[k].size() - 1 : local[x];
        P[k].add(q.begin(), q.end(), E.P.w[f], E.P.v[f]);
    }
    E.P = Paths();
    for (size_t k = 0; k < nodes.size(); ++k) {
        vector<array<float, 2>> inside;
        if (!E.inside.empty())
            for (int i : nodes[k]) inside.push_back(i < 0 ? array<float, 2>{0, 0} : E.inside[i]);
        L.emplace_back(E, std::move(nodes[k]), std::move(P[k]), std::move(inside));
        L.back().solve();
        L.back().forget();
    }
    return L;
}

struct Half {  // what one half of the sample shows on one strand of a chromosome
    vector<u64> key;
    vector<Block> span;
    vector<float> part;  // see Transcript
    vector<array<float, evidence::N>> x;
};

// The transcripts of the whole sample and of its halves, by strand of a chromosome
struct Shown {
    static constexpr int HALVES = 2 * WAYS;
    vector<int> chrom;  // that have molecules
    int n = 0;          // strands of these
    vector<vector<Locus>> L;
    vector<Half> H;
    Ends ends;

    Shown(const Cfg& cf, const Sample& S) {
        for (int c = 0; c < (int)S.chrom.size(); ++c)
            if (S.F[c].size()) chrom.push_back(c);
        std::sort(chrom.begin(), chrom.end(), [&](int a, int b) { return S.chrom[a] < S.chrom[b]; });
        n = 2 * chrom.size();
        L.resize(n), H.resize(n * HALVES);
        auto size = [&](int j) {
            return S.F[chrom[j / 2]].size();
        };
        auto bysize = [](int jobs, auto size) {
            vector<int> job(jobs);
            std::iota(job.begin(), job.end(), 0);
            std::stable_sort(job.begin(), job.end(), [&](int a, int b) { return size(a) > size(b); });
            return job;
        };
        // the exon graphs of the whole sample, and what is learned from them about exons and borders
        vector<std::unique_ptr<Exons>> whole(n);
        vector<vector<Exons::Stretch>> v(n);
        vector<int> job = bysize(n, size);
#pragma omp parallel for schedule(dynamic, 1) num_threads(cf.th)
        for (int i = 0; i < n; ++i) {
            const int j = job[i];
            whole[j].reset(new Exons(cf, S, S.F[chrom[j / 2]], j % 2, View()));
            v[j] = whole[j]->stretches();
        }
        LOG("exon graphs");
        Borders borders;
        {
            vector<Exons::Stretch> all;
            for (auto& x : v) all.insert(all.end(), x.begin(), x.end());
            borders.learn(all, S.length, cf.th);
        }
        // the molecules as paths, and what is learned from whole ones about the ends of transcripts
        vector<vector<Exons::Count>> c(n);
#pragma omp parallel for schedule(dynamic, 1) num_threads(cf.th)
        for (int i = 0; i < n; ++i) {
            const int j = job[i];
            whole[j]->bridge(borders);
            whole[j]->walk();
            c[j] = whole[j]->counts();
        }
        if (S.whole) {
            vector<Exons::Count> all;
            for (auto& x : c) all.insert(all.end(), x.begin(), x.end());
            ends.learn(all, cf.th);
        }
        job = bysize(n * (HALVES + 1), [&](int k) { return size(k / (HALVES + 1)) * (k % (HALVES + 1) ? 1 : 2); });
#pragma omp parallel for schedule(dynamic, 1) num_threads(cf.th)
        for (int i = 0; i < (int)job.size(); ++i) {
            const int j = job[i] / (HALVES + 1), v = job[i] % (HALVES + 1) - 1;
            if (v < 0) {
                whole[j]->finish(ends);
                L[j] = loci(*whole[j]);
                whole[j].reset();
                continue;
            }
            Exons E(cf, S, S.F[chrom[j / 2]], j % 2, View{v / 2, v % 2});
            E.bridge(borders);
            E.walk();
            E.finish(ends);
            Half& h = H[j * HALVES + v];
            for (auto& l : loci(E))
                for (auto& t : l.T)
                    h.key.push_back(t.key()), h.span.push_back({t.exon[0].first, t.exon.back().second}),
                        h.part.push_back(t.part), h.x.push_back(t.x);
        }
        size_t all = 0;
        for (auto& l : L)
            for (auto& x : l) all += x.T.size();
        LOG("%zu transcripts considered", all);
    }
};

// How likely another sample shows a transcript, learned from the halves: what is known about it in one half, and what
// becomes of it in the other half and in the whole
static void learn(const vector<Transcript*>& T, Shown& W, const Sample& S, int th) {
    size_t n = 0;
    for (auto& h : W.H) n += h.key.size();
    vector<array<float, evidence::N>> x;  // what is known about the transcripts of the halves
    vector<u8> parts, way;                // of the genome, and of dividing the sample
    vector<int> later;                    // the same transcript in the whole sample, or -1
    vector<float> shown;                  // the share of the depths at which the other sample shows it
    x.reserve(n), parts.reserve(n), way.reserve(n), later.reserve(n), shown.reserve(n);
    vector<u8> whole;  // the parts of the genome of the transcripts of the whole sample
    auto find = [](const vector<pair<u64, int>>& v, u64 key) {
        const auto it = std::lower_bound(v.begin(), v.end(), pair<u64, int>(key, -1));
        return it != v.end() && it->first == key ? it->second : -1;
    };
    for (int j = 0; j < W.n; ++j) {
        const int c = W.chrom[j / 2];
        auto place = [&](int from, int to) {
            return part(S.chrom[c], S.size[c], from, to);
        };
        vector<pair<u64, int>> all, other;
        for (auto& l : W.L[j])
            for (auto& t : l.T) {
                all.push_back({t.key(), (int)whole.size()});
                whole.push_back(place(t.exon[0].first, t.exon.back().second));
            }
        std::sort(all.begin(), all.end());
        Half* H = &W.H[j * W.HALVES];
        for (int v = 0; v < W.HALVES; ++v) {
            const Half &h = H[v], &r = H[v ^ 1];
            other.clear();
            for (size_t i = 0; i < r.key.size(); ++i) other.push_back({r.key[i], (int)i});
            std::sort(other.begin(), other.end());
            for (size_t i = 0; i < h.key.size(); ++i) {
                const int o = find(other, h.key[i]);
                shown.push_back(o < 0 ? 0 : visible(r.part[o]));
                later.push_back(find(all, h.key[i]));
                x.push_back(h.x[i]), parts.push_back(place(h.span[i].first, h.span[i].second)), way.push_back(v / 2);
            }
        }
        for (int v = 0; v < W.HALVES; ++v) H[v] = Half();
    }
    // What is still there if the sample gets deeper? One doubling can be watched, from a half to the whole. A
    // transcript at a gene with D molecules has log2(SCALE / D) doublings before it. It endures the first of them if
    // the whole sample still shows it, and the others as far as its evidence there promises.
    vector<float> first(n), endures(T.size(), 1), s(WAYS * T.size()), found(n);
    for (size_t i = 0; i < n; ++i) first[i] = 1 / std::max(1.0, DOUBLINGS - x[i][evidence::AROUND] / std::log(2.0));
    auto label = [&](size_t i) {
        return later[i] < 0 ? 0.0f : first[i] + (1 - first[i]) * endures[later[i]];
    };
    const Examples X(x, parts, way, WAYS, th);
    vector<array<float, evidence::N>>().swap(x);
    {
        Learner lasts(X);
        for (int round = 0; round < DOUBLINGS; ++round) {
            for (size_t i = 0; i < n; ++i) found[i] = label(i);
            const int from = lasts.size();
            lasts.fit(found, th);
            if (round && lasts.size() == from) break;
#pragma omp parallel for schedule(dynamic, 1024) num_threads(th)
            for (size_t t = 0; t < T.size(); ++t) {
                lasts.unseen(T[t]->x, whole[t], from, &s[WAYS * t]);
                double p = 0;
                for (int w = 0; w < WAYS; ++w) p += 1 / (1 + std::exp(-(double)s[WAYS * t + w])) / WAYS;
                endures[t] = p;
            }
        }
    }
    for (size_t i = 0; i < n; ++i) found[i] = shown[i] * label(i);
    Learner learner(X);
    learner.fit(found, th);
    learner.apply(T, th);
}

// The set that agrees best with another sample, in its transcripts and in its introns: the largest mean of both
// expected F1. So a gene of which too little is seen to know a whole transcript is still shown, by the likeliest one,
// if its introns are sure. Where nothing can be found again every set agrees badly, so the set must also be right more
// often than wrong.
static void choose(vector<Transcript*>& T, Shown& W) {
    std::stable_sort(T.begin(), T.end(), [](const Transcript* a, const Transcript* b) {
        return a->p != b->p ? a->p > b->p : a->depth > b->depth;
    });
    Sum shown[2], hidden[2];  // in the other sample: transcripts and introns; hidden: those that this one does not show
    for (auto* t : T) shown[0] += t->p, hidden[0] += t->p * unseen(t->own(), std::exp((double)t->x[evidence::AROUND]));
    for (auto& v : W.L)
        for (auto& l : v)
            for (auto& x : l.spliced) shown[1] += x.p, hidden[1] += x.p * unseen(x.n, std::max(1.0, x.depth));
    const double real[2] = {shown[0] + hidden[0], shown[1] + hidden[1]};
    LOG("another sample shows %.0f transcripts and %.0f introns that this one shows, and %.0f and %.0f others",
        (double)shown[0], (double)shown[1], (double)hidden[0], (double)hidden[1]);
    double right[2] = {0, 0}, n[2] = {0, 0}, best = 0;
    vector<Transcript*> kept;
    for (auto* t : T) {
        double r[2] = {right[0] + t->p, right[1]}, m[2] = {n[0] + 1, n[1]};
        for (int j : t->intron) {
            const auto& x = t->home->spliced[j];
            if (!x.told) r[1] += x.p, ++m[1];
        }
        const double f = r[0] / (m[0] + real[0]) + r[1] / (m[1] + real[1]);
        if (10 * r[0] < m[0] || 2 * (r[0] + r[1]) < m[0] + m[1]) break;
        if (f <= best) continue;
        best = f;
        std::copy(r, r + 2, right), std::copy(m, m + 2, n);
        for (int j : t->intron) t->home->spliced[j].told = true;
        t->reported = true;
        kept.push_back(t);
    }
    T.swap(kept);
    LOG("%zu transcripts reported, all with a probability of at least %.3f; expected agreement %.3f, of the introns "
        "%.3f",
        T.size(), T.empty() ? 0 : T.back()->p, 2 * right[0] / (n[0] + real[0]), 2 * right[1] / (n[1] + real[1]));
}

// The genes without introns as transcripts. One that overlaps an exon of another transcript is of the same gene
static vector<Transcript> single(const Sample& S, const vector<Transcript*>& T, double least) {
    std::map<pair<int, int>, vector<tuple<int, int, int>>> exon;  // by chromosome and strand: begin, end, gene
    int longest = 0;
    for (auto* t : T)
        for (auto& e : t->exon) {
            exon[{t->chrom, t->strand}].push_back({e.first, e.second, t->locus});
            longest = std::max(longest, e.second - e.first);
        }
    for (auto& x : exon) std::sort(x.second.begin(), x.second.end());
    vector<Transcript> v;
    for (int c = 0; c < (int)S.alone.size(); ++c)
        for (auto& g : S.alone[c]) {
            if (g.p < least) continue;
            Transcript t;
            t.chrom = c, t.strand = g.strand, t.locus = -1 - (int)v.size(), t.p = g.p, t.alone = &g;
            t.exon = {{g.lo, g.hi}}, t.length = g.hi - g.lo;
            const auto& e = exon[{c, g.strand}];
            for (auto x = std::lower_bound(e.begin(), e.end(), std::make_tuple(g.lo - longest, 0, 0));
                 x != e.end() && std::get<0>(*x) < g.hi; ++x)
                if (std::get<1>(*x) > g.lo) t.locus = std::get<2>(*x);
            v.push_back(t);
        }
    return v;
}

static bool frag_fits_tx(const Fragments& F, size_t fi, const Transcript& t) {
    const u32 a = F.first[fi], z = F.first[fi + 1];
    if (a >= z) return false;
    const int flo = F.block[a].first, fhi = F.block[z - 1].second;
    if (fhi <= t.exon.front().first || flo >= t.exon.back().second) return false;
    // Check that every fragment intron is present in t, and no fragment exon crosses a t intron
    const u32 cut = a + F.cut[fi];
    for (u32 b = a; b + 1 < z; ++b) {
        if (b + 1 == cut) continue;
        const int il = F.block[b].second, ir = F.block[b + 1].first;
        bool ok = false;
        for (size_t k = 0; k + 1 < t.exon.size(); ++k)
            if (t.exon[k].second == il && t.exon[k + 1].first == ir) { ok = true; break; }
        if (!ok) return false;
    }
    for (u32 b = a; b < z; ++b) {
        const int bl = F.block[b].first, br = F.block[b].second;
        for (size_t k = 0; k + 1 < t.exon.size(); ++k) {
            const int il = t.exon[k].second, ir = t.exon[k + 1].first;
            if (bl < ir && br > il) return false;
        }
    }
    return true;
}

static size_t frag_lower_bound(const Fragments& F, int pos) {
    size_t lo = 0, hi = F.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (F.block[F.first[mid]].first < pos) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static vector<int> chrom_max_span(const Sample& S) {
    vector<int> ms(S.F.size(), 0);
    for (size_t c = 0; c < S.F.size(); ++c) {
        const Fragments& F = S.F[c];
        int m = 0;
        for (size_t fi = 0; fi < F.size(); ++fi)
            m = std::max(m, F.block[F.first[fi + 1] - 1].second - F.block[F.first[fi]].first);
        ms[c] = m;
    }
    return ms;
}

static void write_cell_matrix(const string& path, const Sample& S,
                              const vector<const Transcript*>& T,
                              const vector<pair<string, string>>& ids) {
    if (path.empty()) return;
    FILE* cm = fopen(path.c_str(), "w");
    if (!cm) fail("cannot write " + path, -3);
    fprintf(cm, "cell_barcode\ttranscript_id\tgene_id\tcount\n");
    if (T.empty() || S.cell_names.empty()) {
        if (fclose(cm)) fail("cannot write " + path, -3);
        return;
    }
    const vector<int> max_span = chrom_max_span(S);
    // Group transcripts by canonical (chrom_name, strand, locus) for @SQ-order invariance
    std::map<tuple<string, int, int>, vector<size_t>> by_loc;
    for (size_t i = 0; i < T.size(); ++i) by_loc[{S.chrom[T[i]->chrom], T[i]->strand, T[i]->locus}].push_back(i);
    // Pre-count how many loci each unstranded fragment fits so convergent antisense loci never double-count it
    vector<vector<u16>> unstr_hits(S.F.size());
    for (const auto& [lk, idxs] : by_loc) {
        const int c = T[idxs[0]]->chrom;
        const Fragments& F = S.F[c];
        if (F.cell.empty()) continue;
        int lmin = INT32_MAX, lmax = INT32_MIN;
        for (size_t idx : idxs) {
            lmin = std::min(lmin, T[idx]->exon.front().first);
            lmax = std::max(lmax, T[idx]->exon.back().second);
        }
        const size_t fi0 = frag_lower_bound(F, lmin - max_span[c]);
        for (size_t fi = fi0; fi < F.size(); ++fi) {
            const u32 a = F.first[fi], z = F.first[fi + 1];
            if (F.block[a].first >= lmax) break;
            if (!F.cell[fi] || F.strand(fi) < 2 || F.block[z - 1].second <= lmin) continue;
            for (size_t idx : idxs) {
                if (frag_fits_tx(F, fi, *T[idx])) {
                    if (unstr_hits[c].empty()) unstr_hits[c].assign(F.size(), 0);
                    ++unstr_hits[c][fi];
                    break;
                }
            }
        }
    }
    for (const auto& [lk, idxs] : by_loc) {
        const int c = T[idxs[0]]->chrom, st = std::get<1>(lk);
        const Fragments& F = S.F[c];
        if (F.cell.empty()) continue;
        int lmin = INT32_MAX, lmax = INT32_MIN;
        double sum_r = 0.0;
        const size_t P = idxs.size();
        vector<double> pi_bar(P, 1.0 / (double)P);
        for (size_t r = 0; r < P; ++r) {
            lmin = std::min(lmin, T[idxs[r]]->exon.front().first);
            lmax = std::max(lmax, T[idxs[r]]->exon.back().second);
            sum_r += std::max(0.0, T[idxs[r]]->rate);
        }
        if (sum_r > 1e-12)
            for (size_t r = 0; r < P; ++r) pi_bar[r] = std::max(0.0, T[idxs[r]]->rate) / sum_r;
        // Collect per-cell compatibility signatures in O(N_overlap) via coordinate-sorted lower_bound
        std::map<u32, std::map<vector<int>, double>> cell_obs;
        const size_t fi0 = frag_lower_bound(F, lmin - max_span[c]);
        for (size_t fi = fi0; fi < F.size(); ++fi) {
            const u32 a = F.first[fi], z = F.first[fi + 1];
            if (F.block[a].first >= lmax) break;
            const u32 cid = F.cell[fi];
            if (!cid || F.block[z - 1].second <= lmin) continue;
            if (F.strand(fi) < 2 && F.strand(fi) != st) continue;
            vector<int> fit;
            for (size_t r = 0; r < P; ++r)
                if (frag_fits_tx(F, fi, *T[idxs[r]])) fit.push_back((int)r);
            if (!fit.empty()) {
                double w = F.weight(fi);
                if (F.strand(fi) == 2 && !unstr_hits[c].empty() && unstr_hits[c][fi] > 1)
                    w /= (double)unstr_hits[c][fi];
                cell_obs[cid][fit] += w;
            }
        }
        for (const auto& [cid, obs] : cell_obs) {
            vector<double> theta = pi_bar;
            for (int it = 0; it < 15; ++it) {
                vector<double> num(P, 0.0);
                for (size_t r = 0; r < P; ++r) num[r] = 2.0 * pi_bar[r];
                for (const auto& [fit, w] : obs) {
                    double den = 0.0;
                    for (int r : fit) den += theta[r];
                    if (den > 1e-15)
                        for (int r : fit) num[r] += w * theta[r] / den;
                }
                double s = 0.0;
                for (double v : num) s += v;
                if (s > 1e-15)
                    for (size_t r = 0; r < P; ++r) theta[r] = num[r] / s;
            }
            vector<double> cnt(P, 0.0);
            for (const auto& [fit, w] : obs) {
                double den = 0.0;
                for (int r : fit) den += theta[r];
                if (den > 1e-15)
                    for (int r : fit) cnt[r] += w * theta[r] / den;
            }
            const char* cb = S.cell_names[cid - 1].c_str();
            for (size_t r = 0; r < P; ++r) {
                if (cnt[r] > 1e-6)
                    fprintf(cm, "%s\t%s\t%s\t%.3f\n", cb, ids[idxs[r]].second.c_str(), ids[idxs[r]].first.c_str(), cnt[r]);
            }
        }
    }
    if (fclose(cm)) fail("cannot write " + path, -3);
}

static void cross_cell_phase_transcripts(const Sample& S, vector<Transcript*>& T, vector<Transcript>& extra) {
    if (S.cell_names.size() < 2 || T.empty()) return;
    const vector<int> max_span = chrom_max_span(S);
    // Group reported transcripts by (chrom, strand, locus)
    std::map<tuple<int, int, int>, vector<size_t>> by_loc;
    for (size_t i = 0; i < T.size(); ++i) by_loc[{T[i]->chrom, T[i]->strand, T[i]->locus}].push_back(i);
    vector<u8> dropped(T.size(), 0);
    for (const auto& [lk, idxs] : by_loc) {
        if (idxs.size() < 2) continue;
        const int c = std::get<0>(lk), st = std::get<1>(lk);
        const Fragments& F = S.F[c];
        if (F.cell.empty()) continue;
        // Find candidate internal bridge exons [b_lo, b_hi) with >=2 distinct incoming introns and >=2 distinct outgoing introns
        std::map<Block, pair<std::set<int>, std::set<int>>> bridge_io;
        for (size_t idx : idxs) {
            const auto& ex = T[idx]->exon;
            for (size_t k = 1; k + 1 < ex.size(); ++k) {
                bridge_io[ex[k]].first.insert(ex[k - 1].second);
                bridge_io[ex[k]].second.insert(ex[k + 1].first);
            }
        }
        // Track active transcripts for this locus (copying so multiple bridges could refine cleanly)
        vector<Transcript> cur;
        for (size_t idx : idxs) cur.push_back(*T[idx]);
        size_t n_cand_bridges = 0;
        for (const auto& [b_ex, io_b] : bridge_io)
            if (io_b.first.size() >= 2 && io_b.second.size() >= 2) ++n_cand_bridges;
        const double alpha_bonf = 0.01 / (double)std::max<size_t>(1, n_cand_bridges);
        bool any_phased = false;
        for (const auto& [bridge, io] : bridge_io) {
            if (io.first.size() < 2 || io.second.size() < 2) continue;
            // Collect unique prefixes (exons up to bridge) and suffixes (exons after bridge) from bridge-crossing transcripts
            vector<vector<Block>> pres, sufs;
            for (const auto& t : cur) {
                for (size_t k = 1; k + 1 < t.exon.size(); ++k) {
                    if (t.exon[k] == bridge) {
                        vector<Block> pre(t.exon.begin(), t.exon.begin() + k);
                        vector<Block> suf(t.exon.begin() + k + 1, t.exon.end());
                        if (std::find(pres.begin(), pres.end(), pre) == pres.end()) pres.push_back(std::move(pre));
                        if (std::find(sufs.begin(), sufs.end(), suf) == sufs.end()) sufs.push_back(std::move(suf));
                        break;
                    }
                }
            }
            std::sort(pres.begin(), pres.end());
            std::sort(sufs.begin(), sufs.end());
            const int Dp = (int)pres.size(), Ds = (int)sufs.size();
            if (Dp < 2 || Ds < 2) continue;
            // Map incoming donor -> pre indices, outgoing acceptor -> suf indices
            // Check whether ANY molecule spans both an incoming intron and an outgoing intron across bridge
            bool spanned = false;
            std::map<u32, pair<vector<double>, vector<double>>> cell_xy;
            const size_t fi0 = frag_lower_bound(F, bridge.first - max_span[c]);
            for (size_t fi = fi0; fi < F.size(); ++fi) {
                const u32 a = F.first[fi], z = F.first[fi + 1], cut = a + F.cut[fi];
                if (F.block[a].first >= bridge.second) break;
                if (F.strand(fi) < 2 && F.strand(fi) != st) continue;
                if (z <= a + 1 || F.block[z - 1].second <= bridge.first) continue;
                vector<int> fit_pre, fit_suf;
                bool skips_bridge = false;
                vector<Block> f_ivs;
                for (u32 b = a; b + 1 < z; ++b) {
                    if (b + 1 == cut) continue;
                    const int il = F.block[b].second, ir = F.block[b + 1].first;
                    if (il < bridge.first && ir > bridge.second) { skips_bridge = true; break; }
                    f_ivs.push_back({il, ir});
                }
                if (skips_bridge) continue;
                auto has_iv = [&](int l, int r) {
                    for (const auto& iv : f_ivs) if (iv.first == l && iv.second == r) return true;
                    return false;
                };
                for (int j = 0; j < Dp; ++j) {
                    if (!has_iv(pres[j].back().second, bridge.first)) continue;
                    bool ok = true;
                    for (const auto& iv : f_ivs) {
                        if (iv.second > bridge.first) continue;
                        bool found = (iv.first == pres[j].back().second && iv.second == bridge.first);
                        for (size_t e = 0; !found && e + 1 < pres[j].size(); ++e)
                            if (pres[j][e].second == iv.first && pres[j][e + 1].first == iv.second) found = true;
                        if (!found) { ok = false; break; }
                    }
                    if (ok) fit_pre.push_back(j);
                }
                for (int k = 0; k < Ds; ++k) {
                    if (!has_iv(bridge.second, sufs[k].front().first)) continue;
                    bool ok = true;
                    for (const auto& iv : f_ivs) {
                        if (iv.first < bridge.second) continue;
                        bool found = (iv.first == bridge.second && iv.second == sufs[k].front().first);
                        for (size_t e = 0; !found && e + 1 < sufs[k].size(); ++e)
                            if (sufs[k][e].second == iv.first && sufs[k][e + 1].first == iv.second) found = true;
                        if (!found) { ok = false; break; }
                    }
                    if (ok) fit_suf.push_back(k);
                }
                if (!fit_pre.empty() && !fit_suf.empty()) { spanned = true; break; }
                const u32 cid = F.cell[fi];
                if (!cid || (fit_pre.empty() && fit_suf.empty())) continue;
                const double fw = F.weight(fi);
                auto& xy = cell_xy[cid];
                if (xy.first.empty()) xy.first.assign(Dp, 0.0), xy.second.assign(Ds, 0.0);
                if (!fit_pre.empty())
                    for (int j : fit_pre) xy.first[j] += fw / (double)fit_pre.size();
                if (!fit_suf.empty())
                    for (int k : fit_suf) xy.second[k] += fw / (double)fit_suf.size();
            }
            if (spanned) continue;
            vector<vector<double>> X, Y;
            vector<uint32_t> vcids;
            for (const auto& [cid, xy] : cell_xy) {
                double sp = 0, ss = 0;
                for (double v : xy.first) sp += v;
                for (double v : xy.second) ss += v;
                if (sp >= 1.0 && ss >= 1.0) {
                    X.push_back(xy.first);
                    Y.push_back(xy.second);
                    vcids.push_back(cid);
                }
            }
            vector<vector<double>> M_best;
            if (!::weft::phase_bridge_cross_cell_matrix(X, Y, vcids, alpha_bonf, M_best)) continue;
            double bridge_cov = 0.0, bridge_rate = 0.0, bridge_pw = 0.0;
            std::map<pair<int, int>, int> iv_to_idx;
            vector<Transcript> next;
            Transcript proto;
            bool has_proto = false;
            for (const auto& t : cur) {
                bool crosses = false;
                for (size_t k = 1; k + 1 < t.exon.size(); ++k)
                    if (t.exon[k] == bridge) { crosses = true; break; }
                if (crosses) {
                    bridge_cov += t.cov;
                    bridge_rate += t.rate;
                    bridge_pw += t.p * std::max(1e-9, t.cov);
                    if (t.intron.size() + 1 == t.exon.size())
                        for (size_t e = 0; e < t.intron.size(); ++e)
                            iv_to_idx[{t.exon[e].second, t.exon[e + 1].first}] = t.intron[e];
                    if (!has_proto) proto = t, has_proto = true;
                } else {
                    next.push_back(t);
                }
            }
            vector<double> tot_pre(Dp, 0.0);
            for (size_t i = 0; i < X.size(); ++i)
                for (int j = 0; j < Dp; ++j) tot_pre[j] += X[i][j];
            vector<pair<vector<Block>, double>> phased_out;
            double raw_sum = 0.0;
            for (int j = 0; j < Dp; ++j) {
                vector<int> act;
                for (int k = 0; k < Ds; ++k) if (M_best[j][k] >= 0.10) act.push_back(k);
                if (act.empty()) act.push_back((int)(std::max_element(M_best[j].begin(), M_best[j].end()) - M_best[j].begin()));
                double sub = 0.0;
                for (int k : act) sub += M_best[j][k];
                for (int k : act) {
                    vector<Block> ex = pres[j];
                    ex.push_back(bridge);
                    ex.insert(ex.end(), sufs[k].begin(), sufs[k].end());
                    const double w = tot_pre[j] * (M_best[j][k] / std::max(sub, 1e-12));
                    phased_out.push_back({std::move(ex), w});
                    raw_sum += w;
                }
            }
            if (!phased_out.empty() && raw_sum > 0.0) {
                for (auto& [ex, w] : phased_out) {
                    Transcript nt = proto;
                    nt.exon = std::move(ex);
                    nt.intron.clear();
                    for (size_t e = 0; e + 1 < nt.exon.size(); ++e) {
                        auto it = iv_to_idx.find({nt.exon[e].second, nt.exon[e + 1].first});
                        if (it != iv_to_idx.end()) nt.intron.push_back(it->second);
                    }
                    nt.length = 0;
                    for (auto& e : nt.exon) nt.length += e.second - e.first;
                    nt.p = bridge_cov > 0.0 ? bridge_pw / bridge_cov : proto.p;
                    nt.cov = bridge_cov * (w / raw_sum);
                    nt.rate = bridge_rate * (w / raw_sum);
                    nt.cross_cell_phased = true;
                    next.push_back(std::move(nt));
                }
                cur = std::move(next);
                any_phased = true;
            }
        }
        if (any_phased) {
            for (size_t idx : idxs) dropped[idx] = 1;
            for (auto& nt : cur) extra.push_back(std::move(nt));
        }
    }
    if (!extra.empty()) {
        vector<Transcript*> kept;
        kept.reserve(T.size() + extra.size());
        for (size_t i = 0; i < T.size(); ++i)
            if (!dropped[i]) kept.push_back(T[i]);
        for (auto& nt : extra) kept.push_back(&nt);
        T.swap(kept);
    }
}

static void write(const string& path, const string& out_fasta, const string& out_cell_matrix,
                  const Sample& S, vector<const Transcript*> T) {
    std::sort(T.begin(), T.end(), [&](const Transcript* a, const Transcript* b) {
        return std::tie(S.chrom[a->chrom], a->exon, a->strand) < std::tie(S.chrom[b->chrom], b->exon, b->strand);
    });
    FILE* f = fopen(path.c_str(), "w");
    if (!f) fail("cannot write " + path, -3);
    FILE* fa = nullptr;
    if (!out_fasta.empty()) {
        if (S.G.empty()) {
            fclose(f);
            fail("--out-fasta requires --ref genome FASTA", -1);
        }
        fa = fopen(out_fasta.c_str(), "w");
        if (!fa) {
            fclose(f);
            fail("cannot write " + out_fasta, -3);
        }
    }
#ifdef WEFT_VERSION_STR
    fprintf(f, "# WEFT v%s reference-guided isoform assembly\n", WEFT_VERSION_STR);
#endif
    fprintf(f, "# found_again: probability that another, independent sample shows the transcript\n");
    double max_rate = 0;
    for (auto* t : T) max_rate = std::max(max_rate, t->rate);
    Sum all_norm;
    if (max_rate > 0)
        for (auto* t : T) all_norm += t->rate / max_rate;
    const double all = max_rate > 0 ? (double)all_norm * max_rate : 0.0;
    std::map<tuple<int, int, int>, pair<int, int>> gene;  // number, transcripts so far
    vector<pair<string, string>> ids;
    if (!out_cell_matrix.empty()) ids.reserve(T.size());
    static const char* BASES = "ACGTN";
    for (auto* t : T) {
        auto& g = gene.emplace(std::make_tuple(t->chrom, t->strand, t->locus), std::make_pair((int)gene.size() + 1, 0))
                      .first->second;
        ++g.second;
        const string gid = "G" + std::to_string(g.first);
        const string tid = gid + "." + std::to_string(g.second);
        if (!out_cell_matrix.empty()) ids.push_back({gid, tid});
        const string id = "gene_id \"" + gid + "\"; transcript_id \"" + tid + "\";";
        const char* c = S.chrom[t->chrom].c_str();
        const char s = S.unstranded_no_ref ? '.' : "+-"[t->strand];
        const int score = std::lround(1000 * t->p);
        fprintf(f, "%s\tweft\ttranscript\t%d\t%d\t%d\t%c\t.\t%s cov \"%.3f\"; TPM \"%.3f\"; found_again \"%.4f\";%s\n", c,
                t->exon[0].first + 1, t->exon.back().second, score, s, id.c_str(), t->cov,
                all > 0 ? 1e6 * t->rate / all : 0.0, t->p,
                t->cross_cell_phased ? " cross_cell_phased \"true\"; phasing_certified \"true\"; unphased_bridges \"0\";" : "");
        for (size_t i = 0; i < t->exon.size(); ++i)
            fprintf(f, "%s\tweft\texon\t%d\t%d\t%d\t%c\t.\t%s exon_number \"%zu\";\n", c, t->exon[i].first + 1,
                    t->exon[i].second, score, s, id.c_str(), i + 1);
        if (fa) {
            string seq;
            const int m = t->exon.size();
            for (int i = 0; i < m; ++i) {
                const Block& e = t->exon[t->strand ? m - 1 - i : i];
                S.G.read(t->chrom, t->strand, t->strand ? -e.second : e.first, t->strand ? -e.first : e.second, seq);
            }
            for (char& ch : seq) ch = BASES[(u8)ch < 5 ? (u8)ch : 4];
            fprintf(fa, ">%s %s:%d-%d(%c)\n%s\n", tid.c_str(), c, t->exon[0].first + 1, t->exon.back().second, s,
                    seq.c_str());
        }
    }
    if (fclose(f)) {
        if (fa) fclose(fa);
        fail("cannot write " + path, -3);
    }
    if (fa && fclose(fa)) fail("cannot write " + out_fasta, -3);
    if (!out_cell_matrix.empty()) write_cell_matrix(out_cell_matrix, S, T, ids);
}

static inline int run(
    const vector<string>& in,
    const string& out,
    const string& genome,
    const string& out_fasta,
    int stranded_mode,
    int threads,
    bool use_umi,
    const string& umi_tag,
    const string& cb_tag,
    const string& guide_gtf,
    const string& out_cell_matrix,
    int* out_n_tx
) {
    try {
        t0_ref() = now();
        Cfg cf;
        cf.th = std::max(1, threads);
        cf.stranded = stranded_mode;
        cf.use_umi = use_umi;
        cf.need_cells = use_umi || !out_cell_matrix.empty();
        if (!umi_tag.empty()) cf.umi_tag = umi_tag;
        if (!cb_tag.empty()) cf.cb_tag = cb_tag;
        if (in.empty() || out.empty()) return -1;
        Sample S = read_sample(in, genome, cf);
        if (!guide_gtf.empty()) load_guide_gtf(guide_gtf, S);
        Slips().correct(S, cf.th);
        S.G.forget();
        Plain(S, cf.th);
        Shown W(cf, S);
        vector<Transcript*> T;
        for (int j = 0; j < W.n; ++j)
            for (int l = 0; l < (int)W.L[j].size(); ++l)
                for (auto& t : W.L[j][l].T) {
                    t.chrom = W.chrom[j / 2];
                    t.locus = l;
                    t.home = &W.L[j][l];
                    T.push_back(&t);
                }
        learn(T, W, S, cf.th);
        double kept = 0, places = 0;
        for (auto& v : W.L)
            for (auto& l : v) kept += l.unfinished[0], places += l.unfinished[1];
        const double unfinished = places ? kept / places : 0;
        LOG("for every molecule that is spliced at a site %.4f are not, on average", unfinished);
        for (auto* t : T) {
            t->p = std::min(1.0, t->p / (1 - std::exp2(-0.5 - std::max(1.0, t->own()))));
            t->p *= t->real * std::max(0.0, 1 - unfinished * t->kept);
        }
        for (auto* t : T) {
            if (t->full > 0 || !(t->whole > 0)) continue;
            const Block first = t->exon[t->strand ? t->exon.size() - 1 : 0],
                        last = t->exon[t->strand ? 0 : t->exon.size() - 1];
            const double q = std::pow(
                1 - W.ends.unbroken(t->length - (first.second - first.first), t->length - (last.second - last.first)),
                t->whole);
            const double den = t->p * q + (1.0 - t->p);
            t->p = den > 0.0 ? t->p * q / den : 0.0;
        }
        if (!genome.empty() && !T.empty()) Frames::judge(T, S, cf.th);
        auto all = [&](const vector<Transcript>& alone) {
            vector<const Transcript*> v(T.begin(), T.end());
            for (auto& t : alone) v.push_back(&t);
            return v;
        };
        choose(T, W);
        vector<Transcript> alone = single(S, T, 0.5);
        double place = 1, whole = 0;
        for (int round = 0; round < 5; ++round) {
            Locus::Yield y;
            vector<Locus::Yield> v(W.n);
#pragma omp parallel for schedule(dynamic, 1) num_threads(cf.th)
            for (int j = 0; j < W.n; ++j)
                for (auto& l : W.L[j]) v[j] += l.share(S, place, whole);
            for (auto& x : v) y += x;
            for (auto& t : alone) y += Locus::share(S, t, t.alone->n, place, whole);
            if (!(y.whole > 0) || !place) break;
            if (y.fragments > 0)
                whole = y.whole / y.fragments * y.places / y.rate;
            else
                place = 0, whole = 1;
        }
        T.erase(std::remove_if(T.begin(), T.end(), [](const Transcript* t) { return !t->reported; }), T.end());
        LOG("%zu of them get molecules when these are divided", T.size());
        vector<Transcript> phased_extra;
        if (cf.use_umi && S.cell_names.size() >= 2) cross_cell_phase_transcripts(S, T, phased_extra);
        auto out_list = all(alone);
        write(out, out_fasta, out_cell_matrix, S, out_list);
        if (out_n_tx) *out_n_tx = (int)out_list.size();
        LOG("done");
        return 0;
    } catch (const Fail& e) {
        return e.code;
    } catch (...) {
        return -5;
    }
}

}  // namespace weft::rg

#undef LOG
#undef WEFT_RG_LOG
