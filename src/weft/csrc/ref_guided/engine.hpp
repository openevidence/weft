// Reference-guided transcripts from aligned RNA reads: short pairs, long reads, or both.
//
// The sample is assembled as a whole and in halves. The halves teach how likely another sample, which may have any
// depth, is to show a transcript, given what is known about it. The reported set is the one that would agree best with
// what such a sample shows.
#pragma once
#include "borders.hpp"
#include "cells.hpp"
#include "frames.hpp"
#include "learn.hpp"
#include "lone.hpp"
#include "paths.hpp"
#include "plain.hpp"
#include "slips.hpp"
#include "taught.hpp"
#include "umis.hpp"

namespace weft::rg {

// The genes that a view of the sample shows, one after the other
template <class Fn>
static void loci(Exons& E, Fn fn) {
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
        P[k].add(q.begin(), q.end(), E.P, f);
    }
    E.P = Paths();
    for (size_t k = 0; k < nodes.size(); ++k) {
        vector<array<float, 2>> inside;
        if (!E.inside.empty())
            for (int i : nodes[k]) inside.push_back(i < 0 ? array<float, 2>{0, 0} : E.inside[i]);
        Locus L(E, std::move(nodes[k]), std::move(P[k]), std::move(inside));
        L.solve();
        fn(L);
    }
}

struct Half {  // the transcripts that one half of the sample shows on one strand of a chromosome
    vector<u64> key;
    vector<Block> span;
    vector<float> shown;  // the share of the depths at which it shows it; of one in the annotation, whether it does
    vector<Evidence> x;
    void add(const Draft& t) {
        key.push_back(rg::key(t.exon)), span.push_back({t.exon[0].first, t.exon.back().second});
        shown.push_back(t.x[evidence::KNOWN] != 0 ? t.shown : t.shown * visible(t.part)), x.push_back(t.x);
    }
    void close() { key.shrink_to_fit(), span.shrink_to_fit(), shown.shrink_to_fit(), x.shrink_to_fit(); }
};

// The genes of the whole sample and the transcripts of its halves, by strand of a segment
struct Shown {
    static constexpr int HALVES = 2 * WAYS;
    vector<int> chrom;  // of the segments
    int n = 0;          // strands of these
    vector<vector<Gene>> G;
    vector<Half> H;
    Ends ends;

    Shown(const Cfg& cf, Sample& S) {
        for (auto& g : S.segment) chrom.push_back(g.chrom);
        n = 2 * chrom.size();
        G.resize(n), H.resize(n * HALVES);
        // what is learned from the exon graphs of the whole sample about exons and borders
        Borders borders;
        vector<u8> any(n);  // are there introns?
        {
            vector<vector<Exons::Stretch>> v(n);
            for_segments(S.segment, 2, cf.th, [&](int g, int s, Source& M) {
                const Exons E(cf, S, S.segment[g], M, s, View());
                any[2 * g + s] = !E.J.empty(), v[2 * g + s] = E.stretches();
            });
            LOG("exon graphs");
            vector<Exons::Stretch> x;
            for (auto& y : v) x.insert(x.end(), y.begin(), y.end()), vector<Exons::Stretch>().swap(y);
            borders.learn(x, S.length, cf.th);
        }
        // and from whole molecules about the ends of transcripts
        if (S.whole) {
            vector<vector<Exons::Count>> v(n);
            for_segments(S.segment, 2, cf.th, [&](int g, int s, Source& M) {
                if (!any[2 * g + s]) return;
                Exons E(cf, S, S.segment[g], M, s, View());
                E.bridge(borders);
                E.walk();
                v[2 * g + s] = E.counts();
            });
            vector<Exons::Count> x;
            for (auto& y : v) x.insert(x.end(), y.begin(), y.end()), vector<Exons::Count>().swap(y);
            ends.learn(x, S, cf.th);
        }
        // the transcripts of the whole sample, and of its halves
        for_segments(
            S.segment, 2 * (1 + HALVES), cf.th,
            [&](int g, int k, Source& M) {
                const int j = 2 * g + k % 2, v = k / 2 - 1;
                if (!any[j]) return;
                Exons E(cf, S, S.segment[g], M, j % 2, v < 0 ? View() : View{v / 2, v % 2});
                E.bridge(borders);
                E.walk();
                E.finish(ends);
                if (v < 0) {
                    loci(E, [&](const Locus& l) { G[j].push_back(l.kept()); });
                    G[j].shrink_to_fit();
                } else {
                    Half& h = H[j * HALVES + v];
                    loci(E, [&](const Locus& l) {
                        for (auto& t : l.T) h.add(t);
                    });
                    h.close();
                }
            },
            [&](int g) {
                if (!S.cells) vector<Coded>().swap(S.segment[g].part);  // cells are looked at in the end
            });
        // They lie between what is gone by now: copies lie close together
        for (auto& v : G) v = vector<Gene>(v);
        for (auto& h : H) h = Half(h);
        tidy();
        size_t many = 0;
        for (auto& v : G)
            for (auto& g : v) many += g.T.size();
        LOG("%zu transcripts considered", many);
    }
};

// How likely another sample shows a transcript, learned from the halves: what is known about it in one half, and what
// becomes of it in the other half and in the whole
static void learn(const vector<Transcript*>& T, Shown& W, const Sample& S, int th) {
    size_t n = 0;
    for (auto& h : W.H) n += h.key.size();
    vector<Evidence> x;                   // what is known about the transcripts of the halves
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
        for (auto& g : W.G[j])
            for (auto& t : g.T) {
                const vector<Block> exon = t.exons();
                all.push_back({key(exon), (int)whole.size()});
                whole.push_back(place(exon[0].first, exon.back().second));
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
                shown.push_back(o < 0 ? 0 : r.shown[o]);
                later.push_back(find(all, h.key[i]));
                x.push_back(h.x[i]), parts.push_back(place(h.span[i].first, h.span[i].second)), way.push_back(v / 2);
            }
        }
        for (int v = 0; v < W.HALVES; ++v) H[v] = Half();
    }
    // What is still there if the sample gets deeper? One doubling can be watched, from a half to the whole. A
    // transcript at a gene with D molecules has log2(SCALE / D) doublings before it. It endures the first of them if
    // the whole sample still shows it, and the others as far as its evidence there promises.
    vector<float> first(n), endures(T.size(), 1), found(n);
    for (size_t i = 0; i < n; ++i) first[i] = 1 / std::max(1.0, DOUBLINGS - x[i][evidence::AROUND] / std::log(2.0));
    auto label = [&](size_t i) {
        return later[i] < 0 ? 0.0f : first[i] + (1 - first[i]) * endures[later[i]];
    };
    // Other numbers of molecules count relative to those at the weakest intron: what they tell does not depend on how deep
    // the sample is
    auto relative = [](Evidence x) {
        for (int k : {evidence::DISTINCT, evidence::MEAN, evidence::TAKES, evidence::AROUND}) x[k] = x[k] - x[evidence::OWN];
        return x;
    };
    vector<u8> known(n);
    for (size_t i = 0; i < n; ++i) known[i] = x[i][evidence::KNOWN] != 0, x[i] = relative(x[i]);
    const Examples X(x, parts, way, WAYS, th);
    vector<Evidence>().swap(x);
    const Examples::Way every = X.sorted(
        T.size(), [&](size_t i) { return relative(T[i]->x); }, [&](size_t i) { return whole[i]; },
        [](size_t) { return true; });
    {
        // What is learned about one doubling tells about the next one
        Learner lasts(X);
        vector<vector<float>> s;
        auto expect = [&](int from, int to) {
            lasts.unseen(every, from, to, s, th);
#pragma omp parallel for schedule(static) num_threads(th)
            for (size_t t = 0; t < T.size(); ++t) {
                double p = 0;
                for (int w = 0; w < WAYS; ++w) p += 1 / (1 + std::exp(-(double)s[w][t])) / WAYS;
                endures[every.number[t]] = p;
            }
#pragma omp parallel for schedule(static) num_threads(th)
            for (size_t i = 0; i < n; ++i) found[i] = label(i);
        };
        for (size_t i = 0; i < n; ++i) found[i] = label(i);
        int seen = 0;
        lasts.fit(found, th, [&](int trees) {
            if (trees) expect(seen, trees), seen = trees;
            return trees > 0;
        });
    }
    // One of the annotation is real: whether it lasts is no question
    for (size_t i = 0; i < n; ++i) found[i] = shown[i] * (known[i] ? 1 : label(i));
    Learner learner(X);
    learner.fit(found, th);
    found.resize(std::max(n, T.size()));
    learner.apply(every, found, th);
    for (size_t t = 0; t < T.size(); ++t) T[t]->p = found[t];
    if (S.guide.empty()) return;
    const Examples::Way blind = X.sorted(  // the same transcripts as if none were annotated
        T.size(),
        [&](size_t i) {
            Evidence y = relative(T[i]->x);
            y[evidence::KNOWN] = 0;
            return y;
        },
        [&](size_t i) { return whole[i]; }, [](size_t) { return true; });
    learner.apply(blind, found, th);
    for (size_t t = 0; t < T.size(); ++t) T[t]->blind *= found[t];
}

// The set that agrees best with another sample, in its transcripts and in its introns: as many of the likeliest ones as
// make the product of both expected F1 largest. Where nothing can be found again every set agrees badly, so what is
// reported must also be right more often than wrong. There one molecule is as likely a mistake as not, and every further
// one halves that. Beside an annotation the question is which transcripts are real, and only they are asked
static void choose(vector<Transcript*>& T, Shown& W, bool annotated) {
    std::stable_sort(T.begin(), T.end(), [](const Transcript* a, const Transcript* b) {
        return a->p != b->p ? a->p > b->p : a->depth > b->depth;
    });
    Sum shown[2], hidden[2];  // in the other sample: transcripts and introns; hidden: those that this one does not show
    for (auto* t : T) shown[0] += t->p, hidden[0] += t->p * unseen(t->own(), std::exp((double)t->x[evidence::AROUND]));
    for (auto& v : W.G)
        for (auto& g : v)
            for (auto& x : g.spliced) shown[1] += x.p, hidden[1] += x.p * unseen(x.n, std::max(1.0f, x.depth));
    const double real[2] = {shown[0] + hidden[0], shown[1] + hidden[1]};
    double right[2] = {0, 0}, n[2] = {0, 0}, best[2] = {0, 0}, sure = 0;
    size_t many = 0;
    for (auto* t : T) {
        right[0] += t->p, ++n[0], sure += t->p;
        t->home->introns(*t, [&](Gene::Spliced& x) {
            if (!x.told) x.told = true, right[1] += x.p, ++n[1], sure += x.p * x.sure;
        });
        if (2 * sure <= n[0] + n[1]) break;
        const double f[2] = {2 * right[0] / (n[0] + real[0]), 2 * right[1] / (n[1] + real[1])};
        if (annotated ? f[0] > best[0] : f[0] * f[1] > best[0] * best[1]) best[0] = f[0], best[1] = f[1], many = n[0];
    }
    T.resize(many);
    for (auto* t : T) t->reported = true;
    LOG("another sample shows %.0f transcripts and %.0f introns that this one shows, and %.0f and %.0f others",
        (double)shown[0], (double)shown[1], (double)hidden[0], (double)hidden[1]);
    LOG("%zu transcripts reported, all with a probability of at least %.3f; expected agreement %.3f, of the introns %.3f",
        many, many ? T.back()->p : 0, best[0], best[1]);
}

struct Request {
    vector<string> in;            // BAM files
    string out, genome;           // GTF; FASTA, or none
    string sequences, guide;      // of the transcripts, FASTA; an annotation, GTF; or none
    string matrix;                // molecules of the transcripts by cell; or none
    string every;                 // GTF: all transcripts that were considered, with their probabilities; or none
};
static string& last_warning_buf();
static int assemble(const Request& R, const Cfg& cf) {
    if (R.in.empty() || R.out.empty()) fail("no file to read, or none to write", -1);
    if (!R.sequences.empty() && R.genome.empty()) fail("the sequences of the transcripts need the genome", -1);
    began() = now();
    struct Clean {
        const int th;
        ~Clean() { Own::free(th), tidy(); }
    } const clean{cf.th};
    tidy();
    const auto store = Store::open();
    Sample S = read_sample(R.in, R.genome, R.guide, cf);
    if (S.cells) S.cells->sort();
    if (cf.umis) Umis::count(S, cf.th);
    tidy();
    Slips().correct(S, cf.th);
    tidy();
    Plain(S, cf.th);
    if (!S.guide.empty()) Lone::find(S, cf.th);
    tidy();
    Shown W(cf, S);
    tidy();
    vector<Transcript*> T;
    int genes = 0;
    for (auto& v : W.G)
        for (auto& g : v) {
            for (auto& t : g.T) t.home = &g, T.push_back(&t);
            g.number = genes++;
        }
    learn(T, W, S, cf.th);
    // Of the molecules that keep an intron as many are unfinished as one of this library keeps on average
    double kept = 0, places = 0;
    for (auto& v : W.G)
        for (auto& g : v) kept += g.unfinished[0], places += g.unfinished[1];
    const double unfinished = places ? kept / places : 0;
    LOG("for every molecule that is spliced at a site %.4f are not, on average", unfinished);
    for (auto* t : T) {
        const double again = t->p, doublings = std::max(1.0, DOUBLINGS - t->x[evidence::AROUND] / std::log(2.0));
        // the other half misses n molecules with probability 2^-n, though the transcript is real; and an equal sample
        // shows the same mistakes again
        for (float* p : {&t->p, &t->blind}) {
            *p = std::min(1.0, *p / (1 - std::exp2(-0.5 - std::max(1.0, t->own()))));
            *p *= t->real * std::max(0.0, 1 - unfinished * t->kept);
        }
        // One of the annotation is real, and what keeps its introns is no unfinished molecule. It is in the sample if it
        // shows itself in one of the doublings to come, each of which does so as often as another half
        if (t->known()) t->p = t->real * (1 - std::pow(1 - again, doublings));
    }
    // None of its molecules has all its introns: they are all broken, or it is made up of parts of others. How often
    // molecules are not broken there is what the library makes expect, which weighs as much as one, and what others show
    for (auto* t : T) {
        if (t->full > 0 || !(t->whole > 0)) continue;
        const Block first = t->exon(0), last = t->exon(-1);
        const double whole = W.ends.unbroken(t->length - (first.second - first.first), t->length - (last.second - last.first)),
                     yes = whole + t->others[0], no = 1 - whole + std::max(0.0f, t->others[1] - t->others[0]),
                     q = std::exp(log_gamma(no + t->whole) - log_gamma(no) + log_gamma(yes + no) - log_gamma(yes + no + t->whole));
        for (float* p : {&t->p, &t->blind}) *p = q > 0 ? *p * q / (*p * q + 1 - *p) : 0;
    }
    if (!R.genome.empty() && !T.empty()) Frames::judge(T, S, cf.th);
    if (!S.guide.empty()) Taught::judge(T, S, cf.th);
    auto lines = [&](vector<Line>&& v) {
        for (auto* t : T) v.emplace_back(t);
        return Lines(S, std::move(v));
    };
    if (!R.every.empty()) write(R.every, "", S, lines(single(S, T, 0)));
    choose(T, W, !S.guide.empty());
    vector<Line> alone = single(S, T, 0.5);
    // fragments and whole molecules are taken from the sample at different rates: how different is found in turns
    double place = 1, whole = 0;
    for (int round = 0; round < 5; ++round) {
        Yield y;
        vector<Yield> v(W.n);
        each_of(W.n, cf.th, [&](size_t j) {
            for (auto& g : W.G[j]) v[j] += g.share(S, place, whole);
        });
        for (auto& x : v) y += x;
        for (auto& t : alone) y += share(S, t.first.second - t.first.first, t.alone->n, place, whole, t.rate, t.cov);
        if (!(y.whole > 0) || !place) break;
        if (y.fragments > 0)
            whole = y.whole / y.fragments * y.places / y.rate;
        else
            place = 0, whole = 1;
    }
    T.erase(std::remove_if(T.begin(), T.end(), [](const Transcript* t) { return !t->reported; }), T.end());
    LOG("%zu of them get molecules when these are divided", T.size());
    if (cf.umis && S.cells->name.size() > 1) {
        vector<Line> spliced;
        for (auto* t : T) spliced.emplace_back(t);
        Together::phase(S, spliced, cf.th);
        T.clear();
        alone.insert(alone.end(), std::make_move_iterator(spliced.begin()), std::make_move_iterator(spliced.end()));
    }
    const Lines L = lines(std::move(alone));
    write(R.out, R.sequences, S, L);
    if (!R.matrix.empty()) Matrix::write(R.matrix, S, L, cf.D, cf.th);
    LOG("done");
    if (L.v.empty() && S.raw_introns >= 10 && S.kept_introns == 0)
        last_warning_buf() = "all " + std::to_string(S.raw_introns) +
            " observed splice junctions were rejected (typical of genomic DNA or synthetic sequences lacking eukaryotic splice-site motifs).";
    return L.v.size();
}

static inline string& last_error_buf() {
    static thread_local string msg;
    return msg;
}
static string& last_warning_buf() {
    static thread_local string msg;
    return msg;
}
static inline const char* last_error() { return last_error_buf().c_str(); }
static inline const char* last_warning() { return last_warning_buf().c_str(); }

// 0, or what went wrong: see Error; -1 for a request that makes no sense, -5 for anything else
static int run(const vector<string>& in, const string& out, const string& genome, const string& sequences, int stranded,
               int threads, bool umis, const string& umi_tag, const string& cell_tag, const string& guide,
               const string& matrix, int* many) {
    last_error_buf().clear();
    last_warning_buf().clear();
    Cfg cf;
    cf.th = std::max(1, threads), cf.stranded = stranded, cf.umis = umis, cf.cells = umis || !matrix.empty();
    if (umi_tag.size() == 2) cf.umi_tag = umi_tag;
    if (cell_tag.size() == 2) cf.cell_tag = cell_tag;
    try {
        const int n = assemble({in, out, genome, sequences, guide, matrix, ""}, cf);
        if (many) *many = n;
        return 0;
    } catch (const Fail& e) {
        last_error_buf() = e.what();
        LOG("%s", e.what());
        return e.code;
    } catch (const std::exception& e) {
        last_error_buf() = e.what();
        LOG("%s", e.what());
        return -5;
    }
}

}  // namespace weft::rg

#undef LOG
#undef WEFT_RG_LOG
