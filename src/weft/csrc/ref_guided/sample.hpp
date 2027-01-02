// The sample: sequenced molecules on every chromosome, and what is measured over all of them.
#pragma once
#include "guide.hpp"
#include "reads.hpp"

namespace weft::rg {

struct Cfg {
    int th = 8;            // threads
    int D = 9;             // differences below this many bases are wobble of the alignment, not structure
    int stranded = 0;      // the direction of the reads: 0 as they say, 1 that of the transcript, 2 the other one, 3 either
    bool cells = false;         // are they of interest?
    bool umis = false;          // are molecules counted by them?
    bool estimate_only = false; // -e: quantify transcripts in -G only without novel discovery
    string cell_tag = "CB", umi_tag = "UB";
    string genome_path, htslib; // passed to htslib CRAM reader
};

struct Trust {  // probability that an intron of the reads is real
    int left, right;
    float real, reads;
    float blind = 0;    // the same probability if no annotation were given
    bool own = false;   // its gene has splice sites of its own, see Slips
    float lasting = 1;  // what is left of both because it could come from genomic DNA
    bool operator<(const Trust& o) const { return std::tie(left, right) < std::tie(o.left, o.right); }
};

// Which share of what looks like a transcript must be one, though genomic DNA may look the same, by how many molecules lie
// there: see Slips. In a sample of genomic DNA none must be
struct Lasting {
    static constexpr int EXACT = 32, STEPS = 8, N = 256;  // classes: every number up to 32, then eight for each doubling
    array<float, N> share;
    Lasting() { share.fill(1); }
    static int level(double n) { return n < EXACT ? n : std::min(N - 1, EXACT + (int)(STEPS * std::log2(n / EXACT))); }
    static double from(int k) { return k < EXACT ? k : EXACT * std::exp2((k - EXACT) / (double)STEPS); }  // its least number
    double operator()(double n) const { return share[level(n)]; }
};

struct Alone {  // a gene without introns
    int lo, hi, strand;
    int track;          // the strand of the molecules that show it, 2 if they do not tell; 3 if the annotation does
    int before, after;  // where the exons of others end and begin that lie beside it in the same covered sequence
    double n[2];        // fragments, and whole molecules
    double p;           // probability
    bool known = false; // the annotation has it, and that one is reported
};

// A piece of a chromosome that no molecule leaves, once their introns are judged
struct Segment {
    int chrom, from, to;
    vector<Coded> part;
    vector<Coded> other;  // alignments besides the first ones of reads, only to divide these among their places
    size_t different = 0;
    vector<Trust> trust[2];  // its introns, by strand
    vector<Alone> alone;
};

// The molecules of a segment, a few at a time, as often as they are needed
class Source {
    static constexpr size_t FEW = 1 << 20, MUCH = 1 << 22;  // bytes: more are opened, or read from the file, every time
    const vector<Coded>& part;
    Molecules M;
    bool opened = false;
    vector<vector<u8>> room;
    vector<const u8*> here;

  public:
    explicit Source(const Segment& g, bool owned = false) : Source(g.part, owned) {}
    explicit Source(const vector<Coded>& p, bool owned = false)
        : part(p), M(owned), room(p.size()), here(p.size(), nullptr) {
        size_t all = 0;
        for (auto& x : part) all += x.bytes();
        opened = all <= FEW;
        for (size_t k = 0; all <= MUCH && k < here.size(); ++k) opened ? part[k].open(M) : void(here[k] = part[k].all(room[k]));
    }
    template <class Fn>
    void each(Fn fn) {
        for (size_t i = 0; opened && i < M.size(); ++i) fn((const Molecules&)M, i);
        for (size_t k = 0; !opened && k < here.size(); ++k)
            for (Coded::Reader r(part[k], here[k]); r.next(M);)
                for (size_t i = 0; i < M.size(); ++i) fn((const Molecules&)M, i);
    }
};
// Works through all segments, large ones first, in several ways. A large one is opened for each way by itself, so that
// several threads can work on it
template <class Fn, class Done>
static void for_segments(const vector<Segment>& G, int ways, int th, Fn fn, Done done) {
    // fn(segment, way, molecules); done(segment), after the last way
    struct Job {
        size_t size;
        int segment, way;  // -1: all ways
    };
    vector<Job> job;
    for (int g = 0; g < (int)G.size(); ++g)
        if (G[g].part.size() > 1)
            for (int w = 0; w < ways; ++w) job.push_back({G[g].different, g, w});
        else
            job.push_back({G[g].different * ways, g, -1});
    std::stable_sort(job.begin(), job.end(), [](const Job& a, const Job& b) { return a.size > b.size; });
    vector<int> left(G.size(), 0);
    for (auto& x : job) ++left[x.segment];
    each_of(job.size(), th, [&](size_t j) {
        const Job& x = job[j];
        {
            Source M(G[x.segment]);
            for (int w = std::max(0, x.way); w < (x.way < 0 ? ways : x.way + 1); ++w) fn(x.segment, w, M);
        }
        int others;
#pragma omp atomic capture
        others = --left[x.segment];
        if (!others) done(x.segment);
    });
}
template <class Fn>
static void for_segments(const vector<Segment>& G, int ways, int th, Fn fn) {
    for_segments(G, ways, th, fn, [](int) {});
}

struct Sample {
    vector<string> chrom;
    std::unordered_map<string, int> number;  // of the chromosomes, by name
    vector<int> size;                        // and their sizes (max across BAMs)
    vector<int> bam_min_size;                // min @SQ length across BAMs
    vector<u8> bam_len_conflict;             // 1 if multiple BAMs disagree on @SQ LN
    Genome G;
    vector<vector<Coded>> read;   // by chromosome, before their introns are judged
    vector<vector<Coded>> other;    // other alignments of reads than the first ones
    vector<Segment> segment;        // and after that
    vector<SplitPiece> splits;      // compact 0x800 / SA:Z: split pieces across all BAMs
    vector<CrossMate> cross_mates;  // strictly discordant spanning mate pairs across all BAMs
    std::unique_ptr<Cells> cells;           // if they are of interest
    Guide guide;                            // an annotation, if one is given
    bool strandless = false;                // nothing tells the strand of the transcripts: all are written without one
    double total_molecules = 0;             // mapped molecules (pairs + single reads) for FPKM normalization
    double split_file_molecules = 0;        // mapped molecules strictly from BAMs emitting 0x800/SA splits
    double piece = 200;          // mean length of a molecule that is no whole one, as far as it is seen
    double fragment = 200;       // the same for pairs and short reads
    double longest = 600;        // 99.5% of these are shorter
    double wrong = 0.01;         // share of the aligned bases that differ from the genome
    double whole = 0;            // mean length of the reads that show a whole molecule
    double wholes = 0;           // how many of these there are for one fragment per place on their transcripts
    double listed = 0;           // share of the other places of reads that is in the files
    Lasting lasting;
    size_t raw_introns = 0, kept_introns = 0;  // observed distinct spliced junctions and surviving real ones
    double stranded_evidence = 0.0;            // molecule-weighted Bayesian strand-polarity posterior in [0, 1]
    double stranded_eps = 0.05;                // molecule-weighted learned strand leak rate in [0.001, 0.10]
    double stranded_evidence_weight = 0.0;     // denominator for commutative multi-BAM weighting
    vector<double> lengths;      // how often pairs and short reads have each length
    vector<double>
        places_;  // number of places for one of these on a transcript, by its length: for those that fit on it
    double places(double l) const {
        const size_t i = (size_t)l;
        return i < places_.size() ? places_[i] : places_.back() + (l - (places_.size() - 1.0));
    }
};

// the numbers of the chromosomes of a file in the sample
static vector<int> chromosomes(const Bam& B, const string& path, Sample& S) {
    (void)path;
    vector<int> number;
    for (size_t c = 0; c < B.chrom.size(); ++c) {
        const auto x = S.number.emplace(B.chrom[c], (int)S.chrom.size());
        const int k = x.first->second;
        if (x.second) {
            S.chrom.push_back(B.chrom[c]);
            S.size.push_back(B.size[c]);
            S.bam_min_size.push_back(B.size[c]);
            S.bam_len_conflict.push_back(0);
            S.read.push_back({});
            S.other.push_back({});
        } else if (S.size[k] != B.size[c]) {
            S.bam_len_conflict[k] = 1;
            S.size[k] = std::max(S.size[k], B.size[c]);
            S.bam_min_size[k] = std::min(S.bam_min_size[k], B.size[c]);
        }
        number.push_back(k);
    }
    return number;
}
// Stretches with so many molecules, those that overlap or lie closer than a gap together
static vector<array<int, 3>> joined(vector<array<int, 3>>& v, int gap = 0) {
    std::sort(v.begin(), v.end());
    vector<array<int, 3>> o;
    for (auto& x : v)
        if (o.empty() || x[0] >= o.back()[1] + gap)
            o.push_back(x);
        else
            o.back()[1] = std::max(o.back()[1], x[1]), o.back()[2] += x[2];
    return o;
}
// Stretches that molecules cover with their introns; how many do, or how many owners these have
static vector<array<int, 3>> islands(const Molecules& M, bool owners = false) {
    vector<array<int, 3>> v;
    for (size_t i = 0; i < M.size(); ++i)
        v.push_back({M[i][0].first, M[i][M.blocks(i) - 1].second, owners ? (int)(M.whose[i + 1] - M.whose[i]) : 1});
    return joined(v);
}
// The molecules of a file come in small pieces that overlap. They are handed on by position, so many at a time, each time
// with the chromosome and a number that grows along it; and are gone then
template <class Fn>
static void gather(vector<vector<Coded>>& v, bool owned, int th, Fn fn) {
    struct Job {
        int chrom, from, to;  // molecules that begin there
        vector<int> piece;
    };
    vector<Job> job;
    vector<vector<int>> uses(v.size());  // of every piece
    vector<size_t> first;                // job of a chromosome
    for (size_t c = 0; c < v.size(); ++c) {
        auto& p = v[c];
        std::stable_sort(p.begin(), p.end(), [](const Coded& a, const Coded& b) { return a.from < b.from; });
        first.push_back(job.size());
        if (p.empty()) continue;
        // As many molecules for each job, by the places where they begin
        vector<pair<int, float>> change;
        for (auto& x : p)
            x.starts([&](int a, int b, int many) {
                const float rate = many / ((float)b - a + 1);
                change.push_back({a, rate}), change.push_back({b + 1, -rate});
            });
        std::sort(change.begin(), change.end());
        job.push_back({(int)c, INT32_MIN, INT32_MAX, {}});
        double rate = 0, n = 0;
        for (size_t i = 0; i + 1 < change.size(); ++i) {
            rate += change[i].second;
            i64 at = change[i].first;
            const i64 end = change[i + 1].first;
            while (at < end && n + rate * (end - at) >= Molecules::SPLIT) {
                at += std::max<i64>(1, std::min<double>(end - at, std::ceil((Molecules::SPLIT - n) / rate)));
                job.back().to = at - 1, n = 0;
                job.push_back({(int)c, (int)at, INT32_MAX, {}});
            }
            n += std::max(0.0, rate * (end - at));
        }
        uses[c].assign(p.size(), 0);
        for (size_t k = 0, j = first[c]; k < p.size(); ++k) {
            while (job[j].to < p[k].from) ++j;
            for (size_t z = j; z < job.size() && job[z].from <= p[k].last; ++z) job[z].piece.push_back(k), ++uses[c][k];
        }
    }
    each_of(job.size(), th, [&](size_t j) {
        const Job& x = job[j];
        Molecules M(owned);
        for (int k : x.piece) {
            v[x.chrom][k].open(M, x.from, x.to);
            int left;
#pragma omp atomic capture
            left = --uses[x.chrom][k];
            if (!left) v[x.chrom][k] = Coded();
        }
        fn(x.chrom, (int)j, (const Molecules&)M);
    });
    for (auto& x : v) x.clear();
}
// From here on they lie by position, those that are alike once
static void gather(vector<vector<Coded>>& v, bool owned, int th) {
    vector<tuple<int, int, Coded>> out;
    gather(v, owned, th, [&](int c, int k, const Molecules& M) {
        if (!M.size()) return;
        Coded x(M);
#pragma omp critical(gather)
        out.emplace_back(c, k, std::move(x));
    });
    std::sort(out.begin(), out.end(), [](auto& a, auto& b) { return std::tie(std::get<0>(a), std::get<1>(a)) < std::tie(std::get<0>(b), std::get<1>(b)); });
    for (auto& x : out) v[std::get<0>(x)].push_back(std::move(std::get<2>(x)));
}

// One file. The reads of a library tell the strand of their transcript, by their direction, or do not: this is learned
// from the spliced ones, for pairs and for single reads.
static void read_file(const string& path, int file, const Cfg& cf, Sample& S, Reads::Count& all) {
    vector<int> number;
    Reads::Count C;
    vector<vector<Coded>> v;
    vector<SplitPiece> file_splits;
    vector<CrossMate> file_cross;
    {
        Bam B(path, cf.th, cf.genome_path, cf.htslib);
        number = chromosomes(B, path, S);
        v = Reads(B, S.G, S.guide, number, S.cells.get(), cf.D, cf.th, file).all(B, C, &file_splits, &file_cross);
    }
    if (C.saw_supp_no_sa) {
        Bam B2(path, cf.th, cf.genome_path, cf.htslib);
        Reads::fill_missing_sa_primaries(B2, file, number, S.cells.get(), file_splits);
    }
    // An instrument that reads whole molecules reads short and broken ones, too: if most single reads are longer than
    // those of other instruments, each of them is a molecule
    Library library;
    library.molecules = 2 * C.whole > C.single;
    if (library.molecules) {
        C.whole = C.single, C.whole_bases = C.bases;
        if (!C.pairs) std::fill(C.length.begin(), C.length.end(), 0);
    }
    all.add(C);
    const double spliced = C.spliced[0] + C.spliced[1];
    for (int k : {0, 1}) {
        const double share = C.spliced[k] > 0 ? C.same[k] / C.spliced[k] : 0.5;
        library.strand[k] = cf.stranded ? (cf.stranded == 1) - (cf.stranded == 2) : share > 0.9 ? 1 : share < 0.1 ? -1 : 0;
        if (C.spliced[k] > 0)
            LOG("%.0f spliced %s, %.1f%% in the direction of the transcript", C.spliced[k],
                k ? "single reads" : "reads of pairs", 100 * share);
    }
    bool file_strandless = false;
    if (C.silent > spliced) {
        LOG("%.0f of %.0f spliced alignments have no strand: neither a tag (XS or ts) nor the usual splice sites",
            C.silent, C.silent + spliced);
        if (S.G.empty() && !cf.estimate_only && (!cf.stranded || cf.stranded == 3))
            library.strand[0] = library.strand[1] = Library::FORWARD, file_strandless = true;
    }
    // Unified, code-table-agnostic Bayesian strand-polarity law for intron-sparse libraries (< 25% raw spliced reads):
    // 1) Globally deduplicates unspliced molecules per chromosome across all slice/wait/batch chunks (1t == 4t == 8t ==
    //    read-shuffled == BAM/SAM exact, immune to PCR duplicates) into sparse fixed 1-kb occupied windows (independent
    //    of total @SQ length so dual host+pathogen references preserve full resolution).
    // 2) Compares a symmetric bimodal stranded RNA mixture H1 (eps in {0.001..0.10}) against the exact composite
    //    unimodal null H0 = max_{K0 in {2, 6, 24, +inf}} BetaBin(K0*p_bar, K0*(1-p_bar)), rejecting 50/50 dsDNA,
    //    70/30..99/1 constant-bias dsDNA, flag=0 + reverse noise, and Beta(1,1) uniform overdispersion.
    // 3) Resolves +/- orientation via exact Jensen-protected log-Bayes-factor from -G guides or universal TAA/TAG
    //    stop depletion + RNY/G1 codon phase (and checks directed sense concordance when --stranded forward|reverse is
    //    explicitly passed), propagating stranded_evidence strictly when library strand is resolved.
    const double file_mols = std::max(1.0, (double)C.pairs + (double)C.single);
    double file_p_stranded = 0.0, file_eps_hat = 0.05;
    if (cf.stranded != 3 && spliced < 0.25 * file_mols && (!S.G.empty() || !S.guide.empty())) {
        struct BinStat {
            int a = 0, b = 0, lo = INT32_MAX, hi = 0;
        };
        std::map<std::pair<int, int>, BinStat> bins;
        Library raw_lib = library;
        raw_lib.strand[0] = raw_lib.strand[1] = 1;
        // Iterate chromosomes in S.chrom name order for strict @SQ-permutation invariance
        vector<size_t> c_ord(number.size());
        std::iota(c_ord.begin(), c_ord.end(), 0);
        std::sort(c_ord.begin(), c_ord.end(), [&](size_t x, size_t y) { return S.chrom[number[x]] < S.chrom[number[y]]; });
        struct MolKey {
            int lo, hi, cut_lo, cut_hi, d;
            bool operator<(const MolKey& o) const {
                return std::tie(lo, hi, cut_lo, cut_hi, d) < std::tie(o.lo, o.hi, o.cut_lo, o.cut_hi, o.d);
            }
            bool operator==(const MolKey& o) const {
                return lo == o.lo && hi == o.hi && cut_lo == o.cut_lo && cut_hi == o.cut_hi && d == o.d;
            }
        };
        vector<MolKey> uniq;
        for (size_t ci : c_ord) {
            const int sc = number[ci];
            uniq.clear();
            for (auto& x : v[ci]) {
                x.library = raw_lib;
                Molecules M(false);
                x.open(M);
                for (size_t i = 0; i < M.size(); ++i) {
                    if (!M.plain(i)) continue;
                    const int d = M.strand(i);
                    if (d > 1) continue;
                    const int nb = M.blocks(i), c = M.cut[i];
                    const int lo = M[i][0].first, hi = M[i][nb - 1].second;
                    const int clo = (c > 0 && c < nb) ? M[i][c - 1].second : -1;
                    const int chi = (c > 0 && c < nb) ? M[i][c].first : -1;
                    uniq.push_back({lo, hi, clo, chi, d});
                }
            }
            if (uniq.empty()) continue;
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            for (const auto& m : uniq) {
                const int mid = (m.lo + m.hi) / 2;
                auto& bs = bins[{sc, mid >> 10}];
                if (m.d == 0) ++bs.a; else ++bs.b;
                if (m.lo < bs.lo) bs.lo = m.lo;
                if (m.hi > bs.hi) bs.hi = m.hi;
            }
        }
        auto logaddexp = [](double x, double y) {
            if (x < y) std::swap(x, y);
            return x + std::log1p(std::exp(y - x));
        };
        double tot_a = 0.0, tot_b = 0.0;
        size_t n_win = 0;
        for (const auto& kv : bins) {
            const int n = kv.second.a + kv.second.b;
            if (n < 2) continue;
            tot_a += kv.second.a; tot_b += kv.second.b; ++n_win;
        }
        if (n_win > 0) {
            const double p_bar = (tot_a + 1.0) / (tot_a + tot_b + 2.0);
            const double lp0_bin = std::log(p_bar), lq0_bin = std::log(1.0 - p_bar);
            static constexpr double K0_GRID[4] = {2.0, 6.0, 24.0, 0.0};  // 0.0 denotes K0 = +inf (exact Binomial(p_bar))
            double ll_h0_k[4] = {0, 0, 0, 0};
            double a0_k[3], b0_k[3], lb0_k[3];
            for (int ki = 0; ki < 3; ++ki) {
                a0_k[ki] = K0_GRID[ki] * p_bar;
                b0_k[ki] = K0_GRID[ki] * (1.0 - p_bar);
                lb0_k[ki] = log_gamma(a0_k[ki]) + log_gamma(b0_k[ki]) - log_gamma(K0_GRID[ki]);
            }
            for (const auto& kv : bins) {
                const int a = kv.second.a, b = kv.second.b, n = a + b;
                if (n < 2) continue;
                for (int ki = 0; ki < 3; ++ki)
                    ll_h0_k[ki] += log_gamma(a + a0_k[ki]) + log_gamma(b + b0_k[ki]) - log_gamma(n + K0_GRID[ki]) - lb0_k[ki];
                ll_h0_k[3] += a * lp0_bin + b * lq0_bin;
            }
            int best_ki = 0;
            for (int ki = 1; ki < 4; ++ki)
                if (ll_h0_k[ki] > ll_h0_k[best_ki]) best_ki = ki;
            const double ll_h0 = ll_h0_k[best_ki];
            static constexpr double EPS_GRID[7] = {0.001, 0.005, 0.01, 0.02, 0.04, 0.07, 0.10};
            double ll_h1[7] = {0, 0, 0, 0, 0, 0, 0};
            for (const auto& kv : bins) {
                const int a = kv.second.a, b = kv.second.b, n = a + b;
                if (n < 2) continue;
                const double l0 = (best_ki == 3)
                    ? (a * lp0_bin + b * lq0_bin)
                    : (log_gamma(a + a0_k[best_ki]) + log_gamma(b + b0_k[best_ki]) - log_gamma(n + K0_GRID[best_ki]) - lb0_k[best_ki]);
                for (int ei = 0; ei < 7; ++ei) {
                    const double e = EPS_GRID[ei], lp = std::log(1.0 - e), lq = std::log(e);
                    const double l_str = logaddexp(a * lp + b * lq, a * lq + b * lp) - std::log(2.0);
                    ll_h1[ei] += logaddexp(l_str, l0) - std::log(2.0);
                }
            }
            int best_ei = 0;
            double l_mix = ll_h1[0] - ll_h0;
            for (int ei = 1; ei < 7; ++ei) {
                l_mix = logaddexp(l_mix, ll_h1[ei] - ll_h0);
                if (ll_h1[ei] > ll_h1[best_ei]) best_ei = ei;
            }
            l_mix -= std::log(7.0);
            file_eps_hat = EPS_GRID[best_ei];
            const double bf_bi = l_mix - 0.5 * std::log(std::max(2.0, (double)n_win));
            const double p_bimodal = 1.0 / (1.0 + std::exp(-std::clamp(bf_bi, -60.0, 60.0)));

            // Sort active windows deterministically by (distinct molecules desc, chrom name asc, bin asc)
            struct Win { int sc, bin, a, b, lo, hi; };
            vector<Win> wins;
            wins.reserve(n_win);
            for (const auto& kv : bins)
                if (kv.second.a + kv.second.b >= 2)
                    wins.push_back({kv.first.first, kv.first.second, kv.second.a, kv.second.b, kv.second.lo, kv.second.hi});
            std::sort(wins.begin(), wins.end(), [&](const Win& x, const Win& y) {
                const int nx = x.a + x.b, ny = y.a + y.b;
                if (nx != ny) return nx > ny;
                if (x.sc != y.sc) return S.chrom[x.sc] < S.chrom[y.sc];
                return x.bin < y.bin;
            });

            // Universal code-table-agnostic frame log-likelihood: TAA/TAG Poisson stop depletion + RNY/G1 codon phase
            auto frame_ll = [&](int sc, int s_dir, int lo, int hi) {
                string seq;
                S.G.read(sc, s_dir, s_dir ? -hi : lo, s_dir ? -lo : hi, seq);
                const int len = (int)seq.size();
                if (len < 30) return 0.0;
                double cnt[4] = {1, 1, 1, 1};
                for (char ch : seq) if ((u8)ch < 4) ++cnt[(u8)ch];
                const double tot = cnt[0] + cnt[1] + cnt[2] + cnt[3];
                const double q_stop = (cnt[3] / tot) * (cnt[0] / tot) * ((cnt[0] + cnt[2]) / tot);
                static const double w_r = std::log(0.58 / 0.42), w_g = std::log(0.60 / 0.40), w_s = std::log(20.0);
                double best = -1e18;
                for (int f = 0; f < 3; ++f) {
                    const int nc = (len - f) / 3;
                    if (nc < 10) continue;
                    int r1 = 0, y1 = 0, g1 = 0, g2 = 0, stp = 0;
                    for (int i = f; i + 3 <= len; i += 3) {
                        const u8 b0 = (u8)seq[i], b1 = (u8)seq[i + 1], b2 = (u8)seq[i + 2];
                        if (b0 > 3 || b1 > 3 || b2 > 3) continue;
                        if (b0 == 0 || b0 == 2) ++r1; else ++y1;
                        if (b0 == 2) ++g1;
                        if (b1 == 2) ++g2;
                        if (b0 == 3 && b1 == 0 && (b2 == 0 || b2 == 2)) ++stp;
                    }
                    const double mu = nc * q_stop;
                    const double ll = (0.95 * mu - stp * w_s) + 0.25 * ((r1 - y1) * w_r + (g1 - g2) * w_g);
                    if (ll > best) best = ll;
                }
                return best > -1e17 ? best : 0.0;
            };
            auto guide_hits = [&](int sc, int s_dir, int lo, int hi) {
                if (S.guide.empty()) return false;
                const auto& g = S.guide.on(sc, s_dir);
                for (Block b : g.plain) {
                    if (s_dir) b = {-b.second, -b.first};
                    if (b.first < hi && b.second > lo) return true;
                }
                for (Block b : g.span) {
                    if (s_dir) b = {-b.second, -b.first};
                    if (b.first < hi && b.second > lo) return true;
                }
                return false;
            };

            const size_t lim = std::min<size_t>(wins.size(), 512);
            if (!cf.stranded) {
                if (p_bimodal > 0.5) {
                    const double log_odds_e = std::log((1.0 - file_eps_hat) / file_eps_hat);
                    double ll_pos = 0.0, ll_neg = 0.0;
                    size_t n_ori = 0;
                    for (size_t wi = 0; wi < lim; ++wi) {
                        const auto& w = wins[wi];
                        const int lo = std::max(0, w.lo), hi = std::min(S.size[w.sc], w.hi);
                        if (hi - lo < 30) continue;
                        double q_i = 0.5;
                        if (!S.guide.empty()) {
                            const bool h0 = guide_hits(w.sc, 0, lo, hi), h1 = guide_hits(w.sc, 1, lo, hi);
                            if (h0 != h1) q_i = h0 ? 0.95 : 0.05;
                        }
                        if (q_i == 0.5 && !S.G.empty()) {
                            const double diff = frame_ll(w.sc, 0, lo, hi) - frame_ll(w.sc, 1, lo, hi);
                            q_i = 0.05 + 0.90 / (1.0 + std::exp(-std::clamp(0.25 * diff, -12.0, 12.0)));
                        }
                        if (std::abs(q_i - 0.5) < 1e-6) continue;
                        const double p_i = 1.0 / (1.0 + std::exp(-std::clamp((double)(w.a - w.b) * log_odds_e, -12.0, 12.0)));
                        ll_pos += std::log(2.0 * (p_i * q_i + (1.0 - p_i) * (1.0 - q_i)));
                        ll_neg += std::log(2.0 * (p_i * (1.0 - q_i) + (1.0 - p_i) * q_i));
                        ++n_ori;
                    }
                    const double bf_ori = std::max(ll_pos, ll_neg) - std::log(2.0);
                    if (n_ori > 0 && bf_ori > std::log(10.0)) {
                        const int inferred = ll_pos >= ll_neg ? 1 : -1;
                        library.strand[0] = library.strand[1] = inferred;
                        file_strandless = false;
                        file_p_stranded = p_bimodal;
                        LOG("intron-sparse stranded RNA-seq detected (p=%.4f, bf_orient=%.2f) -> %s-stranded",
                            file_p_stranded, bf_ori, inferred > 0 ? "forward" : "reverse");
                    } else if (library.strand[0] != 0 || library.strand[1] != 0) {
                        // Spliced reads already resolved strand cleanly while auto unspliced orientation was silent (e.g. non-coding)
                        file_p_stranded = p_bimodal;
                    }
                }
            } else {
                // Explicit --stranded forward (1) or reverse (2): verify directed concordance with -G / coding ORFs
                // when biological orientation evidence exists (recovers clean eps=0% single-strand phage/viral RNA-seq
                // while strictly rejecting unimodal biased dsDNA & Beta(0.5,0.5) dsDNA!); fall back to p_bimodal only
                // on pure non-coding libraries without -G or coding signal.
                const int dir_decl = (cf.stranded == 1) ? 1 : -1;
                struct GWin { int a, b, g; };
                vector<GWin> gwins;
                for (size_t wi = 0; wi < lim; ++wi) {
                    const auto& w = wins[wi];
                    const int lo = std::max(0, w.lo), hi = std::min(S.size[w.sc], w.hi);
                    if (hi - lo < 30) continue;
                    int g = 0;
                    if (!S.guide.empty()) {
                        const bool h0 = guide_hits(w.sc, 0, lo, hi), h1 = guide_hits(w.sc, 1, lo, hi);
                        if (h0 != h1) g = h0 ? 1 : -1;
                    }
                    if (g == 0 && !S.G.empty()) {
                        const double diff = frame_ll(w.sc, 0, lo, hi) - frame_ll(w.sc, 1, lo, hi);
                        if (std::abs(diff) >= 4.0) g = diff > 0.0 ? 1 : -1;
                    }
                    if (g != 0) gwins.push_back({w.a, w.b, g});
                }
                if (gwins.size() >= 4) {
                    static const double lb3 = 2.0 * log_gamma(3.0) - log_gamma(6.0);
                    static const double l_in = std::log(0.90), l_out = std::log(0.10), l_half = std::log(0.5);
                    double ll_sym = 0.0, ll_decl = -1e18, ll_flip = -1e18, ll_uncorr = -1e18;
                    vector<double> gw_l0(gwins.size());
                    for (size_t gi = 0; gi < gwins.size(); ++gi) {
                        const auto& gw = gwins[gi];
                        gw_l0[gi] = log_gamma(gw.a + 3.0) + log_gamma(gw.b + 3.0) - log_gamma(gw.a + gw.b + 6.0) - lb3;
                        ll_sym += gw_l0[gi];
                    }
                    int best_de = 0;
                    for (int ei = 0; ei < 7; ++ei) {
                        const double e = EPS_GRID[ei], lp = std::log(1.0 - e), lq = std::log(e);
                        double sd = 0.0, sf = 0.0, su = 0.0;
                        for (size_t gi = 0; gi < gwins.size(); ++gi) {
                            const auto& gw = gwins[gi];
                            const int sense = (dir_decl * gw.g > 0) ? gw.a : gw.b;
                            const int anti  = (dir_decl * gw.g > 0) ? gw.b : gw.a;
                            const double ls = sense * lp + anti * lq, la = anti * lp + sense * lq;
                            sd += logaddexp(l_in + ls, l_out + gw_l0[gi]);
                            sf += logaddexp(l_in + la, l_out + gw_l0[gi]);
                            su += logaddexp(l_in + logaddexp(ls, la) + l_half, l_out + gw_l0[gi]);
                        }
                        if (sd > ll_decl) ll_decl = sd, best_de = ei;
                        if (sf > ll_flip) ll_flip = sf;
                        if (su > ll_uncorr) ll_uncorr = su;
                    }
                    const double bf_dir = std::min({ll_decl - ll_sym, ll_decl - ll_flip, ll_decl - ll_uncorr})
                                        - 0.5 * std::log((double)gwins.size());
                    file_p_stranded = 1.0 / (1.0 + std::exp(-std::clamp(bf_dir, -60.0, 60.0)));
                    if (file_p_stranded > 0.5) file_eps_hat = EPS_GRID[best_de];
                } else {
                    file_p_stranded = p_bimodal;
                }
            }
        }
    }
    S.strandless = S.strandless || file_strandless;
    if (file_p_stranded > 0.0) {
        S.stranded_eps = (S.stranded_eps * S.stranded_evidence_weight + file_eps_hat * file_mols)
                       / (S.stranded_evidence_weight + file_mols);
    }
    S.stranded_evidence = (S.stranded_evidence * S.stranded_evidence_weight + file_p_stranded * file_mols)
                        / (S.stranded_evidence_weight + file_mols);
    S.stranded_evidence_weight += file_mols;
    LOG("%zu alignments, %zu used", C.records, C.used);
    for (auto& p : v)
        for (auto& x : p) x.library = library;
    for (size_t c = 0; c < number.size(); ++c) std::move(v[c + number.size()].begin(), v[c + number.size()].end(), std::back_inserter(S.other[number[c]]));
    v.resize(number.size());
    gather(v, cf.cells, cf.th);
    for (size_t c = 0; c < number.size(); ++c) std::move(v[c].begin(), v[c].end(), std::back_inserter(S.read[number[c]]));
    if (!file_splits.empty()) {
        for (auto& sp : file_splits) {
            const int k = (sp.flags & 4) ? 1 : 0;
            const int ls = library.strand[k];
            if (ls == 0 || ls == Library::FORWARD || file_strandless) {
                sp.lib_s = 2;
            } else {
                const bool first = (sp.flags & 4) || (sp.flags & 8);
                const u8 dir = (u8)((bool)sp.align_s == first);
                sp.lib_s = (u8)(dir ^ (u8)(ls < 0));
            }
        }
        S.splits.insert(S.splits.end(), file_splits.begin(), file_splits.end());
        S.split_file_molecules += file_mols;
    }
    if (!file_cross.empty())
        S.cross_mates.insert(S.cross_mates.end(), file_cross.begin(), file_cross.end());
}

static Sample read_sample(const vector<string>& paths, const string& genome, const string& guide, const Cfg& cf) {
    static constexpr int LONG = Reads::LONG;
    Sample S;
    Reads::Count C;
    if (cf.cells) S.cells.reset(new Cells(cf.cell_tag, cf.umi_tag, cf.umis));
    for (auto& p : paths) chromosomes(Bam(p, cf.th, genome, cf.htslib), p, S);
    const size_t n_bam_chroms = S.chrom.size();
    if (!guide.empty()) {
        S.guide.read(guide, S.number, S.chrom.size(), cf.estimate_only, [&](const string& cname, int min_len) {
            const int k = (int)S.chrom.size();
            S.number.emplace(cname, k);
            S.chrom.push_back(cname);
            S.size.push_back(min_len);
            S.bam_min_size.push_back(min_len);
            S.bam_len_conflict.push_back(0);
            S.read.push_back({});
            S.other.push_back({});
            return k;
        });
    }
    if (!genome.empty()) {
        S.G.open(genome, S.chrom);
        for (size_t c = n_bam_chroms; c < S.chrom.size(); ++c)
            if (S.G.size(c) > S.size[c]) S.size[c] = S.G.size(c);
    }
    for (size_t k = 0; k < paths.size(); ++k) read_file(paths[k], k, cf, S, C);
    // Validate @SQ and --ref lengths ONLY on chromosomes that actually have alignments:
    // permits sliced prefix FASTAs (e.g., chr9.4M.fa) when all reads lie inside the FASTA prefix,
    // and ignores empty unused contigs with differing header lengths across BAMs!
    for (size_t c = 0; c < n_bam_chroms; ++c) {
        const int max_end = c < C.raw_end.size() ? C.raw_end[c] : 0;
        if (max_end <= 0) continue;
        if (S.bam_len_conflict[c] && max_end > S.bam_min_size[c])
            fail("chromosome " + S.chrom[c] + " has conflicting lengths across input alignment files");
        if (!genome.empty() && S.G.size(c) && S.G.size(c) != S.size[c]) {
            if (max_end > S.G.size(c))
                fail("chromosome " + S.chrom[c] + " genome length (" + std::to_string(S.G.size(c)) +
                     " bp) is shorter than aligned reads (" + std::to_string(max_end) + " bp)");
            LOG("note: chromosome %s length differs between BAM header (%d) and FASTA (%d); all reads fit within %d bp",
                S.chrom[c].c_str(), S.size[c], S.G.size(c), max_end);
        }
    }
    if (paths.size() > 1) gather(S.read, cf.cells, cf.th);
    S.total_molecules = (double)C.pairs + (double)C.single;
    if (S.G.empty() || S.splits.empty()) {
        S.splits.clear(); S.splits.shrink_to_fit();
        S.cross_mates.clear(); S.cross_mates.shrink_to_fit();
    }
    const auto& l = C.length;
    const double shown = std::accumulate(l.begin(), l.end(), 0.0);
    if (shown > 0) {
        double s = 0, w = 0;
        for (int i = 0; i <= LONG; ++i) s += l[i] * i;
        S.fragment = s / shown;
        for (int i = 0; i <= LONG && w <= 0.995 * shown; ++i) w += l[i], S.longest = i;
    } else if (C.single) {
        S.fragment = C.bases / C.single;
    }
    S.lengths = l;
    for (double& x : S.lengths) x /= std::max(1.0, shown);
    if (C.pairs + C.single > C.whole) S.piece = (C.pairs * S.fragment + C.bases - C.whole_bases) / (C.pairs + C.single - C.whole);
    if (C.whole) S.whole = C.whole_bases / C.whole;
    S.wrong = std::min(0.25, C.wrong / C.aligned);
    if (C.elsewhere[0] > 0) S.listed = std::min(1.0, C.elsewhere[1] / C.elsewhere[0]);
    S.places_.assign(LONG + 1, 0);
    double shorter = 0, sum = 0;
    for (int i = 0; i <= LONG; ++i) {
        shorter = shown > 0 ? shorter + l[i] / shown : i >= S.fragment;
        sum += shorter;
        S.places_[i] = shorter > 0 ? sum / shorter : 1;
    }
    S.wholes = C.whole ? C.whole / std::max(1.0, (double)C.pairs + C.single - C.whole) * S.places(S.whole) : 0;
    size_t f = 0, bytes = 0;
    for (auto& v : S.read)
        for (auto& x : v) f += x.different, bytes += x.bytes();
    LOG("%zu different molecules, %zu pairs of which %zu overlap; mean length %.0f", f, C.pairs, C.joined,
        (C.pairs * S.fragment + C.bases) / std::max<double>(1, C.pairs + C.single));
    return S;
}

}  // namespace weft::rg
