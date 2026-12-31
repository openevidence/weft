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
    vector<vector<Coded>> other;  // other alignments of reads than the first ones
    vector<Segment> segment;     // and after that
    std::unique_ptr<Cells> cells;           // if they are of interest
    Guide guide;                            // an annotation, if one is given
    bool strandless = false;                // nothing tells the strand of the transcripts: all are written without one
    double total_molecules = 0;             // mapped molecules (pairs + single reads) for FPKM normalization
    double piece = 200;          // mean length of a molecule that is no whole one, as far as it is seen
    double fragment = 200;       // the same for pairs and short reads
    double longest = 600;        // 99.5% of these are shorter
    double wrong = 0.01;         // share of the aligned bases that differ from the genome
    double whole = 0;            // mean length of the reads that show a whole molecule
    double wholes = 0;           // how many of these there are for one fragment per place on their transcripts
    double listed = 0;           // share of the other places of reads that is in the files
    Lasting lasting;
    size_t raw_introns = 0, kept_introns = 0;  // observed distinct spliced junctions and surviving real ones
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
    {
        Bam B(path, cf.th, cf.genome_path, cf.htslib);
        number = chromosomes(B, path, S);
        v = Reads(B, S.G, S.guide, number, S.cells.get(), cf.D, cf.th, file).all(B, C);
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
    if (C.silent > spliced) {
        LOG("%.0f of %.0f spliced alignments have no strand: neither a tag (XS or ts) nor the usual splice sites",
            C.silent, C.silent + spliced);
        if (S.G.empty() && !cf.estimate_only && (!cf.stranded || cf.stranded == 3))
            library.strand[0] = library.strand[1] = Library::FORWARD, S.strandless = true;
    }
    LOG("%zu alignments, %zu used", C.records, C.used);
    for (auto& p : v)
        for (auto& x : p) x.library = library;
    for (size_t c = 0; c < number.size(); ++c) std::move(v[c + number.size()].begin(), v[c + number.size()].end(), std::back_inserter(S.other[number[c]]));
    v.resize(number.size());
    gather(v, cf.cells, cf.th);
    for (size_t c = 0; c < number.size(); ++c) std::move(v[c].begin(), v[c].end(), std::back_inserter(S.read[number[c]]));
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
