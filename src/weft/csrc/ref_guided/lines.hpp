// The transcripts as they are written: a GTF file, and their sequences.
#pragma once
#include "genes.hpp"

namespace weft::rg {

struct Partial {  // a transcript of the annotation of which the molecules show a part only, see Partly
    int segment, strand, shown, introns;  // so many of so many introns
    vector<Block> exon;                   // along the chromosome
    float p;
};
struct Line {  // a transcript as it is written
    int chrom, strand, segment, gene;
    Block first;                    // its first exon on the chromosome
    const Transcript* t = nullptr;  // or a gene without introns,
    const Alone* alone = nullptr;
    const Partial* part = nullptr;  // or one that is shown in part
    vector<Block> own;              // or one with exons of its own, which cells connect
    float p, rate = 0, cov = 0;
    bool spliced = true;  // no: all of a gene, before its introns are taken out
    explicit Line(const Transcript* t_)
        : chrom(t_->home->chrom), strand(t_->home->strand), segment(t_->home->segment), gene(t_->home->number),
          first(t_->exon(strand ? -1 : 0)), t(t_), p(t_->p) {
        if (strand) first = {-first.second, -first.first};
    }
    Line(const Segment& s, int segment_, const Alone& a)
        : chrom(s.chrom), strand(a.strand), segment(segment_), gene(-1), first(a.lo, a.hi), alone(&a), p(a.p) {}
    Line(const Segment& s, const Partial& a)
        : chrom(s.chrom), strand(a.strand), segment(a.segment), gene(-1), first(a.exon[0]), part(&a), p(a.p) {}
    Line(const Line& like, vector<Block>&& exon, double p_, double rate_, double cov_)
        : chrom(like.chrom), strand(like.strand), segment(like.segment), gene(like.gene), first(exon[0]), own(std::move(exon)),
          p(p_), rate(rate_), cov(cov_) {}
    vector<Block> exons() const { return t ? t->exons() : alone ? vector<Block>{first} : part ? part->exon : own; }
};
// The genes without introns
static vector<Line> single(const Sample& S, double least) {
    vector<Line> v;
    for (auto& s : S.segment)
        for (auto& g : s.alone)
            if (g.p >= least && !g.known) v.emplace_back(s, &s - &S.segment[0], g);
    return v;
}
// A transcript without a gene is of that of another one, if one of their exons overlap
static void name(vector<Line>& v) {
    vector<int> up(v.size());
    std::iota(up.begin(), up.end(), 0);
    auto root = [&](int x) {
        while (up[x] != x) x = up[x] = up[up[x]];
        return x;
    };
    std::map<pair<int, int>, vector<tuple<int, int, int>>> exon;  // by strand of a chromosome: begin, end, transcript
    for (auto& t : v)
        if (t.gene < 0) exon[{t.chrom, t.strand}];
    for (size_t k = 0; k < v.size(); ++k) {
        const auto e = exon.find({v[k].chrom, v[k].strand});
        if (e == exon.end()) continue;
        for (auto& b : v[k].exons()) e->second.push_back({b.first, b.second, (int)k});
    }
    for (auto& x : exon) {
        std::sort(x.second.begin(), x.second.end());
        int last = -1, end = INT32_MIN;
        for (auto& [lo, hi, k] : x.second) {
            if (lo < end) {
                const int a = root(k), b = root(last);
                if (a != b && v[a].gene < 0)
                    up[a] = b;
                else if (a != b && v[b].gene < 0)
                    up[b] = a;
            }
            if (hi > end) end = hi, last = k;
        }
    }
    for (size_t k = 0; k < v.size(); ++k) {
        const int r = root(k);
        if (v[k].gene < 0) v[k].gene = v[r].gene < 0 ? -1 - r : v[r].gene;
    }
}
// By place, the chromosomes by name; and which transcript of which gene each is, from one on
struct Lines {
    vector<Line> v;
    vector<pair<int, int>> id;
    Lines(const Sample& S, vector<Line>&& lines) : v(std::move(lines)) {
        std::sort(v.begin(), v.end(), [&](const Line& a, const Line& b) {
            if (a.chrom != b.chrom) return S.chrom[a.chrom] < S.chrom[b.chrom];
            if (a.first != b.first) return a.first < b.first;
            const auto x = a.exons(), y = b.exons();
            return x != y ? x < y : a.strand < b.strand;
        });
        std::map<tuple<int, int, int>, pair<int, int>> gene;  // number, transcripts so far
        for (auto& t : v) {
            const auto g = gene.emplace(std::make_tuple(t.chrom, t.strand, t.gene), pair<int, int>((int)gene.size() + 1, 0));
            id.push_back({g.first->second.first, ++g.first->second.second});
        }
    }
    string gene(size_t i) const { return "G" + std::to_string(id[i].first); }
    string transcript(size_t i) const { return gene(i) + "." + std::to_string(id[i].second); }
};

class File {  // that is written; what cannot be written is an error
    const string path;
    struct Close {
        void operator()(FILE* f) const { fclose(f); }
    };
    std::unique_ptr<FILE, Close> f;

  public:
    explicit File(const string& p) : path(p), f(fopen(p.c_str(), "w")) {
        if (!f) fail("cannot write " + path, CANNOT_WRITE);
    }
    operator FILE*() const { return f.get(); }
    void close() {
        const bool bad = ferror(f.get());
        if (fclose(f.release()) || bad) fail("cannot write " + path, CANNOT_WRITE);
    }
};
static void write(const string& path, const string& sequences, const Sample& S, const Lines& L) {
    File f(path);
    std::unique_ptr<File> fa;
    if (!sequences.empty()) fa.reset(new File(sequences));
#ifdef WEFT_VERSION_STR
    fprintf(f, "# WEFT v%s reference-guided isoform assembly\n", WEFT_VERSION_STR);
#endif
    fprintf(f, "# found_again: probability that another, independent sample shows the transcript%s\n",
            S.guide.empty() ? "" : "; beside an annotation, that it is real");
    float most = 0;
    for (auto& t : L.v) most = std::max(most, t.rate);
    Sum all;  // as shares of the greatest rate, since rates can be as small as any number
    for (auto& t : L.v) all += most > 0 ? t.rate / most : 0;
    for (size_t k = 0; k < L.v.size(); ++k) {
        const Line& t = L.v[k];
        const string id = "gene_id \"" + L.gene(k) + "\"; transcript_id \"" + L.transcript(k) + "\";";
        const char* c = S.chrom[t.chrom].c_str();
        const char s = S.strandless ? '.' : "+-"[t.strand];
        const int score = std::lround(1000 * t.p);
        const vector<Block> exon = t.exons();
        const auto known = S.guide.called(t.chrom, t.strand, exon);
        string more = t.own.empty() ? "" : " cross_cell_phased \"true\"; phasing_certified \"true\"; unphased_bridges \"0\";";
        if (!known.transcript.empty()) more += " reference_id \"" + known.transcript + "\"; ref_gene_id \"" + known.gene + "\";";
        if (!known.symbol.empty()) more += " ref_gene_name \"" + known.symbol + "\";";
        if (t.part) more += " introns_shown \"" + std::to_string(t.part->shown) + "/" + std::to_string(t.part->introns) + "\";";
        fprintf(f, "%s\tweft\ttranscript\t%d\t%d\t%d\t%c\t.\t%s cov \"%.3f\"; TPM \"%.3f\"; found_again \"%.4f\";%s\n", c,
                exon[0].first + 1, exon.back().second, score, s, id.c_str(), t.cov,
                all > 0 ? 1e6 * (t.rate / most) / all : 0.0, t.p, more.c_str());
        for (size_t i = 0; i < exon.size(); ++i)
            fprintf(f, "%s\tweft\texon\t%d\t%d\t%d\t%c\t.\t%s exon_number \"%zu\";\n", c, exon[i].first + 1,
                    exon[i].second, score, s, id.c_str(), i + 1);
        if (!fa) continue;
        string q;
        for (size_t i = 0; i < exon.size(); ++i) {
            const Block& e = exon[t.strand ? exon.size() - 1 - i : i];
            S.G.read(t.chrom, t.strand, t.strand ? -e.second : e.first, t.strand ? -e.first : e.second, q);
        }
        for (char& x : q) x = "ACGTN"[(int)x];
        fprintf(*fa, ">%s %s:%d-%d(%c)\n%s\n", L.transcript(k).c_str(), c, exon[0].first + 1, exon.back().second, s, q.c_str());
    }
    f.close();
    if (fa) fa->close();
}

}  // namespace weft::rg
