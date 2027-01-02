// The transcripts as they are written: a GTF file, their sequences, gene abundance table (-A), and Ballgown/tximport tables (-B).
#pragma once
#include <sys/stat.h>
#include <cerrno>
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
    vector<Block> own;              // or one with exons of its own, which cells connect, or a -e guide transcript
    float p, rate = 0, cov = 0;
    double est_counts = 0;          // expected molecule/fragment count from joint EM quantification
    int guide_entry = -1;           // index into Sample::guide.entries in -e (--estimate-only) mode
    bool spliced = true;            // no: all of a gene, before its introns are taken out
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
    Line(int chrom_, int strand_, int segment_, int gene_, vector<Block>&& exon_, int guide_entry_)
        : chrom(chrom_), strand(strand_), segment(segment_), gene(gene_), first(exon_[0]), own(std::move(exon_)),
          p(1.0f), guide_entry(guide_entry_) {}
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
    const Sample* sample = nullptr;
    vector<Line> v;
    vector<pair<int, int>> id;
    Lines(const Sample& S, vector<Line>&& lines) : sample(&S), v(std::move(lines)) {
        std::sort(v.begin(), v.end(), [&](const Line& a, const Line& b) {
            if (a.chrom != b.chrom) return S.chrom[a.chrom] < S.chrom[b.chrom];
            if (a.first != b.first) return a.first < b.first;
            const auto x = a.exons(), y = b.exons();
            if (x != y) return x < y;
            if (a.strand != b.strand) return a.strand < b.strand;
            if (a.guide_entry >= 0 && b.guide_entry >= 0)
                return S.guide.entries[a.guide_entry].transcript_id < S.guide.entries[b.guide_entry].transcript_id;
            return a.guide_entry < b.guide_entry;
        });
        std::map<tuple<int, int, int>, pair<int, int>> gene;  // number, transcripts so far
        for (auto& t : v) {
            const auto g = gene.emplace(std::make_tuple(t.chrom, t.strand, t.gene), pair<int, int>((int)gene.size() + 1, 0));
            id.push_back({g.first->second.first, ++g.first->second.second});
        }
    }
    string gene(size_t i) const {
        if (v[i].guide_entry >= 0 && sample) return sample->guide.entries[v[i].guide_entry].gene_id;
        return "G" + std::to_string(id[i].first);
    }
    string transcript(size_t i) const {
        if (v[i].guide_entry >= 0 && sample) return sample->guide.entries[v[i].guide_entry].transcript_id;
        return gene(i) + "." + std::to_string(id[i].second);
    }
};

class File {  // supports plain files, genuine gzip (.gz via zlib gzopen), and stdout ("-")
    const string path;
    FILE* fp = nullptr;
    gzFile gz = nullptr;
    bool is_stdout = false;
    bool closed = false;

    static bool ends_with_gz(const string& p) {
        return p.size() >= 3 && p.compare(p.size() - 3, 3, ".gz") == 0;
    }

  public:
    explicit File(const string& p) : path(p) {
        if (p == "-") {
            fp = stdout;
            is_stdout = true;
        } else if (ends_with_gz(p)) {
            gz = gzopen(p.c_str(), "wb");
            if (!gz) fail("cannot write " + path, CANNOT_WRITE);
            gzbuffer(gz, 1 << 18);
        } else {
            fp = fopen(p.c_str(), "w");
            if (!fp) fail("cannot write " + path, CANNOT_WRITE);
        }
    }
    ~File() {
        if (!closed) {
            if (gz) gzclose(gz);
            else if (fp && !is_stdout) fclose(fp);
        }
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    void write_bytes(const void* data, size_t n) {
        if (!n) return;
        if (gz) {
            const char* cur = static_cast<const char*>(data);
            size_t left = n;
            while (left > 0) {
                const unsigned chunk = (unsigned)std::min<size_t>(left, 1u << 28);
                if (gzwrite(gz, cur, chunk) != (int)chunk) fail("cannot write " + path, CANNOT_WRITE);
                cur += chunk;
                left -= chunk;
            }
        } else {
            if (fwrite(data, 1, n, fp) != n) fail("cannot write " + path, CANNOT_WRITE);
        }
    }
    void printf(const char* fmt, ...) {
        va_list ap, ap2;
        va_start(ap, fmt);
        if (!gz) {
            if (vfprintf(fp, fmt, ap) < 0) {
                va_end(ap);
                fail("cannot write " + path, CANNOT_WRITE);
            }
            va_end(ap);
            return;
        }
        va_copy(ap2, ap);
        char stack_buf[4096];
        const int need = vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap);
        va_end(ap);
        if (need < 0) {
            va_end(ap2);
            fail("cannot write " + path, CANNOT_WRITE);
        }
        if ((size_t)need < sizeof(stack_buf)) {
            va_end(ap2);
            write_bytes(stack_buf, (size_t)need);
        } else {
            string big((size_t)need + 1, '\0');
            vsnprintf(big.data(), big.size(), fmt, ap2);
            va_end(ap2);
            write_bytes(big.data(), (size_t)need);
        }
    }
    void close() {
        if (closed) return;
        closed = true;
        if (gz) {
            gzFile g = gz;
            gz = nullptr;
            if (gzclose(g) != Z_OK) fail("cannot write " + path, CANNOT_WRITE);
        } else if (fp) {
            FILE* h = fp;
            fp = nullptr;
            if (is_stdout) {
                if (fflush(h) != 0 || ferror(h)) fail("cannot write stdout", CANNOT_WRITE);
            } else {
                const bool bad = ferror(h) != 0;
                if (fclose(h) != 0 || bad) fail("cannot write " + path, CANNOT_WRITE);
            }
        }
    }
};

struct Norm {
    float most = 0;
    double all = 0;
    double fpkm_denom = 0;
    static Norm from(const Sample& S, const Lines& L,
                     const vector<double>& extra_rates = {}, const vector<double>& extra_counts = {}) {
        Norm N;
        for (auto& t : L.v) N.most = std::max(N.most, t.rate);
        for (double r : extra_rates) N.most = std::max(N.most, (float)r);
        Sum all_r, sum_c;
        for (auto& t : L.v) {
            all_r += N.most > 0 ? t.rate / N.most : 0.0;
            sum_c += t.est_counts;
        }
        for (double r : extra_rates) all_r += N.most > 0 ? r / N.most : 0.0;
        for (double c : extra_counts) sum_c += c;
        N.all = (double)all_r;
        N.fpkm_denom = std::max(S.total_molecules, (double)sum_c);
        return N;
    }
    double tpm(const Line& t) const { return all > 0 && most > 0 ? 1e6 * (t.rate / most) / all : 0.0; }
    double tpm_rate(double r) const { return all > 0 && most > 0 ? 1e6 * (r / most) / all : 0.0; }
    double fpkm(const Line& t, int tx_len) const {
        return fpkm_denom > 0 && tx_len > 0 ? 1e9 * t.est_counts / ((double)tx_len * fpkm_denom) : 0.0;
    }
};

struct BallgownExtra {
    int chrom = 0, strand = 0;
    string t_name, gene_id, gene_name;
    vector<Block> exons;
    double cov = 0.0, fpkm = 0.0;
};

static void write(const string& path, const string& sequences, const Sample& S, const Lines& L,
                  const Norm* shared_norm = nullptr, const std::function<void(File&, File*, const Norm&)>& extra = nullptr) {
    File f(path);
    std::unique_ptr<File> fa;
    if (!sequences.empty()) fa.reset(new File(sequences));
#ifdef WEFT_VERSION_STR
    f.printf("# WEFT v%s reference-guided isoform assembly\n", WEFT_VERSION_STR);
#endif
    f.printf("# found_again: probability that another, independent sample shows the transcript%s\n",
             S.guide.empty() ? "" : "; beside an annotation, that it is real");
    const Norm N = shared_norm ? *shared_norm : Norm::from(S, L);
    for (size_t k = 0; k < L.v.size(); ++k) {
        const Line& t = L.v[k];
        const string gid = L.gene(k), tid = L.transcript(k);
        const string id = "gene_id \"" + gid + "\"; transcript_id \"" + tid + "\";";
        const char* c = S.chrom[t.chrom].c_str();
        const char s = S.strandless ? '.' : "+-"[t.strand];
        const int score = std::lround(1000 * t.p);
        const vector<Block> exon = t.exons();
        int tx_len = 0;
        for (const Block& b : exon) tx_len += b.second - b.first;
        const double tpm = N.tpm(t), fpkm = N.fpkm(t, tx_len);

        string more = t.own.empty() || t.guide_entry >= 0
                          ? ""
                          : " cross_cell_phased \"true\"; phasing_certified \"true\"; unphased_bridges \"0\";";
        if (t.guide_entry >= 0) {
            const auto& ge = S.guide.entries[t.guide_entry];
            if (!ge.gene_name.empty())
                more += " gene_name \"" + ge.gene_name + "\"; ref_gene_name \"" + ge.gene_name + "\";";
            if (!ge.reference_id.empty()) more += " reference_id \"" + ge.reference_id + "\";";
            if (!ge.ref_gene_id.empty()) more += " ref_gene_id \"" + ge.ref_gene_id + "\";";
        } else {
            const auto known = S.guide.called(t.chrom, t.strand, exon);
            if (!known.transcript.empty())
                more += " reference_id \"" + known.transcript + "\"; ref_gene_id \"" + known.gene + "\";";
            if (!known.symbol.empty())
                more += " gene_name \"" + known.symbol + "\"; ref_gene_name \"" + known.symbol + "\";";
        }
        if (t.part)
            more += " introns_shown \"" + std::to_string(t.part->shown) + "/" + std::to_string(t.part->introns) + "\";";
        f.printf(
                "%s\tweft\ttranscript\t%d\t%d\t%d\t%c\t.\t%s cov \"%.3f\"; FPKM \"%.3f\"; TPM \"%.3f\"; est_counts \"%.3f\"; found_again \"%.4f\";%s\n",
                c, exon[0].first + 1, exon.back().second, score, s, id.c_str(), t.cov, fpkm, tpm, t.est_counts, t.p, more.c_str());
        for (size_t i = 0; i < exon.size(); ++i)
            f.printf("%s\tweft\texon\t%d\t%d\t%d\t%c\t.\t%s exon_number \"%zu\"; cov \"%.3f\";\n", c, exon[i].first + 1,
                     exon[i].second, score, s, id.c_str(), i + 1, t.cov);
        if (!fa) continue;
        string q;
        for (size_t i = 0; i < exon.size(); ++i) {
            const Block& e = exon[t.strand ? exon.size() - 1 - i : i];
            S.G.read(t.chrom, t.strand, t.strand ? -e.second : e.first, t.strand ? -e.first : e.second, q);
        }
        for (char& x : q) x = "ACGTN"[(int)x];
        fa->printf(">%s %s:%d-%d(%c)\n%s\n", tid.c_str(), c, exon[0].first + 1, exon.back().second, s, q.c_str());
    }
    if (extra) extra(f, fa.get(), N);
    f.close();
    if (fa) fa->close();
}

// StringTie-compatible gene abundance table (-A) with est_counts for DESeq2/edgeR/nf-core/rnaseq
static void write_gene_abund(const string& path, const Sample& S, const Lines& L,
                             const Norm* shared_norm = nullptr, const std::function<void(File&, const Norm&)>& extra = nullptr) {
    File f(path);
    f.printf("Gene ID\tGene Name\tReference\tStrand\tStart\tEnd\tCoverage\tFPKM\tTPM\test_counts\n");
    const Norm N = shared_norm ? *shared_norm : Norm::from(S, L);
    struct GeneRow {
        string gene_id, gene_name, chrom;
        char strand = '+';
        int start = INT32_MAX, end = 0;
        double cov = 0, fpkm = 0, tpm = 0, est_counts = 0;
    };
    vector<GeneRow> rows;
    std::unordered_map<string, size_t> index;
    for (size_t k = 0; k < L.v.size(); ++k) {
        const Line& t = L.v[k];
        const string gid = L.gene(k);
        const vector<Block> exon = t.exons();
        int tx_len = 0;
        for (const Block& b : exon) tx_len += b.second - b.first;
        string gname;
        if (t.guide_entry >= 0) {
            gname = S.guide.entries[t.guide_entry].gene_name;
        } else {
            gname = S.guide.called(t.chrom, t.strand, exon).symbol;
        }
        const char st_ch = S.strandless ? '.' : "+-"[t.strand];
        const string gkey = S.chrom[t.chrom] + "\t" + st_ch + "\t" + gid;
        auto [it, ins] = index.emplace(gkey, rows.size());
        if (ins) {
            GeneRow r;
            r.gene_id = gid;
            r.gene_name = gname;
            r.chrom = S.chrom[t.chrom];
            r.strand = S.strandless ? '.' : "+-"[t.strand];
            rows.push_back(std::move(r));
        }
        GeneRow& r = rows[it->second];
        if (r.gene_name.empty() && !gname.empty()) r.gene_name = gname;
        r.start = std::min(r.start, exon[0].first + 1);
        r.end = std::max(r.end, exon.back().second);
        r.cov += t.cov;
        r.fpkm += N.fpkm(t, tx_len);
        r.tpm += N.tpm(t);
        r.est_counts += t.est_counts;
    }
    for (const auto& r : rows) {
        f.printf("%s\t%s\t%s\t%c\t%d\t%d\t%.6f\t%.6f\t%.6f\t%.6f\n",
                 r.gene_id.c_str(), r.gene_name.empty() ? "-" : r.gene_name.c_str(),
                 r.chrom.c_str(), r.strand, r.start, r.end, r.cov, r.fpkm, r.tpm, r.est_counts);
    }
    if (extra) extra(f, N);
    f.close();
}

// Ballgown & Bioconductor tximport(type="stringtie") tables (-B): t_data, e_data, i_data, e2t, i2t
static void write_ballgown(const string& dir, const Sample& S, const Lines& L,
                           const Norm* shared_norm = nullptr, const vector<BallgownExtra>& extra_tx = {}) {
    // Portable recursive mkdir (compatible with macOS 10.13 universal2 SDK where std::filesystem is unavailable)
    for (size_t i = 1; i <= dir.size(); ++i) {
        if (i == dir.size() || dir[i] == '/') {
            const string sub = dir.substr(0, i);
            if (!sub.empty() && ::mkdir(sub.c_str(), 0777) != 0 && errno != EEXIST) {
                struct stat st{};
                if (::stat(sub.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
                    fail("cannot create Ballgown output directory " + dir, CANNOT_WRITE);
            }
        }
    }
    {
        struct stat st{};
        if (::stat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
            fail("cannot create Ballgown output directory " + dir, CANNOT_WRITE);
    }

    const Norm N = shared_norm ? *shared_norm : Norm::from(S, L);
    struct FeatureKey {
        int chrom, strand, start, end;  // 0-based half-open [start, end)
        bool operator<(const FeatureKey& o) const {
            return std::tie(chrom, strand, start, end) < std::tie(o.chrom, o.strand, o.start, o.end);
        }
        bool operator==(const FeatureKey& o) const {
            return chrom == o.chrom && strand == o.strand && start == o.start && end == o.end;
        }
    };
    vector<FeatureKey> exons, introns;
    vector<vector<Block>> tx_exons(L.v.size());
    for (size_t k = 0; k < L.v.size(); ++k) {
        tx_exons[k] = L.v[k].exons();
        const int sk = S.strandless ? 0 : L.v[k].strand;
        for (const Block& b : tx_exons[k]) exons.push_back({L.v[k].chrom, sk, b.first, b.second});
        for (size_t i = 0; i + 1 < tx_exons[k].size(); ++i)
            introns.push_back({L.v[k].chrom, sk, tx_exons[k][i].second, tx_exons[k][i + 1].first});
    }
    for (const auto& ex_t : extra_tx) {
        const int sk = S.strandless ? 0 : ex_t.strand;
        for (const Block& b : ex_t.exons) exons.push_back({ex_t.chrom, sk, b.first, b.second});
        for (size_t i = 0; i + 1 < ex_t.exons.size(); ++i)
            if (ex_t.exons[i].second < ex_t.exons[i + 1].first)
                introns.push_back({ex_t.chrom, sk, ex_t.exons[i].second, ex_t.exons[i + 1].first});
    }
    std::sort(exons.begin(), exons.end());
    exons.erase(std::unique(exons.begin(), exons.end()), exons.end());
    std::sort(introns.begin(), introns.end());
    introns.erase(std::unique(introns.begin(), introns.end()), introns.end());

    // Measure exact per-exon and per-intron read counts from S.segment
    struct ExonStat {
        double rcount = 0, ucount = 0, mrcount = 0, bases = 0, mbases = 0;
    };
    struct IntronStat {
        double rcount = 0, ucount = 0, mrcount = 0;
    };
    vector<ExonStat> ex_stat(exons.size());
    vector<IntronStat> in_stat(introns.size());

    // Index exons and introns by (chrom, strand) with prefix-max end for exact O(log N) overlap lookup
    const size_t n_cs = 2 * S.chrom.size();
    vector<pair<size_t, size_t>> ex_range(n_cs, {0, 0}), in_range(n_cs, {0, 0});
    vector<int> ex_max_end(exons.size(), 0);
    for (size_t i = 0; i < exons.size();) {
        size_t j = i;
        int cur_max = 0;
        while (j < exons.size() && exons[j].chrom == exons[i].chrom && exons[j].strand == exons[i].strand) {
            cur_max = std::max(cur_max, exons[j].end);
            ex_max_end[j] = cur_max;
            ++j;
        }
        ex_range[2 * exons[i].chrom + exons[i].strand] = {i, j};
        i = j;
    }
    for (size_t i = 0; i < introns.size();) {
        size_t j = i;
        while (j < introns.size() && introns[j].chrom == introns[i].chrom && introns[j].strand == introns[i].strand) ++j;
        in_range[2 * introns[i].chrom + introns[i].strand] = {i, j};
        i = j;
    }

    for (const Segment& seg : S.segment) {
        if (seg.part.empty()) continue;
        const int c = seg.chrom;
        Source src(seg.part);
        src.each([&](const Molecules& M, size_t i) {
            const int n = M.blocks(i), cut = M.cut[i];
            const Block* b = M[i];
            const int ms = M.strand(i);
            const double raw_n = (double)M.copies[i];
            const double uniq_n = M.places[i] == 1 ? raw_n : 0.0;
            const double wt_n = (double)M.weight(i);
            for (int s : {0, 1}) {
                if (ms < 2 && ms != s) continue;
                const auto [ea, eb] = ex_range[2 * c + s];
                if (ea < eb) {
                    const int m_lo = b[0].first, m_hi = b[n - 1].second;
                    // Exact binary search: first exon where prefix max end > m_lo
                    size_t lo = ea, hi = eb;
                    while (lo < hi) {
                        const size_t mid = lo + (hi - lo) / 2;
                        if (ex_max_end[mid] <= m_lo)
                            lo = mid + 1;
                        else
                            hi = mid;
                    }
                    // Scan candidate exons overlapping [m_lo, m_hi)
                    for (size_t ei = lo; ei < eb && exons[ei].start < m_hi; ++ei) {
                        int ov = 0;
                        for (int k = 0; k < n; ++k) {
                            const int a = std::max(b[k].first, exons[ei].start);
                            const int z = std::min(b[k].second, exons[ei].end);
                            if (z > a) ov += z - a;
                        }
                        if (ov > 0) {
                            ex_stat[ei].rcount += raw_n;
                            ex_stat[ei].ucount += uniq_n;
                            ex_stat[ei].mrcount += wt_n;
                            ex_stat[ei].bases += raw_n * ov;
                            ex_stat[ei].mbases += wt_n * ov;
                        }
                    }
                }
                const auto [ia, ib] = in_range[2 * c + s];
                if (ia < ib) {
                    for (int k = 0; k + 1 < n; ++k) {
                        if (k + 1 == cut) continue;
                        const FeatureKey key{c, s, b[k].second, b[k + 1].first};
                        auto it = std::lower_bound(introns.begin() + ia, introns.begin() + ib, key);
                        if (it != introns.begin() + ib && *it == key) {
                            const size_t ii = (size_t)(it - introns.begin());
                            in_stat[ii].rcount += raw_n;
                            in_stat[ii].ucount += uniq_n;
                            in_stat[ii].mrcount += wt_n;
                        }
                    }
                }
            }
        });
    }

    auto join_path = [&](const char* fname) {
        return (!dir.empty() && dir.back() == '/') ? (dir + fname) : (dir + "/" + fname);
    };

    // 1. t_data.ctab (12 exact columns consumed by tximport(type="stringtie") & Ballgown)
    {
        File f(join_path("t_data.ctab"));
        f.printf("t_id\tchr\tstrand\tstart\tend\tt_name\tnum_exons\tlength\tgene_id\tgene_name\tcov\tFPKM\n");
        for (size_t k = 0; k < L.v.size(); ++k) {
            const Line& t = L.v[k];
            const auto& ex = tx_exons[k];
            int tx_len = 0;
            for (const Block& b : ex) tx_len += b.second - b.first;
            const string gid = L.gene(k), tid = L.transcript(k);
            string gname;
            if (t.guide_entry >= 0)
                gname = S.guide.entries[t.guide_entry].gene_name;
            else
                gname = S.guide.called(t.chrom, t.strand, ex).symbol;
            const char s = S.strandless ? '.' : "+-"[t.strand];
            f.printf("%zu\t%s\t%c\t%d\t%d\t%s\t%zu\t%d\t%s\t%s\t%.6f\t%.6f\n",
                    k + 1, S.chrom[t.chrom].c_str(), s, ex[0].first + 1, ex.back().second,
                    tid.c_str(), ex.size(), tx_len, gid.c_str(), gname.empty() ? "." : gname.c_str(),
                    (double)t.cov, N.fpkm(t, tx_len));
        }
        for (size_t j = 0; j < extra_tx.size(); ++j) {
            const auto& ex_t = extra_tx[j];
            if (ex_t.exons.empty()) continue;
            int tx_len = 0;
            for (const Block& b : ex_t.exons) tx_len += b.second - b.first;
            const char s = S.strandless ? '.' : "+-"[ex_t.strand];
            f.printf("%zu\t%s\t%c\t%d\t%d\t%s\t%zu\t%d\t%s\t%s\t%.6f\t%.6f\n",
                    L.v.size() + j + 1, S.chrom[ex_t.chrom].c_str(), s, ex_t.exons[0].first + 1, ex_t.exons.back().second,
                    ex_t.t_name.c_str(), ex_t.exons.size(), tx_len, ex_t.gene_id.c_str(),
                    ex_t.gene_name.empty() ? "." : ex_t.gene_name.c_str(), ex_t.cov, ex_t.fpkm);
        }
        f.close();
    }
    // 2. e_data.ctab
    {
        File f(join_path("e_data.ctab"));
        f.printf("e_id\tchr\tstrand\tstart\tend\trcount\tucount\tmrcount\tcov\tcov_sd\tmcov\tmcov_sd\n");
        for (size_t i = 0; i < exons.size(); ++i) {
            const auto& e = exons[i];
            const auto& st = ex_stat[i];
            const double len = std::max(1, e.end - e.start);
            const char s = S.strandless ? '.' : "+-"[e.strand];
            f.printf("%zu\t%s\t%c\t%d\t%d\t%.0f\t%.0f\t%.6f\t%.6f\t0.000000\t%.6f\t0.000000\n",
                    i + 1, S.chrom[e.chrom].c_str(), s, e.start + 1, e.end,
                    st.rcount, st.ucount, st.mrcount, st.bases / len, st.mbases / len);
        }
        f.close();
    }
    // 3. i_data.ctab
    {
        File f(join_path("i_data.ctab"));
        f.printf("i_id\tchr\tstrand\tstart\tend\trcount\tucount\tmrcount\n");
        for (size_t i = 0; i < introns.size(); ++i) {
            const auto& in = introns[i];
            const auto& st = in_stat[i];
            const char s = S.strandless ? '.' : "+-"[in.strand];
            f.printf("%zu\t%s\t%c\t%d\t%d\t%.0f\t%.0f\t%.6f\n",
                    i + 1, S.chrom[in.chrom].c_str(), s, in.start + 1, in.end,
                    st.rcount, st.ucount, st.mrcount);
        }
        f.close();
    }
    // 4. e2t.ctab
    {
        File f(join_path("e2t.ctab"));
        f.printf("e_id\tt_id\n");
        for (size_t k = 0; k < L.v.size(); ++k) {
            const int sk = S.strandless ? 0 : L.v[k].strand;
            for (const Block& b : tx_exons[k]) {
                const FeatureKey key{L.v[k].chrom, sk, b.first, b.second};
                const size_t ei = (size_t)(std::lower_bound(exons.begin(), exons.end(), key) - exons.begin());
                f.printf("%zu\t%zu\n", ei + 1, k + 1);
            }
        }
        for (size_t j = 0; j < extra_tx.size(); ++j) {
            const auto& ex_t = extra_tx[j];
            const int sk = S.strandless ? 0 : ex_t.strand;
            for (const Block& b : ex_t.exons) {
                const FeatureKey key{ex_t.chrom, sk, b.first, b.second};
                const size_t ei = (size_t)(std::lower_bound(exons.begin(), exons.end(), key) - exons.begin());
                f.printf("%zu\t%zu\n", ei + 1, L.v.size() + j + 1);
            }
        }
        f.close();
    }
    // 5. i2t.ctab
    {
        File f(join_path("i2t.ctab"));
        f.printf("i_id\tt_id\n");
        for (size_t k = 0; k < L.v.size(); ++k) {
            const int sk = S.strandless ? 0 : L.v[k].strand;
            const auto& ex = tx_exons[k];
            for (size_t i = 0; i + 1 < ex.size(); ++i) {
                const FeatureKey key{L.v[k].chrom, sk, ex[i].second, ex[i + 1].first};
                const size_t ii = (size_t)(std::lower_bound(introns.begin(), introns.end(), key) - introns.begin());
                f.printf("%zu\t%zu\n", ii + 1, k + 1);
            }
        }
        for (size_t j = 0; j < extra_tx.size(); ++j) {
            const auto& ex_t = extra_tx[j];
            const int sk = S.strandless ? 0 : ex_t.strand;
            for (size_t i = 0; i + 1 < ex_t.exons.size(); ++i) {
                if (ex_t.exons[i].second >= ex_t.exons[i + 1].first) continue;
                const FeatureKey key{ex_t.chrom, sk, ex_t.exons[i].second, ex_t.exons[i + 1].first};
                const size_t ii = (size_t)(std::lower_bound(introns.begin(), introns.end(), key) - introns.begin());
                f.printf("%zu\t%zu\n", ii + 1, L.v.size() + j + 1);
            }
        }
        f.close();
    }
}

}  // namespace weft::rg
