// An annotation: transcripts that are known already (GTF or GFF3, plain or gzipped).
// The sample may show some of them, and others that are not in it.
#pragma once
#include "molecules.hpp"

namespace weft::rg {

class Guide {
  public:
    // Those on one strand of a chromosome; spliced ones with the same introns are one. Positions run in the
    // direction of transcription: on the reverse strand they are negative
    struct Strand {
        struct Place {  // an intron of one of them
            Block intron;
            int of, number;  // which one, and the how many-th of its introns this is
            bool operator<(const Place& o) const {
                return std::tie(intron, number, of) < std::tie(o.intron, o.number, o.of);
            }
        };
        vector<Block> intron;  // of one after the other
        vector<u32> first{0};  // where those of each begin
        vector<Block> span;    // where such ones begin and end, for one after the other,
        vector<u32> called;    // and where the names of these lie
        vector<u32> from{0};   // where those of each begin
        vector<Place> place;   // by position
        vector<int> right;     // where the introns end, once for each transcript
        vector<pair<int, int>> edge[2];  // where transcripts begin, and end, and which one of these it is
        vector<Block> plain;             // those with one exon,
        vector<u32> plain_called;        // and where their names lie
        int size() const { return first.size() - 1; }
        int length(int k) const { return first[k + 1] - first[k]; }
        const Block* introns(int k) const { return intron.data() + first[k]; }
        typedef vector<Place>::const_iterator At;
        At find(Block x, int number) const {  // the first place with this intron, as the so many-th one or a later one
            return std::lower_bound(place.begin(), place.end(), Place{x, -1, number});
        }
        int many(Block x) const {  // of them have this intron
            return find({x.first, x.second + 1}, 0) - find(x, 0);
        }
        bool crossed(Block x) const {  // does another intron overlap this one?
            const auto before = std::upper_bound(right.begin(), right.end(), x.first) - right.begin();
            return find({x.second, INT32_MIN}, 0) - place.begin() - before > many(x);
        }
        // the one with exactly these introns, or -1
        int find(const Block* x, int n) const {
            for (auto p = find(*x, 0); p != place.end() && p->intron == *x && !p->number; ++p)
                if (length(p->of) == n && std::equal(x, x + n, introns(p->of))) return p->of;
            return -1;
        }
        // What the others say about a transcript with these introns that begins and ends there; if it is one of them, as
        // they would if it were not
        struct Others {
            int introns = 0, sites = 0;  // that none of them has
            int before = 0, after = 0;   // introns that it lacks to be a longer one of them
            int far[2] = {1 << 20, 1 << 20};  // bases to where the next one begins, and ends
        };
        Others others(const Block* x, int n, Block at) const {
            Others o;
            const int me = find(x, n);
            const int self = me >= 0;
            for (int i = 0; i < n; ++i) {
                o.introns += many(x[i]) == self;
                o.sites += find({x[i].first + 1, INT32_MIN}, 0) - find({x[i].first, INT32_MIN}, 0) == self;
                const auto r = std::equal_range(right.begin(), right.end(), x[i].second);
                o.sites += r.second - r.first == self;
            }
            for (auto p = find(*x, 0); p != place.end() && p->intron == *x; ++p) {
                const int before = p->number, after = length(p->of) - before - n;
                if (p->of != me && after >= 0 && std::equal(x, x + n, introns(p->of) + before))
                    o.before = std::max(o.before, before), o.after = std::max(o.after, after);
            }
            for (int k : {0, 1}) {
                const auto& e = edge[k];
                const int here = k ? at.second : at.first;
                const auto p = std::lower_bound(e.begin(), e.end(), pair<int, int>(here, INT32_MIN));
                for (auto q = p; q != e.end(); ++q)
                    if (q->second != me) {
                        o.far[k] = std::min(o.far[k], q->first - here);
                        break;
                    }
                for (auto q = p; q != e.begin();)
                    if ((--q)->second != me) {
                        o.far[k] = std::min(o.far[k], here - q->first);
                        break;
                    }
            }
            return o;
        }
    };

    struct Names {
        string gene, transcript, symbol;
    };

    struct Entry {  // Full transcript definition preserved in -e (--estimate-only) mode
        int chrom = 0, strand = 0;
        vector<Block> exon;  // 0-based half-open [start, end) along the chromosome
        string gene_id, transcript_id, gene_name, ref_gene_id, reference_id;
    };
    vector<Entry> entries;

  private:
    vector<Strand> strand;  // of the chromosomes, both of each
    Kept names;             // of the genes, of their transcripts, and once more of the genes as people call them

    static string attribute(const string& all, const char* name) {  // GTF: name "value"
        const size_t n = strlen(name);
        for (size_t i = 0; (i = all.find(name, i)) != string::npos; i += n) {
            if ((i && all[i - 1] != ' ' && all[i - 1] != ';') || all.compare(i + n, 2, " \"")) continue;
            const size_t from = i + n + 2, to = all.find('"', from);
            return to == string::npos ? "" : all.substr(from, to - from);
        }
        return "";
    }

    static int hexval(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }

    static string gff3_unescape(const string& s) {
        if (s.find('%') == string::npos) return s;
        string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '%' && i + 2 < s.size()) {
                const int hi = hexval(s[i + 1]), lo = hexval(s[i + 2]);
                if (hi >= 0 && lo >= 0) {
                    out.push_back((char)((hi << 4) | lo));
                    i += 2;
                    continue;
                }
            }
            out.push_back(s[i]);
        }
        return out;
    }

    static string trim(const string& s) {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
        return s.substr(a, b - a);
    }

    // Raw (un-decoded) GFF3 key=value lookup so comma-separated multi-values can be split before decoding.
    static string gff3_raw(const string& all, const char* name) {
        const size_t n = strlen(name);
        size_t pos = 0;
        while (pos < all.size()) {
            while (pos < all.size() && (all[pos] == ';' || all[pos] == ' ' || all[pos] == '\t')) ++pos;
            size_t end = all.find(';', pos);
            if (end == string::npos) end = all.size();
            if (end > pos + n && all[pos + n] == '=' && all.compare(pos, n, name) == 0) {
                return trim(all.substr(pos + n + 1, end - (pos + n + 1)));
            }
            pos = end + 1;
        }
        return "";
    }

    static string gff3_attr(const string& all, const char* name) {
        return gff3_unescape(gff3_raw(all, name));
    }

    static vector<string> split_comma(const string& raw) {
        vector<string> out;
        size_t pos = 0;
        while (pos <= raw.size()) {
            size_t c = raw.find(',', pos);
            if (c == string::npos) c = raw.size();
            string tok = gff3_unescape(trim(raw.substr(pos, c - pos)));
            if (!tok.empty()) out.push_back(std::move(tok));
            if (c == raw.size()) break;
            pos = c + 1;
        }
        return out;
    }

  public:
    bool empty() const { return strand.empty(); }
    const Strand& on(int chrom, int s) const { return strand[2 * chrom + s]; }
    bool shows(int chrom, int s, Block x) const {  // an intron, by its position along the chromosome
        if (empty() || 2 * chrom + s >= (int)strand.size()) return false;
        if (s) x = {-x.second, -x.first};
        const auto& v = on(chrom, s);
        const auto p = v.find(x, 0);
        return p != v.place.end() && p->intron == x;
    }
    bool crossed(int chrom, int s, Block x) const { return on(chrom, s).crossed(s ? Block(-x.second, -x.first) : x); }
    // Those of the one with these exons, by their positions along the chromosome; or none. Of several with the same introns
    // it is the one whose ends lie nearest
    Names called(int chrom, int s, const vector<Block>& exon) const {
        if (empty() || 2 * chrom + s >= (int)strand.size()) return {};
        const Strand& K = on(chrom, s);
        vector<Block> in;
        for (size_t k = 0; k + 1 < exon.size(); ++k) in.push_back({exon[k].second, exon[k + 1].first});
        if (s) {
            std::reverse(in.begin(), in.end());
            for (auto& x : in) x = {-x.second, -x.first};
        }
        const Block span = s ? Block(-exon.back().second, -exon[0].first) : Block(exon[0].first, exon.back().second);
        u32 at = 0;
        if (in.empty()) {
            const auto p = std::lower_bound(K.plain.begin(), K.plain.end(), span);
            if (p == K.plain.end() || *p != span) return {};
            at = K.plain_called[p - K.plain.begin()];
        } else {
            const int of = K.find(in.data(), in.size());
            if (of < 0) return {};
            i64 least = INT64_MAX;
            for (u32 i = K.from[of]; i < K.from[of + 1]; ++i) {
                const i64 off = std::llabs((i64)K.span[i].first - span.first) + std::llabs((i64)K.span[i].second - span.second);
                if (off < least) least = off, at = K.called[i];
            }
        }
        vector<u8> room;
        Names n;
        for (string* x : {&n.gene, &n.transcript, &n.symbol}) {
            u32 size;
            memcpy(&size, names.read(at, at + 4, room), 4), at += 4;
            const u8* p = names.read(at, at + size, room);
            x->assign(p, p + size), at += size;
        }
        return n;
    }

    template <class EnsureChrom>
    void read(const string& path, std::unordered_map<string, int>& number, size_t chroms,
              bool keep_all, EnsureChrom ensure_chrom) {  // GTF or GFF3, plain or gzipped
        entries.clear();
        struct Close {
            void operator()(gzFile f) const { gzclose(f); }
        };
        std::unique_ptr<gzFile_s, Close> f(gzopen(path.c_str(), "rb"));
        if (!f) fail("cannot open " + path, CANNOT_OPEN);

        struct Meta {
            string parent, gene_id, transcript_id, gene_name, name, ref_gene_id, reference_id;
            bool is_gene = false;
        };
        struct RawTx {
            vector<Block> exon;  // strand-oriented blocks (negated on reverse strand)
            bool is_gff3 = false;
            string gene_id, transcript_id, gene_name, ref_gene_id, reference_id;
            u32 called = 0;
        };

        std::unordered_map<string, Meta> meta;        // GFF3 ID -> metadata (gene / mRNA / transcript)
        std::unordered_map<string, Meta> gtf_tx_meta; // GTF transcript_id -> transcript-line metadata
        std::unordered_map<string, string> gtf_gname; // GTF gene_id -> gene_name from gene lines
        std::map<pair<int, string>, RawTx> found;     // exon-backed transcripts by (2*chrom + strand, key_id)
        std::map<pair<int, string>, RawTx> cds_found; // CDS-only fallback (e.g. prokaryotic RefSeq GFF3 / gffread -T GTF)

        string line;
        vector<char> some(1 << 16);
        while (gzgets(f.get(), some.data(), some.size())) {
            const size_t got = std::strlen(some.data());
            if (!got) { line.clear(); continue; }
            line.append(some.data(), got);
            if (line.back() != '\n' && !gzeof(f.get())) continue;
            while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
            if (line.empty()) continue;
            if (line[0] == '#') {
                if (line.rfind("##FASTA", 0) == 0) break;
                line.clear();
                continue;
            }
            vector<string> v;
            v.reserve(9);
            for (size_t at = 0; v.size() < 9;) {
                const size_t end = std::min(line.find('\t', at), line.size());
                v.push_back(line.substr(at, end - at));
                if (end == line.size()) break;
                at = end + 1;
            }
            line.clear();
            if (v.size() < 9 || (v[6] != "+" && v[6] != "-")) continue;

            // Collect metadata on non-exon/non-CDS lines (GFF3 gene/mRNA/transcript hierarchy, or GTF transcript lines)
            const bool is_cds = (v[2] == "CDS");
            if (v[2] != "exon" && !is_cds) {
                if (v[2] == "five_prime_UTR" || v[2] == "three_prime_UTR" ||
                    v[2] == "start_codon" || v[2] == "stop_codon" || v[2] == "intron") continue;
                const string gtf_tid = attribute(v[8], "transcript_id");
                if (!gtf_tid.empty()) {
                    if (v[2] == "transcript") {
                        auto& m = gtf_tx_meta[gtf_tid];
                        if (m.gene_id.empty()) m.gene_id = attribute(v[8], "gene_id");
                        if (m.gene_name.empty()) m.gene_name = attribute(v[8], "gene_name");
                        if (m.gene_name.empty()) m.gene_name = attribute(v[8], "ref_gene_name");
                        if (m.ref_gene_id.empty()) m.ref_gene_id = attribute(v[8], "ref_gene_id");
                        if (m.reference_id.empty()) m.reference_id = attribute(v[8], "reference_id");
                    }
                } else if (v[2] == "gene" && !attribute(v[8], "gene_id").empty()) {
                    const string gg = attribute(v[8], "gene_id"), gn = attribute(v[8], "gene_name");
                    if (!gn.empty()) gtf_gname.emplace(gg, gn);
                } else {
                    const string gff_id = gff3_attr(v[8], "ID");
                    if (!gff_id.empty() && (keep_all || number.count(v[0]))) {
                        auto& m = meta[gff_id];
                        const auto parents = split_comma(gff3_raw(v[8], "Parent"));
                        if (!parents.empty() && m.parent.empty()) m.parent = parents[0];
                        if (m.gene_id.empty()) m.gene_id = gff3_attr(v[8], "gene_id");
                        if (m.transcript_id.empty()) m.transcript_id = gff3_attr(v[8], "transcript_id");
                        if (m.gene_name.empty()) m.gene_name = gff3_attr(v[8], "gene_name");
                        if (m.gene_name.empty()) m.gene_name = gff3_attr(v[8], "gene");
                        if (m.gene_name.empty()) m.gene_name = gff3_attr(v[8], "gene_symbol");
                        if (m.name.empty()) m.name = gff3_attr(v[8], "Name");
                        if (m.ref_gene_id.empty()) m.ref_gene_id = gff3_attr(v[8], "ref_gene_id");
                        if (m.reference_id.empty()) m.reference_id = gff3_attr(v[8], "reference_id");
                        if (v[2].find("gene") != string::npos) m.is_gene = true;
                    }
                }
                continue;
            }

            char *e1 = nullptr, *e2 = nullptr;
            const long long raw1 = std::strtoll(v[3].c_str(), &e1, 10), raw2 = std::strtoll(v[4].c_str(), &e2, 10);
            const int s = v[6] == "-";
            if (e1 == v[3].c_str() || *e1 != '\0' || e2 == v[4].c_str() || *e2 != '\0' ||
                raw1 < 1 || raw2 < raw1 || raw2 > INT32_MAX / 2) continue;

            int chrom_idx = -1;
            const auto c = number.find(v[0]);
            if (c != number.end()) {
                chrom_idx = c->second;
            } else if (keep_all) {
                chrom_idx = ensure_chrom(v[0], (int)raw2);
                chroms = std::max(chroms, (size_t)(chrom_idx + 1));
            } else {
                continue;
            }

            const int from = (int)(raw1 - 1), to = (int)raw2;
            const Block blk = s ? Block(-to, -from) : Block(from, to);

            auto& dst = is_cds ? cds_found : found;
            const string gtf_tid = attribute(v[8], "transcript_id");
            const string gtf_gid = attribute(v[8], "gene_id");
            const string gtf_key = !gtf_tid.empty() ? gtf_tid : (is_cds ? gtf_gid : string());
            if (!gtf_key.empty()) {
                auto [it, first] = dst.insert({{2 * chrom_idx + s, gtf_key}, RawTx{}});
                it->second.exon.push_back(blk);
                if (first) {
                    it->second.is_gff3 = false;
                    it->second.transcript_id = !gtf_tid.empty() ? gtf_tid : gtf_gid;
                    it->second.gene_id = gtf_gid;
                    it->second.gene_name = attribute(v[8], "gene_name");
                    if (it->second.gene_name.empty()) it->second.gene_name = attribute(v[8], "ref_gene_name");
                    it->second.ref_gene_id = attribute(v[8], "ref_gene_id");
                    it->second.reference_id = attribute(v[8], "reference_id");
                }
                continue;
            }

            // GFF3 exon/CDS: Parent=tx1[,tx2,...] (fallback transcript_id= / ID= / locus_tag= for prokaryotic CDS)
            vector<string> parents = split_comma(gff3_raw(v[8], "Parent"));
            const bool has_parent = !parents.empty();
            if (parents.empty()) {
                const string tid_attr = gff3_attr(v[8], "transcript_id");
                if (!tid_attr.empty())
                    parents.push_back(tid_attr);
                else if (is_cds) {
                    const string id_attr = gff3_attr(v[8], "ID");
                    if (!id_attr.empty()) parents.push_back(id_attr);
                    else {
                        const string lt = gff3_attr(v[8], "locus_tag");
                        if (!lt.empty()) parents.push_back(lt);
                    }
                }
            }
            if (parents.empty()) continue;
            string ex_gid = gff3_attr(v[8], "gene_id");
            if (ex_gid.empty() && is_cds) ex_gid = gff3_attr(v[8], "locus_tag");
            string ex_tid = gff3_attr(v[8], "transcript_id");
            if (ex_tid.empty() && is_cds && !has_parent) ex_tid = gff3_attr(v[8], "ID");
            string ex_sym = gff3_attr(v[8], "gene_name");
            if (ex_sym.empty()) ex_sym = gff3_attr(v[8], "gene");
            if (ex_sym.empty()) ex_sym = gff3_attr(v[8], "gene_symbol");
            const string ex_rgid = gff3_attr(v[8], "ref_gene_id");
            const string ex_rtid = gff3_attr(v[8], "reference_id");

            for (const string& pid : parents) {
                auto [it, first] = dst.insert({{2 * chrom_idx + s, pid}, RawTx{}});
                it->second.exon.push_back(blk);
                if (first) {
                    it->second.is_gff3 = true;
                    it->second.gene_id = ex_gid;
                    it->second.transcript_id = ex_tid;
                    it->second.gene_name = ex_sym;
                    it->second.ref_gene_id = ex_rgid;
                    it->second.reference_id = ex_rtid;
                }
            }
        }
        // Promote CDS-only features (prokaryotic RefSeq GFF3 / gffread -T GTF) when no exon-backed transcript exists for that key
        // (and when a gene_id-keyed fallback CDS does not belong to a gene that already has exon-backed transcripts)
        if (!cds_found.empty()) {
            std::set<std::pair<int, string>> exon_genes;
            for (const auto& kv : found) {
                if (!kv.second.gene_id.empty()) exon_genes.insert({kv.first.first, kv.second.gene_id});
            }
            for (auto& kv : cds_found) {
                if (found.count(kv.first) != 0) continue;
                const bool gene_fallback_dup = !kv.second.is_gff3 && !kv.second.gene_id.empty()
                    && kv.first.second == kv.second.gene_id
                    && exon_genes.count({kv.first.first, kv.second.gene_id}) != 0;
                if (!gene_fallback_dup) found.emplace(kv.first, std::move(kv.second));
            }
        }

        // Resolve names & serialize compactly into names_ (plus populate entries when keep_all)
        vector<u8> names_;
        for (auto& kv : found) {
            const int cs = kv.first.first;
            const string& key_id = kv.first.second;
            RawTx& tx = kv.second;
            if (!tx.is_gff3) {
                const auto it = gtf_tx_meta.find(key_id);
                if (it != gtf_tx_meta.end()) {
                    if (tx.gene_id.empty()) tx.gene_id = it->second.gene_id;
                    if (tx.gene_name.empty()) tx.gene_name = it->second.gene_name;
                    if (tx.ref_gene_id.empty()) tx.ref_gene_id = it->second.ref_gene_id;
                    if (tx.reference_id.empty()) tx.reference_id = it->second.reference_id;
                }
                if (tx.gene_name.empty() && !tx.gene_id.empty()) {
                    const auto git = gtf_gname.find(tx.gene_id);
                    if (git != gtf_gname.end()) tx.gene_name = git->second;
                }
            } else {
                const Meta* pm = nullptr;
                const Meta* gm = nullptr;
                const auto pit = meta.find(key_id);
                if (pit != meta.end()) {
                    pm = &pit->second;
                    if (!pm->parent.empty()) {
                        const auto git = meta.find(pm->parent);
                        if (git != meta.end()) gm = &git->second;
                    }
                }
                if (tx.transcript_id.empty())
                    tx.transcript_id = (pm && !pm->transcript_id.empty()) ? pm->transcript_id : key_id;
                if (tx.gene_id.empty() && pm && !pm->gene_id.empty()) tx.gene_id = pm->gene_id;
                if (tx.gene_id.empty() && gm && !gm->gene_id.empty()) tx.gene_id = gm->gene_id;
                if (tx.gene_id.empty() && pm && !pm->parent.empty()) tx.gene_id = pm->parent;
                if (tx.gene_id.empty() && pm && pm->is_gene) tx.gene_id = key_id;
                if (tx.gene_id.empty()) tx.gene_id = tx.transcript_id;
                if (tx.gene_name.empty() && pm && !pm->gene_name.empty()) tx.gene_name = pm->gene_name;
                if (tx.gene_name.empty() && gm && !gm->gene_name.empty()) tx.gene_name = gm->gene_name;
                if (tx.gene_name.empty() && gm && !gm->name.empty()) tx.gene_name = gm->name;
                if (tx.gene_name.empty() && pm && pm->is_gene && !pm->name.empty()) tx.gene_name = pm->name;
                if (tx.ref_gene_id.empty() && pm) tx.ref_gene_id = pm->ref_gene_id;
                if (tx.reference_id.empty() && pm) tx.reference_id = pm->reference_id;
            }
            tx.called = (u32)names_.size();
            for (const string& n : {tx.gene_id, tx.transcript_id, tx.gene_name}) {
                const u32 sz = n.size();
                names_.insert(names_.end(), (const u8*)&sz, (const u8*)&sz + 4);
                names_.insert(names_.end(), n.begin(), n.end());
            }
            if (keep_all) {
                Entry ent;
                ent.chrom = cs / 2;
                ent.strand = cs % 2;
                ent.exon.reserve(tx.exon.size());
                for (const Block& b : tx.exon) ent.exon.push_back(ent.strand ? Block(-b.second, -b.first) : b);
                std::sort(ent.exon.begin(), ent.exon.end());
                // Merge any overlapping/adjacent exons within the same transcript defensively
                vector<Block> merged;
                for (const Block& b : ent.exon) {
                    if (merged.empty() || b.first > merged.back().second)
                        merged.push_back(b);
                    else
                        merged.back().second = std::max(merged.back().second, b.second);
                }
                ent.exon.swap(merged);
                ent.gene_id = tx.gene_id.empty() ? tx.transcript_id : tx.gene_id;
                ent.transcript_id = tx.transcript_id;
                ent.gene_name = tx.gene_name;
                ent.ref_gene_id = tx.ref_gene_id;
                ent.reference_id = tx.reference_id;
                entries.push_back(std::move(ent));
            }
        }
        names = Kept(names_), vector<u8>().swap(names_);

        // introns; where such ones begin and end, and their names
        vector<std::map<vector<Block>, vector<pair<Block, u32>>>> all(2 * chroms);
        for (auto& x : found) {
            auto& e = x.second.exon;
            std::sort(e.begin(), e.end());
            vector<Block> in;
            int hi = e[0].second;
            for (size_t k = 0; k + 1 < e.size(); ++k) {
                if (e[k + 1].first >= hi + Molecules::INTRON) in.push_back({hi, e[k + 1].first});
                hi = std::max(hi, e[k + 1].second);
            }
            all[x.first.first][std::move(in)].push_back({{e[0].first, hi}, x.second.called});
        }
        strand.resize(all.size());
        size_t many = 0;
        for (size_t s = 0; s < all.size(); ++s) {
            Strand& t = strand[s];
            for (auto& x : all[s]) {
                if (x.first.empty()) {
                    std::stable_sort(x.second.begin(), x.second.end(), [](auto& a, auto& b) { return a.first < b.first; });
                    for (auto& y : x.second)  // of the same ones the first name
                        if (t.plain.empty() || t.plain.back() != y.first) t.plain.push_back(y.first), t.plain_called.push_back(y.second);
                    continue;
                }
                const int of = t.size();
                for (size_t k = 0; k < x.first.size(); ++k)
                    t.place.push_back({x.first[k], of, (int)k}), t.intron.push_back(x.first[k]), t.right.push_back(x.first[k].second);
                for (auto& y : x.second)
                    t.span.push_back(y.first), t.called.push_back(y.second), t.edge[0].push_back({y.first.first, of}),
                        t.edge[1].push_back({y.first.second, of});
                t.first.push_back(t.intron.size()), t.from.push_back(t.span.size());
            }
            std::sort(t.place.begin(), t.place.end()), std::sort(t.right.begin(), t.right.end());
            for (auto& e : t.edge) std::sort(e.begin(), e.end());
            many += t.size();
        }
        size_t plain = 0;
        for (auto& t : strand) plain += t.plain.size();
        if (!many && !plain) strand.clear();  // one of other chromosomes is none
        LOG("%zu transcripts with introns are annotated, and %zu with one exon", many, plain);
    }

    void read(const string& path, const std::unordered_map<string, int>& number, size_t chroms) {
        std::unordered_map<string, int> copy = number;
        read(path, copy, chroms, false, [](const string&, int) { return -1; });
    }
};

}  // namespace weft::rg
