// An annotation: transcripts that are known already. The sample may show some of them, and others that are not in it.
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

  private:
    vector<Strand> strand;  // of the chromosomes, both of each
    Kept names;             // of the genes, of their transcripts, and once more of the genes as people call them
    static string attribute(const string& all, const char* name) {  // of a line: name "value"
        const size_t n = strlen(name);
        for (size_t i = 0; (i = all.find(name, i)) != string::npos; i += n) {
            if ((i && all[i - 1] != ' ' && all[i - 1] != ';') || all.compare(i + n, 2, " \"")) continue;
            const size_t from = i + n + 2, to = all.find('"', from);
            return to == string::npos ? "" : all.substr(from, to - from);
        }
        return "";
    }

  public:
    bool empty() const { return strand.empty(); }
    const Strand& on(int chrom, int s) const { return strand[2 * chrom + s]; }
    bool shows(int chrom, int s, Block x) const {  // an intron, by its position along the chromosome
        if (empty()) return false;
        if (s) x = {-x.second, -x.first};
        const auto& v = on(chrom, s);
        const auto p = v.find(x, 0);
        return p != v.place.end() && p->intron == x;
    }
    bool crossed(int chrom, int s, Block x) const { return on(chrom, s).crossed(s ? Block(-x.second, -x.first) : x); }
    // Those of the one with these exons, by their positions along the chromosome; or none. Of several with the same introns
    // it is the one whose ends lie nearest
    Names called(int chrom, int s, const vector<Block>& exon) const {
        if (empty()) return {};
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
    void read(const string& path, const std::unordered_map<string, int>& number, size_t chroms) {  // GTF
        struct Close {
            void operator()(gzFile f) const { gzclose(f); }
        };
        std::unique_ptr<gzFile_s, Close> f(gzopen(path.c_str(), "rb"));
        if (!f) fail("cannot open " + path, CANNOT_OPEN);
        struct Lines {
            vector<Block> exon;
            u32 called;
        };
        std::map<pair<int, string>, Lines> found;  // by strand of a chromosome and name of the transcript
        vector<u8> names_;
        string line;
        vector<char> some(1 << 16);
        while (gzgets(f.get(), some.data(), some.size())) {
            const size_t got = std::strlen(some.data());
            if (!got) { line.clear(); continue; }
            line.append(some.data(), got);
            if (line.back() != '\n' && !gzeof(f.get())) continue;
            vector<string> v;
            for (size_t at = 0; line[0] != '#' && v.size() < 9;) {
                const size_t end = std::min(line.find('\t', at), line.size());
                v.push_back(line.substr(at, end - at));
                if (end == line.size()) break;
                at = end + 1;
            }
            line.clear();
            if (v.size() < 9 || v[2] != "exon" || (v[6] != "+" && v[6] != "-")) continue;
            const auto c = number.find(v[0]);
            const string name = attribute(v[8], "transcript_id");
            char *e1 = nullptr, *e2 = nullptr;
            const long long raw1 = std::strtoll(v[3].c_str(), &e1, 10), raw2 = std::strtoll(v[4].c_str(), &e2, 10);
            const int s = v[6] == "-";
            if (c == number.end() || name.empty() || e1 == v[3].c_str() || *e1 != '\0' || e2 == v[4].c_str() || *e2 != '\0' ||
                raw1 < 1 || raw2 < raw1 || raw2 > INT32_MAX / 2) continue;
            const int from = (int)(raw1 - 1), to = (int)raw2;
            const auto [x, first] = found.insert({{2 * c->second + s, name}, {{}, (u32)names_.size()}});
            x->second.exon.push_back(s ? Block(-to, -from) : Block(from, to));
            if (!first) continue;
            for (const string& n : {attribute(v[8], "gene_id"), name, attribute(v[8], "gene_name")}) {
                const u32 size = n.size();
                names_.insert(names_.end(), (const u8*)&size, (const u8*)&size + 4), names_.insert(names_.end(), n.begin(), n.end());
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
};

}  // namespace weft::rg
