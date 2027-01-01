// WEFT Paired-End De Novo Engine — Top-level entry point wired into weft_core.cpp.
// Lossless 512-shard external-memory streaming, native directed strandedness, zero global state,
// clean error codes (open/parse/disk-full), and exact n_loci reporting.
#pragma once
#include "weft_pe_paths.hpp"
#include "weft_pe_flow.hpp"
#include "weft_pe_overlap.hpp"

namespace wpe {

struct Out {
    string s;
    double cov = 0.0, own = 0.0, w = 0.0, lp = 0.0;
    int nodes = 0, comp = 0, el = 0, er = 0, gaps = 0;
};

struct PeRunStats {
    int status = 0;       // 0 = ok, -2 = open/io error, -3 = pair count/file mismatch, -4 = parse error, -5 = runtime/OOM, -6 = disk full / write error
    int k_used = K;
    double eps_hat = 0.005;
    uint64_t n_unitigs = 0;
    uint64_t n_loci = 0;
    uint64_t n_transcripts = 0;
};

static vector<Out> assemble_pe(const vector<string>& r1_in, const vector<string>& r2_in, Cfg& cf,
                               uint64_t* out_n_unitigs = nullptr, uint64_t* out_n_loci = nullptr, int* out_k_used = nullptr) {
    cf.t0 = now_sec();
    cf.th = std::max(1, cf.th);
    // In native reverse-stranded (RF) mode, swap file roles so A is always sense forward and rc(B) is sense forward!
    const vector<string>& f1 = (cf.stranded_mode == 2) ? r2_in : r1_in;
    const vector<string>& f2 = (cf.stranded_mode == 2) ? r1_in : r2_in;

    vector<std::unique_ptr<Selections>> selected((size_t)cf.th);
    for (int t = 0; t < cf.th; ++t) selected[(size_t)t] = std::make_unique<Selections>(cf.tmp_dir);

    Graph G;
    size_t n_loci = 0;
    {
        PathBook book;
        double mean_rlen = 100.0;
        Fragments fragments(cf.tmp_dir);
        {
            Library lib(cf.tmp_dir);
            merge_mates(lib, f1, f2, cf);
            mean_rlen = lib.mean_rlen;
            if (lib.arms) cf.footprint=(double)lib.arm_words/lib.arms;
            if (lib.pairs == 0 || lib.bases < (u64)K) return {};
            cf.mininfo = std::clamp(std::log(std::max(1.0, (double)lib.bases)) / std::log(4.0), 11.5, 14.5);
            Index index;
            G = make_index(lib, index, cf);
            if (out_n_unitigs) *out_n_unitigs = G.n();
            if (G.n() == 0) return {};
            fragments.map(lib, G, index, cf);
        }
        const int k_eff = unroll_hubs(G, fragments, cf, (int)std::lround(mean_rlen));
        if (out_k_used) *out_k_used = k_eff;
        if (out_n_unitigs) *out_n_unitigs = G.n();
        link_holes(G, fragments, cf);
        {
            overlap::Chains index;
            index.fit(G,cf.th,cf.footprint);
            Graph H=index.collapse(G);
            Fragments mapped(cf.tmp_dir);
            index.transport(H,fragments,mapped);
            G=std::move(H);
            flow::build(G,mapped,book,cf,mean_rlen);
        }
        if (out_n_unitigs) *out_n_unitigs = G.n();
        if (book.rows.empty()) return {};
        n_loci = solve_all(G, cf, book, selected);
        if (out_n_loci) *out_n_loci = n_loci;
    }

    const double lk = std::max(1.0, cf.reach);
    u64 all = 0, deep = 0, bases = 0, deep_bases = 0;
    for (const auto& x : selected) {
        all += x->n;
        deep += x->deep;
        bases += x->bases;
        deep_bases += x->deep_bases;
    }
    if (all == 0) return {};
    const double L = std::max(1.0, (deep >= 30) ? ((double)deep_bases / (double)deep)
                                                : ((double)bases / std::max(1.0, (double)all)));
    double c0 = cf.enough;
    while (c0 < 50.0 && (c0 / lk) * std::exp(-c0) > 1.0 / L) c0 += 0.01;
    const double worst = -std::log(cf.likely);

    vector<Out> R;
    for (auto& part : selected) {
        part->read([&](const Selections::Call& t, const vector<u32>& p) {
            if (t.own < c0 || t.lp > worst) return;
            int ng = 0;
            string s = spell(G, p, &ng);
            if ((int)s.size() < cf.minlen) return;
            if (!has_unique_transcript_span(s, cf.minlen)) return;
            double cv = 0.0;
            for (u32 o : p) cv += (double)G.cov[o >> 1] * G.nk(o);
            bool sw = false;
            if (!G.stranded) {
                string q = revcomp(s);
                if (q < s) { s.swap(q); sw = true; }
            }
            const double length = std::max(1.0, (double)((int)s.size() - K + 1));
            R.push_back({std::move(s), cv / length, t.own, t.w, t.lp, t.n, t.comp,
                         sw ? t.er : t.el, sw ? t.el : t.er, ng});
        });
    }
    std::sort(R.begin(), R.end(), [](const Out& a, const Out& b) {
        return std::tie(a.s, b.cov, b.own, b.w, a.lp, a.comp, a.nodes, a.el, a.er) <
               std::tie(b.s, a.cov, a.own, a.w, b.lp, b.comp, b.nodes, b.el, b.er);
    });
    R.erase(std::unique(R.begin(), R.end(), [](const Out& a, const Out& b) { return a.s == b.s; }), R.end());

    return R;
}

static inline PeRunStats run_denovo_pe(const vector<string>& r1_files, const vector<string>& r2_files,
                                const string& out_fasta_path, int n_threads, int stranded_mode,
                                const string& tmp_dir = "") {
    PeRunStats st;
    if (r1_files.empty() || r1_files.size() != r2_files.size()) {
        st.status = -3;
        return st;
    }
    Cfg cf;
    cf.th = std::max(1, n_threads > 0 ? n_threads : wpe_max_threads());
    cf.stranded_mode = stranded_mode;
    cf.tmp_dir = tmp_dir;
    try {
        int used_k = K;
        vector<Out> R = assemble_pe(r1_files, r2_files, cf, &st.n_unitigs, &st.n_loci, &used_k);
        st.eps_hat = cf.eps_est;
        st.k_used = used_k;
        const bool is_stdout = (out_fasta_path == "-");
        const bool is_gz = !is_stdout && out_fasta_path.size() >= 3 &&
                           out_fasta_path.compare(out_fasta_path.size() - 3, 3, ".gz") == 0;
        FILE* fo = nullptr;
        gzFile gz = nullptr;
        if (is_stdout) {
            fo = stdout;
        } else if (is_gz) {
            gz = gzopen(out_fasta_path.c_str(), "wb");
            if (!gz) { st.status = -6; return st; }
            gzbuffer(gz, 1 << 18);
        } else {
            fo = std::fopen(out_fasta_path.c_str(), "w");
            if (!fo) { st.status = -6; return st; }
        }
        auto write_chunk = [&](const string& chunk) -> bool {
            if (chunk.empty()) return true;
            if (gz) {
                const char* p = chunk.data();
                size_t left = chunk.size();
                while (left > 0) {
                    unsigned n = (unsigned)std::min<size_t>(left, 1u << 28);
                    if (gzwrite(gz, p, n) != (int)n) return false;
                    p += n; left -= n;
                }
                return true;
            }
            return std::fwrite(chunk.data(), 1, chunk.size(), fo) == chunk.size();
        };
        bool write_ok = true;
        size_t idx = 0;
        char hdr[256];
        for (const auto& x : R) {
            int hn = 0;
            if (x.gaps > 0) {
                hn = std::snprintf(hdr, sizeof(hdr),
                    ">WEFT_PE_%zu len=%zu depth=%.2f all=%.2f nodes=%d locus=%d seed=%.0f ends=%d%d gaps=%d\n",
                    ++idx, x.s.size(), x.own, x.cov, x.nodes, x.comp, x.w, x.el, x.er, x.gaps);
            } else {
                hn = std::snprintf(hdr, sizeof(hdr),
                    ">WEFT_PE_%zu len=%zu depth=%.2f all=%.2f nodes=%d locus=%d seed=%.0f ends=%d%d\n",
                    ++idx, x.s.size(), x.own, x.cov, x.nodes, x.comp, x.w, x.el, x.er);
            }
            string rec;
            rec.reserve((size_t)std::max(0, hn) + x.s.size() + 2);
            if (hn > 0) rec.append(hdr, (size_t)hn);
            rec.append(x.s);
            rec.push_back('\n');
            if (!write_chunk(rec)) { write_ok = false; break; }
        }
        if (gz) {
            if (gzclose(gz) != Z_OK || !write_ok) { st.status = -6; return st; }
        } else if (is_stdout) {
            if (std::fflush(fo) != 0 || std::ferror(fo) != 0 || !write_ok) { st.status = -6; return st; }
        } else {
            const bool had_err = (std::ferror(fo) != 0);
            const int close_rc = std::fclose(fo);
            if (had_err || close_rc != 0 || !write_ok) { st.status = -6; return st; }
        }
        st.n_transcripts = R.size();
        st.status = 0;
    } catch (const OpenError&) {
        st.status = -2;
    } catch (const CountMismatchError&) {
        st.status = -3;
    } catch (const ParseError&) {
        st.status = -4;
    } catch (const DiskSpaceError&) {
        st.status = -6;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[WEFT PE internal error] %s\n", e.what());
        st.status = -5;
    } catch (...) {
        st.status = -5;
    }
    return st;
}

}  // namespace wpe
