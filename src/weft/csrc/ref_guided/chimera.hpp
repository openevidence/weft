// Integrated chimeric transcript assembly (gene fusions & back-spliced circRNAs) from compact 0x800/SA:Z: split
// alignments and symmetric both-mate-MAPQ>=20 discordant spanning pairs, scored by a zero-cliff leave-one-cluster-out
// Poisson GLRT + empirical canonical-concatemer Bayes factor + hypothesis-space multiplicity prior, and normalized
// jointly with linear isoforms in Norm.
#pragma once
#include "lines.hpp"

namespace weft::rg {

struct ChimericCall {
    string id;                      // "F1", "F2", ... or "CIRC1", "CIRC2", ...
    bool is_circ = false;
    int c1 = 0, c2 = 0;             // 5' donor chrom, 3' acceptor chrom
    int pos1 = 0, pos2 = 0;         // exact 0-based internal breakpoint coordinates (donor end, acceptor start)
    int s1 = 0, s2 = 0;             // transcript strand: 0='+', 1='-'
    int split_reads = 0;            // deduplicated uniquely-mapped split molecules
    int spanning_pairs = 0;         // unique orientation-consistent non-double-counted both-mate-MAPQ>=20 pairs (0 for circRNA)
    string motif;                   // e.g. "GT-AG"
    bool canonical = false;
    double est_counts = 0.0;
    double eff_len = 1.0;
    double rate = 0.0;              // est_counts / eff_len (jointly normalized in Norm with linear Line::rate)
    double cov = 0.0;
    double p = 0.0;                 // calibrated posterior probability in [0, 1]
    vector<Block> exons1, exons2;   // 5' partner exons (sorted), 3' partner exons (sorted; empty for circRNA)
    vector<pair<u32, double>> cell_counts;  // (cell_id, deduplicated molecule count) for --cell-matrix
};

class Chimera {
    static constexpr int MIN_MAPQ = 20;            // Phred unique mapping p_err <= 0.01
    static constexpr int MAX_QGAP = 30;            // max unaligned insertion / microhomology overlap at split junction
    static constexpr int MIN_CIRC_BP = 60;         // spliceosome steric floor for circularized exon span
    static constexpr int MAX_CIS_INTRON = 2500000; // mammalian largest single-gene intron span (DMD/CNTNAP2/RBFOX1)
    static constexpr int MAX_HAIRPIN_LOOP = 5000;  // physical opposite-strand RT snap-back hairpin loop ceiling

    struct LinTx {
        int lo = 0, hi = 0, strand = 0;
        double cov = 0.0;
        vector<Block> exons;
    };
    struct LinIdx {
        vector<vector<LinTx>> by_c;
        vector<vector<int>> max_hi;
        double total_cov = 1.0;
        size_t n_genes = 1;
        void build(size_t n_chrom, const vector<Line>& linear) {
            by_c.assign(n_chrom, {});
            std::unordered_set<int> genes;
            double sum_cov = 0.0;
            for (const auto& t : linear) {
                vector<Block> ex = t.exons();
                if (ex.empty() || t.chrom < 0 || (size_t)t.chrom >= n_chrom) continue;
                genes.insert(t.gene);
                sum_cov += (double)t.cov;
                by_c[t.chrom].push_back({ex.front().first, ex.back().second, t.strand, (double)t.cov, std::move(ex)});
            }
            n_genes = std::max<size_t>(1, genes.size());
            total_cov = std::max(1.0, sum_cov);
            max_hi.assign(n_chrom, {});
            for (size_t c = 0; c < n_chrom; ++c) {
                auto& v = by_c[c];
                std::sort(v.begin(), v.end(), [](const LinTx& a, const LinTx& b) {
                    return std::tie(a.lo, a.hi, a.strand, a.exons) < std::tie(b.lo, b.hi, b.strand, b.exons);
                });
                max_hi[c].resize(v.size());
                int cur = 0;
                for (size_t i = 0; i < v.size(); ++i) cur = std::max(cur, v[i].hi), max_hi[c][i] = cur;
            }
        }
        template <class Fn>
        void each_overlap(int c, int qlo, int qhi, Fn&& fn) const {
            if (c < 0 || (size_t)c >= by_c.size()) return;
            const auto& v = by_c[c];
            if (v.empty()) return;
            size_t k = (size_t)(std::partition_point(v.begin(), v.end(),
                                                     [&](const LinTx& t) { return t.lo < qhi; }) - v.begin());
            while (k-- > 0 && max_hi[c][k] > qlo)
                if (v[k].hi > qlo) fn(v[k]);
        }
        double strand_support(int c, int s, int pos, int D) const {
            double best = 0.0;
            each_overlap(c, std::max(0, pos - D - 500), pos + D + 500, [&](const LinTx& t) {
                if (t.strand != s) return;
                for (const Block& b : t.exons) {
                    if (std::abs(b.first - pos) <= D || std::abs(b.second - pos) <= D)
                        best = std::max(best, t.cov + 100.0);
                    else if (b.first <= pos && pos <= b.second)
                        best = std::max(best, t.cov + 1.0);
                }
            });
            return best;
        }
        double local_cov(int c, int pos) const {
            double tot = 0.0;
            each_overlap(c, std::max(0, pos - 500), pos + 500, [&](const LinTx& t) { tot += t.cov; });
            return tot;
        }
    };

    static bool is_guide_cis_gene(const Sample& S, int c, int s, int p1, int p2) {
        if (S.guide.empty() || c < 0) return false;
        const auto& gs = S.guide.on(c, s);
        const int lo = (s == 0) ? p1 : -p1;
        const int hi = (s == 0) ? p2 : -p2;
        if (lo >= hi) return false;
        if (gs.many({lo, hi}) > 0) return true;
        for (const Block& sp : gs.span)
            if (sp.first <= lo && hi <= sp.second) return true;
        return false;
    }

    static bool is_excluded_cis(const Sample& S, int c1, int s1, int p1, int c2, int s2, int p2) {
        if (c1 != c2 || s1 != s2) return false;
        const int fwd = (s1 == 0) ? (p2 - p1) : (p1 - p2);
        if (fwd >= 0) {
            if (fwd <= MAX_CIS_INTRON) return true;
            if (is_guide_cis_gene(S, c1, s1, p1, p2)) return true;
            return false;
        }
        const int back = -fwd;
        return back < MIN_CIRC_BP;
    }

    struct MotifInfo {
        string str;
        bool canonical = false;
        double llr = 0.0;
    };
    static MotifInfo check_motif(const Sample& S, int c1, int pos1, int s1, int c2, int pos2, int s2) {
        if (S.G.empty() || c1 < 0 || c2 < 0 || !S.G.size(c1) || !S.G.size(c2)) return {"NN-NN", false, -5.80};
        string d, a;
        if (s1 == 0) {
            if (pos1 < 0 || pos1 + 2 > S.size[c1]) return {"NN-NN", false, -5.80};
            S.G.read(c1, 0, pos1, pos1 + 2, d);
        } else {
            if (pos1 < 2 || pos1 > S.size[c1]) return {"NN-NN", false, -5.80};
            S.G.read(c1, 1, -pos1, -(pos1 - 2), d);
        }
        if (s2 == 0) {
            if (pos2 < 2 || pos2 > S.size[c2]) return {"NN-NN", false, -5.80};
            S.G.read(c2, 0, pos2 - 2, pos2, a);
        } else {
            if (pos2 < 0 || pos2 + 2 > S.size[c2]) return {"NN-NN", false, -5.80};
            S.G.read(c2, 1, -(pos2 + 2), -pos2, a);
        }
        static constexpr char B[5] = "ACGT";
        for (char& ch : d) ch = ((unsigned char)ch < 4) ? B[(unsigned char)ch] : 'N';
        for (char& ch : a) ch = ((unsigned char)ch < 4) ? B[(unsigned char)ch] : 'N';
        const string m = d + "-" + a;
        if (m == "GT-AG") return {m, true, std::log(0.980 * 256.0)};
        if (m == "GC-AG") return {m, true, std::log(0.015 * 256.0)};
        if (m == "AT-AC") return {m, true, std::log(0.002 * 256.0)};
        return {m, false, std::log(0.003 * 256.0 / 253.0)};
    }

    static double poisson_glrt(double k, double lam) {
        if (k <= 0.0 || lam <= 0.0 || k <= lam) return 0.0;
        return std::max(0.0, k * std::log(k / lam) - (k - lam) - 0.5 * std::log(2.0 * M_PI * k));
    }

    static vector<Block> reconstruct_arm(const LinIdx& idx, int chrom, int strand, int pos,
                                         bool is_5p, int obs_lo, int obs_hi, int D) {
        const LinTx* best = nullptr;
        double best_score = -1.0;
        idx.each_overlap(chrom, std::max(0, pos - D - 500), pos + D + 500, [&](const LinTx& t) {
            if (t.strand != strand) return;
            double sc = -1.0;
            for (const Block& b : t.exons) {
                if (is_5p) {
                    const int edge = (strand == 0) ? b.second : b.first;
                    if (std::abs(edge - pos) <= D) sc = std::max(sc, 1000.0 + t.cov);
                    else if (b.first <= pos && pos <= b.second) sc = std::max(sc, 100.0 + t.cov);
                } else {
                    const int edge = (strand == 0) ? b.first : b.second;
                    if (std::abs(edge - pos) <= D) sc = std::max(sc, 1000.0 + t.cov);
                    else if (b.first <= pos && pos <= b.second) sc = std::max(sc, 100.0 + t.cov);
                }
            }
            if (sc > best_score) best_score = sc, best = &t;
        });

        vector<Block> out;
        if (best) {
            const bool keep_left = (is_5p == (strand == 0));
            for (const Block& b : best->exons) {
                if (keep_left) {
                    if (b.first < pos) out.push_back({b.first, std::min(b.second, pos)});
                } else {
                    if (b.second > pos) out.push_back({std::max(b.first, pos), b.second});
                }
            }
            if (!out.empty()) {
                if (keep_left) {
                    if (out.back().second < pos) {
                        if (pos - out.back().second <= 30) out.back().second = pos;
                        else out.push_back({std::max(out.back().second + 1, std::min(obs_lo, pos - 1)), pos});
                    }
                } else {
                    if (out.front().first > pos) {
                        if (out.front().first - pos <= 30) out.front().first = pos;
                        else out.insert(out.begin(), {pos, std::min(out.front().first - 1, std::max(obs_hi, pos + 1))});
                    }
                }
            }
        }
        if (out.empty()) {
            const bool keep_left = (is_5p == (strand == 0));
            if (keep_left) out.push_back({std::max(0, std::min(obs_lo, pos - 1)), pos});
            else out.push_back({pos, std::max(obs_hi, pos + 1)});
        }
        vector<Block> clean;
        for (const Block& b : out) {
            if (b.second <= b.first) continue;
            if (!clean.empty() && b.first <= clean.back().second)
                clean.back().second = std::max(clean.back().second, b.second);
            else
                clean.push_back(b);
        }
        return clean;
    }

    static vector<Block> circ_exons(const LinIdx& idx, int chrom, int strand, int p1, int p2,
                                    int lo1, int hi1, int lo2, int hi2) {
        const int lo = std::min(p1, p2), hi = std::max(p1, p2);
        // Junction-adjacent observed exon spans on the low (acceptor) and high (donor) ends of the circle
        const int adj_lo_hi = std::clamp((strand == 0 ? hi2 : hi1), lo + 1, hi);
        const int adj_hi_lo = std::clamp((strand == 0 ? lo1 : lo2), lo, hi - 1);
        const LinTx* best = nullptr;
        double best_sc = -1.0;
        idx.each_overlap(chrom, lo, hi, [&](const LinTx& t) {
            if (t.strand != strand) return;
            int ov = 0;
            for (const Block& b : t.exons) ov += std::max(0, std::min(b.second, hi) - std::max(b.first, lo));
            if (ov > 0) {
                const double sc = (double)ov + t.cov;
                if (sc > best_sc) best_sc = sc, best = &t;
            }
        });
        vector<Block> out;
        if (best) {
            for (const Block& b : best->exons) {
                const int x = std::max(b.first, lo), y = std::min(b.second, hi);
                if (x < y) out.push_back({x, y});
            }
            if (!out.empty()) {
                if (out.front().first > lo) {
                    if (out.front().first - lo <= 1000) out.front().first = lo;
                    else out.insert(out.begin(), {lo, std::min(out.front().first - 1, adj_lo_hi)});
                }
                if (out.back().second < hi) {
                    if (hi - out.back().second <= 1000) out.back().second = hi;
                    else out.push_back({std::max(out.back().second + 1, adj_hi_lo), hi});
                }
            }
        }
        if (out.empty() && lo < hi) {
            if (hi - lo <= 5000 || adj_lo_hi >= adj_hi_lo) out.push_back({lo, hi});
            else { out.push_back({lo, adj_lo_hi}); out.push_back({adj_hi_lo, hi}); }
        }
        vector<Block> clean;
        for (const Block& b : out) {
            if (b.second <= b.first) continue;
            if (!clean.empty() && b.first <= clean.back().second)
                clean.back().second = std::max(clean.back().second, b.second);
            else
                clean.push_back(b);
        }
        return clean;
    }

    static double exon_len(const vector<Block>& ex) {
        double L = 0.0;
        for (const Block& b : ex) L += (double)(b.second - b.first);
        return L;
    }

    static int pos1_1based(int pos1, int s1) { return s1 == 0 ? pos1 : pos1 + 1; }
    static int pos2_1based(int pos2, int s2) { return s2 == 0 ? pos2 + 1 : pos2; }

  public:
    static vector<ChimericCall> find(const Sample& S, const vector<Line>& linear, int D, bool umis) {
        if (S.G.empty() || S.splits.empty()) return {};
        LinIdx idx;
        idx.build(S.chrom.size(), linear);

        vector<SplitPiece> sp = S.splits;
        std::sort(sp.begin(), sp.end(), [&](const SplitPiece& a, const SplitPiece& b) {
            if (a.qhash != b.qhash) return a.qhash < b.qhash;
            if (a.qstart != b.qstart) return a.qstart < b.qstart;
            if (a.qend != b.qend) return a.qend < b.qend;
            return std::tie(S.chrom[a.chrom], a.start, a.end, a.align_s) <
                   std::tie(S.chrom[b.chrom], b.start, b.end, b.align_s);
        });

        struct Obs {
            int c1, s1, p1, c2, s2, p2;
            int lo1, hi1, lo2, hi2;
            int qlen;
            int mh;
            u32 cell;
            u64 dedup;
            bool canonical;
        };
        vector<Obs> obs;
        using BinKey = pair<int, int>;
        std::map<BinKey, int> loc_all;
        std::map<pair<BinKey, BinKey>, int> pair_all, pair_can;
        size_t total_raw_pairs = 0, total_can_pairs = 0, total_noncan_pairs = 0;

        auto canon_less = [&](int c1, int s1, int p1, int c2, int s2, int p2,
                              int oc1, int os1, int op1, int oc2, int os2, int op2) {
            return std::tie(S.chrom[c1], s1, p1, S.chrom[c2], s2, p2) <
                   std::tie(S.chrom[oc1], os1, op1, S.chrom[oc2], os2, op2);
        };

        for (size_t i = 0, j; i < sp.size(); i = j) {
            for (j = i + 1; j < sp.size() && sp[j].qhash == sp[i].qhash; ++j) {}
            const size_t np = j - i;
            if (np < 2 || np > 4) continue;
            bool has_supp = false;
            for (size_t k = i; k < j; ++k) if (sp[k].flags & 1) { has_supp = true; break; }
            if (!has_supp) continue;
            for (size_t k = i; k + 1 < j; ++k) {
                const SplitPiece &a = sp[k], &b = sp[k + 1];
                if (std::min(a.mapq, b.mapq) < MIN_MAPQ) continue;
                if (!S.G.size(a.chrom) || !S.G.size(b.chrom)) continue;
                const int qgap = b.qstart - a.qend;
                if (qgap < -MAX_QGAP || qgap > MAX_QGAP) continue;
                const int raw_p1 = a.align_s == 0 ? a.end : a.start;
                const int raw_p2 = b.align_s == 0 ? b.start : b.end;

                if (is_excluded_cis(S, a.chrom, a.align_s, raw_p1, b.chrom, b.align_s, raw_p2)) continue;
                if (a.chrom == b.chrom && a.align_s != b.align_s &&
                    std::max(a.start, b.start) - std::min(a.end, b.end) <= MAX_HAIRPIN_LOOP) continue;

                const int mh = std::max(0, -qgap);
                auto resolve_hyp = [&](int c1, int s1, int p1, int c2, int s2, int p2) {
                    int bp1 = std::clamp(p1, 0, S.size[c1]);
                    int bp2 = std::clamp(s2 == 0 ? p2 + mh : p2 - mh, 0, S.size[c2]);
                    MotifInfo best_m = check_motif(S, c1, bp1, s1, c2, bp2, s2);
                    if (mh > 0) {
                        for (int d = 0; d <= mh; ++d) {
                            const int tp1 = std::clamp(s1 == 0 ? p1 - (mh - d) : p1 + (mh - d), 0, S.size[c1]);
                            const int tp2 = std::clamp(s2 == 0 ? p2 + d : p2 - d, 0, S.size[c2]);
                            const MotifInfo mi = check_motif(S, c1, tp1, s1, c2, tp2, s2);
                            if (mi.canonical && (!best_m.canonical || mi.llr > best_m.llr)) {
                                bp1 = tp1; bp2 = tp2; best_m = mi;
                                if (mi.str == "GT-AG") break;
                            }
                        }
                    }
                    return std::tuple<int, int, MotifInfo>{bp1, bp2, best_m};
                };

                const auto [ap1, ap2, mA] = resolve_hyp(a.chrom, a.align_s, raw_p1, b.chrom, b.align_s, raw_p2);
                const auto [bp1, bp2, mB] = resolve_hyp(b.chrom, 1 - b.align_s, raw_p2, a.chrom, 1 - a.align_s, raw_p1);

                bool pickA = true;
                bool decided = false;
                if (a.lib_s < 2 && b.lib_s < 2) {
                    const int matchA = (a.lib_s == a.align_s) + (b.lib_s == b.align_s);
                    const int matchB = (a.lib_s == (1 - a.align_s)) + (b.lib_s == (1 - b.align_s));
                    if (matchA != matchB) { pickA = (matchA > matchB); decided = true; }
                }
                if (!decided && mA.canonical != mB.canonical) {
                    pickA = mA.canonical; decided = true;
                }
                if (!decided && mA.canonical && mB.canonical && std::abs(mA.llr - mB.llr) > 0.1) {
                    pickA = (mA.llr > mB.llr); decided = true;
                }
                if (!decided) {
                    const double supA = idx.strand_support(a.chrom, a.align_s, ap1, D) +
                                        idx.strand_support(b.chrom, b.align_s, ap2, D);
                    const double supB = idx.strand_support(b.chrom, 1 - b.align_s, bp1, D) +
                                        idx.strand_support(a.chrom, 1 - a.align_s, bp2, D);
                    if (std::abs(supA - supB) > 1e-6) { pickA = (supA > supB); decided = true; }
                }
                if (!decided) {
                    pickA = canon_less(a.chrom, a.align_s, ap1, b.chrom, b.align_s, ap2,
                                       b.chrom, 1 - b.align_s, bp1, a.chrom, 1 - a.align_s, bp2);
                }

                const int c1 = pickA ? a.chrom : b.chrom;
                const int s1 = pickA ? a.align_s : (1 - b.align_s);
                const int p1 = pickA ? ap1 : bp1;
                const int c2 = pickA ? b.chrom : a.chrom;
                const int s2 = pickA ? b.align_s : (1 - a.align_s);
                const int p2 = pickA ? ap2 : bp2;

                if (is_excluded_cis(S, c1, s1, p1, c2, s2, p2)) continue;

                const SplitPiece& p5 = pickA ? a : b;
                const SplitPiece& p3 = pickA ? b : a;
                const int lo1 = (s1 == 0) ? p5.last_blk_start : p5.start;
                const int hi1 = (s1 == 0) ? p5.end : p5.first_blk_end;
                const int lo2 = (s2 == 0) ? p3.start : p3.last_blk_start;
                const int hi2 = (s2 == 0) ? p3.first_blk_end : p3.end;
                const int qlen = std::max(a.qend, b.qend) - std::min(a.qstart, b.qstart);
                const u32 cell = a.cell ? a.cell : b.cell;
                const bool has_umi = ((a.flags | b.flags) & 16) != 0;
                const u64 umi = (a.flags & 16) ? a.umi : ((b.flags & 16) ? b.umi : 0ULL);
                const u64 cell_h = (cell && S.cells && cell < S.cells->hash.size()) ? S.cells->hash[cell] : 0ULL;
                u64 dk = mix((u64)(u32)p5.start << 32 | (u64)(u32)p5.end);
                dk = mix(dk ^ ((u64)(u32)p3.start << 32 | (u64)(u32)p3.end));
                if (umis && has_umi) dk = mix(mix(umi) ^ cell_h ^ 0x517cc1b727220a95ULL);
                else if (cell_h) dk = mix(dk ^ cell_h);

                const bool chosen_can = pickA ? mA.canonical : mB.canonical;
                ++total_raw_pairs;
                if (chosen_can) ++total_can_pairs;
                else ++total_noncan_pairs;
                const BinKey bk1{c1, p1 / 2000}, bk2{c2, p2 / 2000};
                const auto bpair = std::make_pair(std::min(bk1, bk2), std::max(bk1, bk2));
                ++loc_all[bk1];
                ++loc_all[bk2];
                ++pair_all[bpair];
                if (chosen_can) ++pair_can[bpair];
                obs.push_back({c1, s1, p1, c2, s2, p2, lo1, hi1, lo2, hi2, qlen, mh, cell, dk, chosen_can});
            }
        }
        if (obs.empty()) return {};

        std::sort(obs.begin(), obs.end(), [&](const Obs& x, const Obs& y) {
            return std::tie(S.chrom[x.c1], x.s1, S.chrom[x.c2], x.s2, x.p1, x.p2, x.dedup) <
                   std::tie(S.chrom[y.c1], y.s1, S.chrom[y.c2], y.s2, y.p1, y.p2, y.dedup);
        });

        struct Clust {
            int c1, s1, p1, c2, s2, p2;
            int lo1, hi1, lo2, hi2;
            int distinct_n = 0;
            int raw_n = 0;
            int max_mh = 0;
            int span_p = 0;
            double mean_qlen = 150.0;
            bool is_circ = false;
            MotifInfo motif;
            vector<pair<u32, double>> cell_counts;
        };
        vector<Clust> clusts;

        for (size_t i = 0, j; i < obs.size(); i = j) {
            for (j = i + 1; j < obs.size() &&
                 obs[j].c1 == obs[i].c1 && obs[j].s1 == obs[i].s1 &&
                 obs[j].c2 == obs[i].c2 && obs[j].s2 == obs[i].s2; ++j) {}
            std::map<pair<int, int>, int> exact_w;
            for (size_t k = i; k < j; ++k) exact_w[{obs[k].p1, obs[k].p2}] += (obs[k].canonical ? 4 : 1);
            vector<size_t> order(j - i);
            std::iota(order.begin(), order.end(), i);
            std::sort(order.begin(), order.end(), [&](size_t x, size_t y) {
                const int wx = exact_w[{obs[x].p1, obs[x].p2}], wy = exact_w[{obs[y].p1, obs[y].p2}];
                if (wx != wy) return wx > wy;
                return std::tie(obs[x].p1, obs[x].p2, obs[x].dedup) < std::tie(obs[y].p1, obs[y].p2, obs[y].dedup);
            });
            vector<u8> used(j - i, 0);
            for (size_t a : order) {
                if (used[a - i]) continue;
                const int seed_p1 = obs[a].p1, seed_p2 = obs[a].p2;
                auto lo_it = std::lower_bound(obs.begin() + (ptrdiff_t)i, obs.begin() + (ptrdiff_t)j, seed_p1 - D,
                                              [](const Obs& o, int v) { return o.p1 < v; });
                vector<size_t> grp;
                for (size_t b = (size_t)(lo_it - obs.begin()); b < j && obs[b].p1 <= seed_p1 + D; ++b) {
                    if (!used[b - i] && std::abs(obs[b].p2 - seed_p2) <= D) {
                        grp.push_back(b);
                        used[b - i] = 1;
                    }
                }
                std::map<pair<int, int>, int> bp_cnt;
                std::unordered_set<u64> seen_dedup;
                std::map<u32, double> c_cnt;
                int lo1 = INT32_MAX, hi1 = 0, lo2 = INT32_MAX, hi2 = 0, max_mh = 0;
                double qsum = 0.0;
                for (size_t idx_o : grp) {
                    const Obs& o = obs[idx_o];
                    bp_cnt[{o.p1, o.p2}] += (o.canonical ? 4 : 1);
                    lo1 = std::min(lo1, o.lo1); hi1 = std::max(hi1, o.hi1);
                    lo2 = std::min(lo2, o.lo2); hi2 = std::max(hi2, o.hi2);
                    max_mh = std::max(max_mh, o.mh);
                    if (seen_dedup.insert(o.dedup).second) {
                        qsum += (double)o.qlen;
                        if (o.cell) c_cnt[o.cell] += 1.0;
                    }
                }
                const int dn = (int)seen_dedup.size();
                if (dn < 2) continue;
                pair<int, int> best_bp = {obs[a].p1, obs[a].p2};
                int best_w = -1;
                for (const auto& kv : bp_cnt)
                    if (kv.second > best_w) best_w = kv.second, best_bp = kv.first;

                if (is_excluded_cis(S, obs[a].c1, obs[a].s1, best_bp.first, obs[a].c2, obs[a].s2, best_bp.second))
                    continue;

                bool is_circ = false;
                if (obs[a].c1 == obs[a].c2 && obs[a].s1 == obs[a].s2) {
                    const int span = obs[a].s1 == 0 ? (best_bp.first - best_bp.second) : (best_bp.second - best_bp.first);
                    if (span >= MIN_CIRC_BP && span <= 200000) is_circ = true;
                }
                MotifInfo mi = check_motif(S, obs[a].c1, best_bp.first, obs[a].s1,
                                           obs[a].c2, best_bp.second, obs[a].s2);
                if (is_circ && !mi.canonical) continue;

                Clust cl;
                cl.c1 = obs[a].c1; cl.s1 = obs[a].s1; cl.p1 = best_bp.first;
                cl.c2 = obs[a].c2; cl.s2 = obs[a].s2; cl.p2 = best_bp.second;
                cl.lo1 = lo1; cl.hi1 = hi1; cl.lo2 = lo2; cl.hi2 = hi2;
                cl.distinct_n = dn;
                cl.raw_n = (int)grp.size();
                cl.max_mh = max_mh;
                cl.mean_qlen = qsum / std::max(1, dn);
                cl.is_circ = is_circ;
                cl.motif = std::move(mi);
                for (const auto& kv : c_cnt) cl.cell_counts.push_back(kv);
                clusts.push_back(std::move(cl));
            }
        }
        if (clusts.empty()) return {};

        if (!S.cross_mates.empty()) {
            struct FullPair {
                int c1, p1, c2, p2;
                u8 s1, s2;
            };
            vector<CrossMate> halves = S.cross_mates;
            std::sort(halves.begin(), halves.end(), [](const CrossMate& a, const CrossMate& b) {
                return std::tie(a.pair_key, a.is_r1, a.chrom, a.pos, a.strand) <
                       std::tie(b.pair_key, b.is_r1, b.chrom, b.pos, b.strand);
            });
            vector<FullPair> pairs;
            for (size_t i = 0, j; i < halves.size(); i = j) {
                for (j = i + 1; j < halves.size() && halves[j].pair_key == halves[i].pair_key; ++j) {}
                const CrossMate *r1 = nullptr, *r2 = nullptr;
                for (size_t k = i; k < j; ++k) {
                    if (halves[k].is_r1) { if (!r1) r1 = &halves[k]; }
                    else { if (!r2) r2 = &halves[k]; }
                }
                if (r1 && r2) {
                    if (std::tie(r1->chrom, r1->pos, r1->strand) <= std::tie(r2->chrom, r2->pos, r2->strand))
                        pairs.push_back({r1->chrom, r1->pos, r2->chrom, r2->pos, r1->strand, r2->strand});
                    else
                        pairs.push_back({r2->chrom, r2->pos, r1->chrom, r1->pos, r2->strand, r1->strand});
                }
            }
            if (!pairs.empty()) {
                std::map<pair<int, int>, vector<size_t>> cpair_idx;
                for (size_t ci = 0; ci < clusts.size(); ++ci) {
                    if (clusts[ci].is_circ) continue;
                    const int lo = std::min(clusts[ci].c1, clusts[ci].c2), hi = std::max(clusts[ci].c1, clusts[ci].c2);
                    cpair_idx[{lo, hi}].push_back(ci);
                }
                auto on_5p = [](int pos, int s, int bp, int d_max) -> int {
                    const int dist = (s == 0) ? (bp - pos) : (pos - bp);
                    return (dist >= -100 && dist <= d_max) ? std::max(0, dist) : -1;
                };
                auto on_3p = [](int pos, int s, int bp, int d_max) -> int {
                    const int dist = (s == 0) ? (pos - bp) : (bp - pos);
                    return (dist >= -100 && dist <= d_max) ? std::max(0, dist) : -1;
                };
                vector<std::unordered_set<u64>> cl_mate_dedup(clusts.size());
                const int d_max = 10000;
                for (const auto& cm : pairs) {
                    const int lo = std::min(cm.c1, cm.c2), hi = std::max(cm.c1, cm.c2);
                    auto it = cpair_idx.find({lo, hi});
                    if (it == cpair_idx.end()) continue;
                    size_t best_ci = SIZE_MAX;
                    int best_dist = INT32_MAX;
                    for (size_t ci : it->second) {
                        const Clust& cl = clusts[ci];
                        int d_tot = -1;
                        if (cm.c1 == cl.c1 && cm.c2 == cl.c2) {
                            const int d1 = on_5p(cm.p1, cl.s1, cl.p1, d_max);
                            const int d2 = on_3p(cm.p2, cl.s2, cl.p2, d_max);
                            if (d1 >= 0 && d2 >= 0 && (cm.s1 == (u8)cl.s1) && (cm.s2 == (u8)(1 - cl.s2)))
                                d_tot = d1 + d2;
                        }
                        if (cm.c1 == cl.c2 && cm.c2 == cl.c1) {
                            const int d1 = on_5p(cm.p2, cl.s1, cl.p1, d_max);
                            const int d2 = on_3p(cm.p1, cl.s2, cl.p2, d_max);
                            if (d1 >= 0 && d2 >= 0 && (cm.s2 == (u8)cl.s1) && (cm.s1 == (u8)(1 - cl.s2)))
                                d_tot = (d_tot < 0) ? (d1 + d2) : std::min(d_tot, d1 + d2);
                        }
                        if (d_tot >= 0 && (d_tot < best_dist || (d_tot == best_dist &&
                                           std::tie(S.chrom[cl.c1], cl.p1, S.chrom[cl.c2], cl.p2) <
                                           std::tie(S.chrom[clusts[best_ci].c1], clusts[best_ci].p1,
                                                    S.chrom[clusts[best_ci].c2], clusts[best_ci].p2)))) {
                            best_dist = d_tot;
                            best_ci = ci;
                        }
                    }
                    if (best_ci != SIZE_MAX) {
                        const u64 mk = mix(((u64)(u32)cm.p1 << 32 | (u64)(u32)cm.p2) ^ ((u64)(cm.s1 << 1 | cm.s2) << 60));
                        if (cl_mate_dedup[best_ci].insert(mk).second) ++clusts[best_ci].span_p;
                    }
                }
            }
        }

        const double split_mols = std::max(1.0, S.split_file_molecules);
        const double e_genes = (double)idx.n_genes;
        const double p_space_fus = std::max({1000.0, (double)total_raw_pairs, 0.5 * e_genes * (e_genes - 1.0)});
        const double p_space_circ = std::max({1000.0, (double)total_raw_pairs, 10.0 * e_genes});
        const double log_prior_fus = std::log(p_space_fus);
        const double log_prior_circ = std::log(p_space_circ);

        vector<ChimericCall> calls;
        for (const auto& cl : clusts) {
            const int k = cl.distinct_n;
            const int m = cl.is_circ ? 0 : cl.span_p;
            const BinKey bk1{cl.c1, cl.p1 / 2000}, bk2{cl.c2, cl.p2 / 2000};
            const auto bpair = std::make_pair(std::min(bk1, bk2), std::max(bk1, bk2));
            const int m1_tot = loc_all[bk1], m2_tot = loc_all[bk2];
            const int pair_n = pair_all[bpair];
            const int pair_can_n = pair_can[bpair];
            const bool same_bin = (bk1 == bk2);
            const int sub_pair = same_bin ? 2 * pair_n : pair_n;
            const double m1_bg = (double)std::max(0, m1_tot - sub_pair);
            const double m2_bg = (double)std::max(0, m2_tot - sub_pair);
            const double n_tot_bg = (double)std::max<i64>(0, (i64)total_raw_pairs - (i64)pair_n);
            const double n_can_bg = (double)std::max<i64>(0, (i64)total_can_pairs - (i64)pair_can_n);
            const double n_noncan_bg = std::max(0.0, n_tot_bg - n_can_bg);

            const double p_can_bg = (n_can_bg + 3.0) / (n_tot_bg + 256.0);
            double llr_motif = cl.motif.canonical
                ? std::log((cl.motif.str == "GT-AG" ? 0.980 : (cl.motif.str == "GC-AG" ? 0.015 : 0.002)) / p_can_bg)
                : std::log(0.003 / std::max(1e-6, 1.0 - p_can_bg));
            if (cl.motif.canonical && cl.max_mh > 0) llr_motif -= std::log((double)(cl.max_mh + 1));

            const double lam_pair = (m1_bg * m2_bg) / std::max(1.0, n_tot_bg);
            const double lam_loc = (2.0 * (double)D / 2000.0) * std::sqrt((m1_bg + 1.0) * (m2_bg + 1.0));
            const double d1 = idx.local_cov(cl.c1, cl.p1), d2 = idx.local_cov(cl.c2, cl.p2);
            const double rho_noncan = n_noncan_bg / split_mols;
            const double lam_rt = cl.motif.canonical
                ? (2.0 * n_can_bg * (d1 / idx.total_cov) * (d2 / idx.total_cov))
                : (rho_noncan * std::max(d1, d2));
            const double lam_bg = lam_pair + lam_loc + lam_rt;

            const double llr_split = poisson_glrt((double)k, lam_bg);
            const double llr_span = (m > 0) ? poisson_glrt((double)m, std::max(0.01, 0.25 * lam_bg)) : 0.0;
            const double log_prior = cl.is_circ ? log_prior_circ : log_prior_fus;
            const double logit = llr_split + llr_span + llr_motif - log_prior;
            const double p_junc = 1.0 / (1.0 + std::exp(-std::clamp(logit, -30.0, 30.0)));

            const double est = (double)k + (double)m;
            const double l_intron = S.lasting(est);
            const double l_rna = 1.0 - (1.0 - l_intron) * (1.0 - S.stranded_evidence);
            const double p_call = p_junc * l_rna;
            if (p_call < 0.5) continue;

            ChimericCall call;
            call.is_circ = cl.is_circ;
            call.c1 = cl.c1; call.c2 = cl.c2;
            call.pos1 = cl.p1; call.pos2 = cl.p2;
            call.s1 = cl.s1; call.s2 = cl.s2;
            call.split_reads = k;
            call.spanning_pairs = m;
            call.motif = cl.motif.str;
            call.canonical = cl.motif.canonical;
            call.est_counts = est;
            call.p = p_call;
            call.cell_counts = cl.cell_counts;

            if (cl.is_circ) {
                call.exons1 = circ_exons(idx, cl.c1, cl.s1, cl.p1, cl.p2, cl.lo1, cl.hi1, cl.lo2, cl.hi2);
                const double exL = std::max(1.0, exon_len(call.exons1));
                call.eff_len = std::max(1.0, cl.mean_qlen - 30.0);
                call.rate = est / call.eff_len;
                call.cov = est * cl.mean_qlen / exL;
            } else {
                call.exons1 = reconstruct_arm(idx, cl.c1, cl.s1, cl.p1, true, cl.lo1, cl.hi1, D);
                call.exons2 = reconstruct_arm(idx, cl.c2, cl.s2, cl.p2, false, cl.lo2, cl.hi2, D);
                const double exL = std::max(1.0, exon_len(call.exons1) + exon_len(call.exons2));
                const double mean_frag = std::max(100.0, S.fragment);
                const double eff_split = std::max(1.0, cl.mean_qlen - 30.0);
                const double eff_span = (m > 0) ? std::max(1.0, mean_frag - 30.0) : 0.0;
                call.eff_len = (m > 0) ? std::min(exL, eff_split + eff_span) : std::min(exL, eff_split);
                call.rate = est / std::max(1.0, call.eff_len);
                call.cov = est * cl.mean_qlen / exL;
            }
            if (call.exons1.empty() || (!cl.is_circ && call.exons2.empty())) continue;
            if (!cl.is_circ && cl.c1 == cl.c2 && cl.s1 != cl.s2 &&
                call.exons1.front().first < call.exons2.back().second &&
                call.exons2.front().first < call.exons1.back().second) continue;
            calls.push_back(std::move(call));
        }

        std::sort(calls.begin(), calls.end(), [&](const ChimericCall& a, const ChimericCall& b) {
            return std::tie(a.is_circ, S.chrom[a.c1], a.pos1, a.s1, S.chrom[a.c2], a.pos2, a.s2) <
                   std::tie(b.is_circ, S.chrom[b.c1], b.pos1, b.s1, S.chrom[b.c2], b.pos2, b.s2);
        });
        int nf = 0, nc = 0;
        for (auto& c : calls) c.id = c.is_circ ? ("CIRC" + std::to_string(++nc)) : ("F" + std::to_string(++nf));
        return calls;
    }

    static double fpkm_of(const ChimericCall& c, const Norm& N) {
        const double exL = exon_len(c.exons1) + exon_len(c.exons2);
        return (N.fpkm_denom > 0.0 && exL > 0.0) ? (1e9 * c.est_counts / (exL * N.fpkm_denom)) : 0.0;
    }

    static string extract_seq(const Genome& G, int chrom, int strand, const vector<Block>& exons) {
        static constexpr char B[5] = "ACGT";
        string seq, piece;
        auto append = [&](const string& raw) {
            seq.reserve(seq.size() + raw.size());
            for (char ch : raw) seq.push_back(((unsigned char)ch < 4) ? B[(unsigned char)ch] : 'N');
        };
        if (strand == 0) {
            for (const Block& e : exons) { piece.clear(); G.read(chrom, 0, e.first, e.second, piece); append(piece); }
        } else {
            for (auto it = exons.rbegin(); it != exons.rend(); ++it) {
                piece.clear();
                G.read(chrom, 1, -it->second, -it->first, piece);
                append(piece);
            }
        }
        return seq;
    }

    static void write_gtf_and_fasta_into(File& f, File* fa, const Sample& S, const vector<ChimericCall>& calls, const Norm& N) {
        for (const auto& c : calls) {
            const double fpkm = fpkm_of(c, N), tpm = N.tpm_rate(c.rate);
            const int score = std::clamp((int)std::lround(1000.0 * c.p), 0, 1000);
            const int p1_1b = pos1_1based(c.pos1, c.s1);
            const int p2_1b = pos2_1based(c.pos2, c.s2);
            if (c.is_circ) {
                const char st = S.strandless ? '.' : "+-"[c.s1];
                const int lo = c.exons1.front().first + 1, hi = c.exons1.back().second;
                const string tid = c.id + ".1";
                f.printf("%s\tweft\ttranscript\t%d\t%d\t%d\t%c\t.\tgene_id \"%s\"; transcript_id \"%s\"; cov \"%.3f\"; "
                         "FPKM \"%.3f\"; TPM \"%.3f\"; est_counts \"%.3f\"; found_again \"%.4f\"; chimeric_type \"circRNA\"; "
                         "backsplice_donor \"%d\"; backsplice_acceptor \"%d\"; split_reads \"%d\"; junction_motif \"%s\";\n",
                         S.chrom[c.c1].c_str(), lo, hi, score, st, c.id.c_str(), tid.c_str(),
                         c.cov, fpkm, tpm, c.est_counts, c.p, p1_1b, p2_1b, c.split_reads, c.motif.c_str());
                int en = 0;
                for (const Block& e : c.exons1)
                    f.printf("%s\tweft\texon\t%d\t%d\t%d\t%c\t.\tgene_id \"%s\"; transcript_id \"%s\"; exon_number \"%d\";\n",
                             S.chrom[c.c1].c_str(), e.first + 1, e.second, score, st, c.id.c_str(), tid.c_str(), ++en);
                if (fa && !S.G.empty() && S.G.size(c.c1)) {
                    const string seq = extract_seq(S.G, c.c1, c.s1, c.exons1);
                    if (!seq.empty()) {
                        fa->printf(">%s.1 circRNA %s:%d-%d(%c) motif=%s\n",
                                   c.id.c_str(), S.chrom[c.c1].c_str(), std::min(p1_1b, p2_1b), std::max(p1_1b, p2_1b), st, c.motif.c_str());
                        for (size_t i = 0; i < seq.size(); i += 80)
                            fa->printf("%.*s\n", (int)std::min<size_t>(80, seq.size() - i), seq.data() + i);
                    }
                }
            } else {
                const char st1 = S.strandless ? '.' : "+-"[c.s1];
                const char st2 = S.strandless ? '.' : "+-"[c.s2];
                const int lo1 = c.exons1.front().first + 1, hi1 = c.exons1.back().second;
                const int lo2 = c.exons2.front().first + 1, hi2 = c.exons2.back().second;
                const string t5 = c.id + ".5p", t3 = c.id + ".3p";
                const string partner3 = S.chrom[c.c2] + ":" + std::to_string(p2_1b) + "(" + st2 + ")";
                const string partner5 = S.chrom[c.c1] + ":" + std::to_string(p1_1b) + "(" + st1 + ")";
                f.printf("%s\tweft\ttranscript\t%d\t%d\t%d\t%c\t.\tgene_id \"%s\"; transcript_id \"%s\"; cov \"%.3f\"; "
                         "FPKM \"%.3f\"; TPM \"%.3f\"; est_counts \"%.3f\"; found_again \"%.4f\"; chimeric_type \"fusion_5p\"; "
                         "fusion_partner \"%s\"; split_reads \"%d\"; spanning_pairs \"%d\"; junction_motif \"%s\";\n",
                         S.chrom[c.c1].c_str(), lo1, hi1, score, st1, c.id.c_str(), t5.c_str(),
                         c.cov, fpkm, tpm, c.est_counts, c.p, partner3.c_str(), c.split_reads, c.spanning_pairs, c.motif.c_str());
                int en = 0;
                for (const Block& e : c.exons1)
                    f.printf("%s\tweft\texon\t%d\t%d\t%d\t%c\t.\tgene_id \"%s\"; transcript_id \"%s\"; exon_number \"%d\";\n",
                             S.chrom[c.c1].c_str(), e.first + 1, e.second, score, st1, c.id.c_str(), t5.c_str(), ++en);
                f.printf("%s\tweft\ttranscript\t%d\t%d\t%d\t%c\t.\tgene_id \"%s\"; transcript_id \"%s\"; cov \"0.000\"; "
                         "FPKM \"0.000\"; TPM \"0.000\"; est_counts \"0.000\"; found_again \"%.4f\"; chimeric_type \"fusion_3p\"; "
                         "fusion_partner \"%s\"; split_reads \"%d\"; spanning_pairs \"%d\"; junction_motif \"%s\";\n",
                         S.chrom[c.c2].c_str(), lo2, hi2, score, st2, c.id.c_str(), t3.c_str(),
                         c.p, partner5.c_str(), c.split_reads, c.spanning_pairs, c.motif.c_str());
                en = 0;
                for (const Block& e : c.exons2)
                    f.printf("%s\tweft\texon\t%d\t%d\t%d\t%c\t.\tgene_id \"%s\"; transcript_id \"%s\"; exon_number \"%d\";\n",
                             S.chrom[c.c2].c_str(), e.first + 1, e.second, score, st2, c.id.c_str(), t3.c_str(), ++en);
                if (fa && !S.G.empty() && S.G.size(c.c1) && S.G.size(c.c2)) {
                    const string seq = extract_seq(S.G, c.c1, c.s1, c.exons1) + extract_seq(S.G, c.c2, c.s2, c.exons2);
                    if (!seq.empty()) {
                        fa->printf(">%s %s:%d(%c)::%s:%d(%c) motif=%s\n",
                                   c.id.c_str(), S.chrom[c.c1].c_str(), p1_1b, st1, S.chrom[c.c2].c_str(), p2_1b, st2, c.motif.c_str());
                        for (size_t i = 0; i < seq.size(); i += 80)
                            fa->printf("%.*s\n", (int)std::min<size_t>(80, seq.size() - i), seq.data() + i);
                    }
                }
            }
        }
    }

    static void write_gene_abund_into(File& f, const Sample& S, const vector<ChimericCall>& calls, const Norm& N) {
        for (const auto& c : calls) {
            const char st = S.strandless ? '.' : "+-"[c.s1];
            const int lo = c.exons1.front().first + 1, hi = c.exons1.back().second;
            const string gname = c.is_circ ? "circRNA" : (S.chrom[c.c1] + "::" + S.chrom[c.c2]);
            f.printf("%s\t%s\t%s\t%c\t%d\t%d\t%.6f\t%.6f\t%.6f\t%.6f\n",
                     c.id.c_str(), gname.c_str(), S.chrom[c.c1].c_str(), st, lo, hi, c.cov, fpkm_of(c, N), N.tpm_rate(c.rate), c.est_counts);
        }
    }

    static vector<BallgownExtra> to_ballgown_extra(const vector<ChimericCall>& calls, const Norm& N) {
        vector<BallgownExtra> out;
        for (const auto& c : calls) {
            if (c.is_circ) {
                out.push_back({c.c1, c.s1, c.id + ".1", c.id, "-", c.exons1, c.cov, fpkm_of(c, N)});
            } else {
                out.push_back({c.c1, c.s1, c.id + ".5p", c.id, "-", c.exons1, c.cov, fpkm_of(c, N)});
                out.push_back({c.c2, c.s2, c.id + ".3p", c.id, "-", c.exons2, 0.0, 0.0});
            }
        }
        return out;
    }

    static void write_cell_matrix_into(File& f, const Sample& S, const vector<ChimericCall>& calls) {
        if (!S.cells) return;
        for (const auto& c : calls) {
            const string tid = c.is_circ ? (c.id + ".1") : (c.id + ".5p");
            vector<pair<string, double>> rows;
            for (const auto& [cid, cnt] : c.cell_counts) {
                if (!cid || cid >= S.cells->rank.size()) continue;
                const u32 rk = S.cells->rank[cid];
                if (rk > 0 && rk <= S.cells->name.size() && cnt >= 5e-4)
                    rows.push_back({S.cells->name[rk - 1], cnt});
            }
            std::sort(rows.begin(), rows.end());
            for (const auto& [bc, cnt] : rows)
                f.printf("%s\t%s\t%s\t%.3f\n", bc.c_str(), tid.c_str(), c.id.c_str(), cnt);
        }
    }
};

}  // namespace weft::rg
