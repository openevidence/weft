"""Exactness checks for compact de novo long-read assembly."""
from dataclasses import asdict
import gzip
from pathlib import Path
import random
import shutil
import subprocess

import pytest
import weft


def test_denovo_restores_callers_thread_count(tmp_path):
    lib = weft.core._load_c_lib()
    if not hasattr(lib, "omp_get_max_threads"):
        pytest.skip("no OpenMP runtime")
    previous = lib.omp_get_max_threads()
    other = 2 if previous == 1 else 1
    reads = tmp_path / "tiny.fa"
    reads.write_text(">a\nACGT\n")
    out = str(tmp_path / "out.fa")
    try:
        weft.assemble_denovo(str(reads), out, threads=other)
        assert lib.omp_get_max_threads() == previous
        missing = tmp_path / "empty.fa"
        missing.touch()
        with pytest.raises(ValueError, match="different numbers"):
            weft.assemble_denovo(str(reads), out, str(missing), threads=other)
        assert lib.omp_get_max_threads() == previous
    finally:
        lib.omp_set_num_threads(previous)


def test_cached_and_reread_molecules_match(tmp_path):
    rng = random.Random(7192)
    short = tmp_path / "short.fa"
    short.write_text(">a\n" + "ACGT" * 20 + "\n")
    long = tmp_path / "reads.fq.gz"
    with gzip.open(long, "wt") as f:
        for i in range(4):
            seq = rng.choices("ACGT", k=800 + 70 * i)
            for j in range(25):
                read = list(seq)
                for _ in range(18):
                    read[rng.randrange(len(seq))] = rng.choice("ACGT")
                if j % 5 == 1:
                    read[112] = "N"
                s = "".join(read) + "A" * 22
                if j % 3 == 0:
                    q = "I" * len(s)
                elif j % 3 == 1:
                    q = "".join(rng.choices("JKLMNOP", k=len(s)))
                else:
                    q = "".join("~" if p % 11 else "6" for p in range(len(s)))
                f.write(f"@{i}_{j}\n{s}\n+\n{q}\n")

    def assemble(paths, threads):
        output = tmp_path / "out.fa"
        result = weft.assemble_denovo([str(p) for p in paths], str(output), threads=threads)
        assert result.n_transcripts == 4
        return asdict(result), output.read_bytes()

    # A short first file releases the provisional cache, not the records.
    assert assemble([short, long], 1) == assemble([long, short], 4)


def test_ragged_scores_match_dense_recurrence(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("requires a C++20 compiler")
    include = Path(weft.__file__).resolve().parent / "csrc"
    if not include.is_dir():
        include = Path(__file__).resolve().parent.parent / "src" / "weft" / "csrc"
    src = tmp_path / "grid.cpp"
    exe = tmp_path / "grid"
    src.write_text(r"""
#include "weft_lr_consensus.hpp"
#include <cassert>
#include <random>

int main() {
    using namespace wl;
    std::mt19937 g(173);
    QModel model;
    model.uniform(0.02, 0.04, 0.03);
    MLPolish dp;
    dp.em = &model;
    for (int width : {1, 3, 8, 12, 31}) {
        dp.w = width;
        for (int rep = 0; rep < 48; ++rep) {
            int m = 1 + g() % 90, n = 1 + g() % 80;
            string s(n, ' '), q(m, ' ');
            for (char& x : s) x = "ACGTN"[g() % 5];
            for (char& x : q) x = "ACGTN"[g() % 5];
            MLSeg r{};
            r.m = m;
            r.n = n;
            r.q = q.data();
            r.ctr.resize(n + 1);
            for (int j = 0; j <= n; ++j) r.ctr[j] = g() % (m + 1);
            if (rep % 3) r.ctr.front() = 0;
            if (rep % 4) r.ctr.back() = m;
            std::sort(r.ctr.begin(), r.ctr.end());
            dp.prepare(r);
            dp.compute(r, s);
            dp.matrix<true>(r, s);
            for (int step : {1, -1}) {
                // Full rectangular storage, single-cell updates, no wavefronts.
                vector<vector<float>> a(m + 1, vector<float>(n + 1, dp.NEG));
                for (int u = 0; u <= m; ++u) {
                    int i = step > 0 ? u : m - u;
                    for (int v = 0; v <= n; ++v) {
                        int j = step > 0 ? v : n - v;
                        float& z = a[i][j];
                        if (std::abs(i - r.ctr[j]) <= width) {
                            if (!u && !v) z = 0;
                            if (u && v) {
                                int p = i - (step > 0), t = j - (step > 0);
                                z = a[i-step][j-step] + (q[p] == s[t] ? r.M[p] : r.X[p]);
                            }
                            if (v) z = std::max(z, a[i][j-step] + r.Dl[i]);
                            if (u) z = std::max(z, a[i-step][j] + r.I[i - (step > 0)]);
                        }
                        float got = step > 0 ? dp.cell<false>(r, i, j) : dp.cell<true>(r, i, j);
                        assert(got == z);
                    }
                }
            }
        }
    }
}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", f"-I{include}", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_clipped_postings_match_direct_enumeration(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("requires a C++20 compiler")
    include = Path(weft.__file__).resolve().parent / "csrc"
    if not include.is_dir():
        include = Path(__file__).resolve().parent.parent / "src" / "weft" / "csrc"
    src = tmp_path / "index.cpp"
    exe = tmp_path / "index"
    src.write_text(r"""
#include "weft_lr_sync.hpp"
#include <cassert>
#include <random>

using namespace wl;

template<class Slot, class Pos>
void check(int k) {
    std::mt19937 g(613);
    string unit, tandem, q;
    for (int i = 0; i < 79; ++i) unit += "ACGT"[g() % 4];
    for (int i = 0; i < 16; ++i) tandem += unit;
    vector<Read> r(4);
    r[0].pack(tandem + 'N' + revcomp(tandem), q);
    r[1].pack(revcomp(tandem), q);
    r[2].pack(tandem, q);
    r[3].pack(string(200, 'N'), q);
    for (size_t i = 0; i < r.size(); ++i) r[i].source = i;
    auto seq = [&](size_t i) { return r[i].seq(); };
    SeedPlan plan(r.size(), 1, k, 3, seq);
    SeedTable<Slot, Pos> index(std::move(plan), seq);
    typename SeedTable<Slot, Pos>::Ordered ordered;
    for (int pass = 0; pass < 2; ++pass) {
        size_t total = 0;
        for (size_t j = 0; j < r.size(); ++j) {
            std::map<uint64_t, vector<pair<int, int>>> targets;
            syncmers(seq(j), k, 3, [&](uint64_t word, int pos, int strand) {
                if (targets[word].size() < 8) targets[word].emplace_back(pos, strand);
            });
            for (size_t i = 0; i < r.size(); ++i) for (int flip : {0, 1}) {
                if (i == j) continue;
                int n = (int)r[i].size();
                vector<pair<int, int>> ref, got;
                syncmers(seq(i), k, 3, [&](uint64_t word, int pos, int strand) {
                    auto it = targets.find(word);
                    if (it == targets.end()) return;
                    for (auto [p, s] : it->second)
                        if ((s ^ strand) == flip) ref.emplace_back(flip ? n-k-pos : pos, p);
                });
                index.anchors(i, j, flip, n, ordered);
                ordered.take(got);
                std::sort(ref.begin(), ref.end());
                assert(ref == got);
                total += got.size();
            }
        }
        assert(total > 0);
        if (pass == 0) {
            // Lose different numbers of bases at either side of the cut.
            size_t right = tandem.size() + 14;
            string a = seq(0).substr(0, tandem.size()-31), b = seq(0).substr(right);
            Read child;
            r[0].canonical(a, q, false);
            child.canonical(b, q, false);
            index.split(r[0], child, right, 0);
            r.push_back(std::move(child));
            std::sort(r.begin(), r.end(), Read::before);
            index.reorder(r, 4);
        }
    }
}

int main() {
    check<uint32_t, uint16_t>(11);
    check<uint64_t, uint32_t>(31);
}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", f"-I{include}", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
