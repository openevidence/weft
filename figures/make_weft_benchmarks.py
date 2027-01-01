#!/usr/bin/env python3
"""Draw the WEFT benchmark figure used in the README.

Every number, count and ratio in the figure is read from weft_benchmarks_data.json. The
statements in the panel titles and notes are checked against the same file before
drawing, and the de novo ratios in panel d are recomputed from the times and memory
behind panel c, so a statement or ratio that no longer matches the data stops the script.

    python make_weft_benchmarks.py [--data weft_benchmarks_data.json] [--outdir .] [--font-dir DIR]

Writes weft_benchmarks.png and weft_benchmarks.svg. Needs only matplotlib. Text is
set in Arial, Helvetica or Liberation Sans, whichever is found first; --font-dir adds
a folder of .ttf files to search. With none of them, matplotlib's own font is used.
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.patheffects import withStroke

HERE = Path(__file__).resolve().parent
W, H, DPI = 14.0, 16.5, 250

INK, MUTED, GRID, RULE = "#1F2933", "#5B6670", "#E7EAED", "#B8C0C8"
BAND = "#F3F6F8"
COSTLIER = "#FBF3EE"                 # backdrop of panel d where WEFT needs more than the rival
WEFT, WEFT_LIGHT = "#00617F", "#7DB9CA"
COLOR = {
    "WEFT": WEFT,
    "StringTie 3": "#8093A8",
    "IsoQuant 4.2": "#E3A42F",
    "Scallop2": "#C9583E",
    "rnaSPAdes 4.3": "#8C847B",
    "RNA-Bloom 2.0": "#E8AE97",
}
MARKER = {"WEFT": "o", "StringTie 3": "o", "IsoQuant 4.2": "D", "Scallop2": "^"}
SIZE = {"WEFT": 10.5, "StringTie 3": 8.5, "IsoQuant 4.2": 7.4, "Scallop2": 9.2}

BASE, SMALL, TITLE, LETTER = 13, 12, 15.5, 19
HALO = [withStroke(linewidth=3, foreground="white")]      # keeps gridlines off the value labels
HALO_COSTLIER = [withStroke(linewidth=3, foreground=COSTLIER)]

# Names shown in the figure for the labels used in the data file. A label that is not
# listed here raises KeyError, so a changed data file cannot be drawn under an old name.
SECTION_A = [("Long-read", "Long reads"), ("Short-read", "Short paired-end reads"),
             ("Hybrid", "Short and long reads together")]
SECTION_B = [
    ("Simulated mouse, 15% of isoforms held out", {
        "Mouse PacBio\n(full -G)": "PacBio",
        "Mouse ONT R10.4\n(full -G)": "ONT R10.4",
        "Mouse ONT R9.4\n(full -G)": "ONT R9.4"}),
    ("Same reads, reduced annotation (mean of 3)", {
        "Thin 1-tx/gene\n(PB / R10 / R9 avg)": "1 isoform per gene",
        "Sparse chr19-only\n(PB / R10 / R9 avg)": "Chromosome 19 only"}),
    ("Real human, 30% held out (multi-protocol truth)", {
        "6 Real Human Sets\n(30% held out)": "Mean of 6 datasets"}),
]
LABEL_C = {
    "S. pombe PE (1M)": "S. pombe",
    "SEQC2 UHR PE (2M)": "SEQC2 UHR",
    "HepG2 PE (2M)": "HepG2",
    "WTC11 PE (2M)": "WTC11",
    "Mouse mESC PacBio": "Mouse mESC\nPacBio",
    "WTC11 PacBio": "WTC11\nPacBio",
    "WTC11 ONT dRNA": "WTC11\nONT dRNA",
    "A549 ONT dRNA": "A549\nONT dRNA",
}
SECTION_D = [
    ("Human WTC11, no annotation", {
        "Unguided WTC11 (4 sets, 8t)\nvs StringTie 3": "vs StringTie 3 (4 sets)",
        "Unguided WTC11 LR (8t)\nvs IsoQuant 4.2": "vs IsoQuant 4.2 (long reads)"}),
    ("Human WTC11, with annotation (-G)", {
        "Guided -G WTC11 (3 sets, 8t)\nvs StringTie 3": "vs StringTie 3 (3 sets)"}),
    ("De novo, yeast and 3 human sets", {
        "De novo yeast (8t)\nvs rnaSPAdes 4.3": "vs rnaSPAdes 4.3 (yeast)",
        "De novo human (3 sets, 8t)\nvs rnaSPAdes 4.3": "vs rnaSPAdes 4.3 (human)",
        "De novo human (3 sets, 8t)\nvs RNA-Bloom 2.0": "vs RNA-Bloom 2.0 (human)"}),
]
DNA = [
    ("Paired-end DNA reads", {"Human WGS PE (-G)": "True annotation",
                              "Human WGS PE (decoy -G)": "Decoy annotation"}),
    ("Nanopore DNA reads", {"Human ONT WGS (-G)": "True annotation",
                            "Human ONT WGS (decoy -G)": "Decoy annotation"}),
]


def style(font_dir):
    if font_dir:
        for path in sorted(Path(font_dir).rglob("*.ttf")):
            font_manager.fontManager.addfont(str(path))
    have = {f.name for f in font_manager.fontManager.ttflist}
    family = next(f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans") if f in have)
    mpl.rcParams.update({
        "font.family": family, "font.size": BASE, "text.color": INK,
        "axes.edgecolor": RULE, "axes.linewidth": 1.0, "axes.labelcolor": INK, "axes.labelsize": BASE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": SMALL, "ytick.labelsize": BASE,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 7,
        "svg.fonttype": "path", "svg.hashsalt": "weft", "legend.frameon": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def panel(fig, left, top, width, height):
    """Axes placed in inches from the top-left corner of the figure."""
    return fig.add_axes([left / W, 1 - (top + height) / H, width / W, height / H])


def text_at(fig, x, y, s, **kw):
    kw.setdefault("va", "baseline")
    return fig.text(x / W, 1 - y / H, s, **kw)


def heading(fig, x, y, letter, title):
    if letter:
        text_at(fig, x, y, letter, fontsize=LETTER, fontweight="bold")
        x += 0.31
    wide = mpl.rcParams["font.family"] == ["DejaVu Sans"]        # wider letters, so a smaller title
    text_at(fig, x, y, title, fontsize=TITLE * (0.9 if wide else 1))


def key(fig, x, y, handles, spacing=1.6):
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(x / W, 1 - y / H), ncols=len(handles),
               fontsize=BASE, handletextpad=0.45, columnspacing=spacing, borderaxespad=0, borderpad=0,
               handlelength=1.1, handleheight=0.8)


def swatch(name, label=None):
    return Patch(facecolor=COLOR[name], label=label or name)


def dot(name):
    return Line2D([], [], ls="", marker=MARKER[name], ms=SIZE[name], mfc=COLOR[name], mec="white", mew=0.8, label=name)


def grid_x(ax):
    ax.grid(axis="x", color=GRID, lw=1)
    ax.spines["left"].set_color(RULE)


def value(ax, x, y, s, best, dx=5):
    ax.annotate(s, (x, y), xytext=(dx, 0), textcoords="offset points", va="center_baseline", ha="left",
                fontsize=SMALL, color=WEFT if best else INK, fontweight="bold" if best else "normal",
                path_effects=HALO, zorder=6)


# ---------------------------------------------------------------- panel a
def draw_a(fig, rows):
    assert {r["modality"] for r in rows} == {k for k, _ in SECTION_A}
    assert all(r["weft"] > max(v for v in (r["stringtie"], r["alt"]) if v is not None) for r in rows)
    heading(fig, 0.3, 0.42, "a", f"With a reference genome, WEFT leads on all {len(rows)} real datasets")
    key(fig, 0.63, 0.76, [dot(n) for n in ("WEFT", "StringTie 3", "IsoQuant 4.2", "Scallop2")])

    ax = panel(fig, 2.42, 1.0, 4.1, 4.95)
    y, ticks, labels = 0.0, [], []
    for modality, title in SECTION_A:
        ax.text(0, y, title, transform=ax.get_yaxis_transform(), ha="left", va="center_baseline",
                fontweight="bold", fontsize=SMALL, color=MUTED, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=2.5))
        y += 1
        for r in (r for r in rows if r["modality"] == modality):
            points = [("StringTie 3", r["stringtie"])]
            if r["alt"] is not None:
                points.append((r["alt_name"], r["alt"]))
            ax.plot([min(v for _, v in points), r["weft"]], [y, y], color="#CBD3DA", lw=2.2, zorder=2,
                    solid_capstyle="round")
            for name, v in points + [("WEFT", r["weft"])]:
                ax.plot(v, y, marker=MARKER[name], ms=SIZE[name], mfc=COLOR[name], mec="white", mew=0.8,
                        zorder=4 if name == "WEFT" else 3, ls="")
            value(ax, r["weft"], y, f"{r['weft']:.2f}", True, dx=9)
            ticks.append(y)
            labels.append(r["label"])
            y += 1
        y += 0.15
    ax.set(xlim=(0, 20.8), ylim=(y - 0.55, -0.55), xticks=range(0, 21, 5))
    ax.set_yticks(ticks, labels)
    ax.set_xlabel("Exact intron-chain F1 (%)", labelpad=5)
    grid_x(ax)
    text_at(fig, 0.63, 6.7, "Scored against every annotated isoform, expressed in the sample or not.",
            fontsize=SMALL, color=MUTED)


# ---------------------------------------------------------------- panel b
def span(values, digits):
    """The range of a list of values, as in 17.0–25.5."""
    return f"{min(values):.{digits}f}–{max(values):.{digits}f}"


def recall(f1, precision):
    return f1 * precision / (2 * precision - f1)


def draw_b(fig, rows, full):
    data = {r["label"]: r for r in rows}
    assert set(data) == {k for _, m in SECTION_B for k in m}
    assert all(r["weft"] > max(v for v in (r["stringtie"], r["isoquant"]) if v is not None) for r in rows)
    heading(fig, 7.3, 0.42, "b", "WEFT stays accurate even with a thin or sparse annotation")
    key(fig, 7.63, 0.76, [swatch(n) for n in ("WEFT", "StringTie 3", "IsoQuant 4.2")])

    ax = panel(fig, 9.12, 1.0, 4.58, 4.95)
    y, ticks, labels, step = 0.0, [], [], 0.92
    for title, members in SECTION_B:
        ax.text(0, y, title, transform=ax.get_yaxis_transform(), ha="left", va="center_baseline",
                fontweight="bold", fontsize=SMALL, color=MUTED, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=2.5))
        y += 1.3
        for k, label in members.items():
            r = data[k]
            for i, (name, v) in enumerate((("WEFT", r["weft"]), ("StringTie 3", r["stringtie"]),
                                           ("IsoQuant 4.2", r["isoquant"]))):
                if v is None:
                    ax.annotate("IsoQuant: no matched run", (0, y + i * step), xytext=(5, 0), textcoords="offset points",
                                va="center_baseline", fontsize=SMALL, color=MUTED, style="italic")
                    continue
                ax.barh(y + i * step, v, height=0.8, color=COLOR[name], zorder=3)
                value(ax, v, y + i * step, f"{v:.1f}", name == "WEFT")
            ticks.append(y + step)
            labels.append(label)
            if k.startswith("6 Real Human"):
                ax.text(70, y + step / 2, f"+{r['weft'] - r['stringtie']:.1f} points\nover StringTie 3", va="center",
                        ha="left", color=WEFT, fontweight="bold", fontsize=BASE, linespacing=1.25,
                        bbox=dict(facecolor="white", edgecolor="none", pad=2))
            y += 3 * step + 0.5
        y += 0.35
    ax.set(xlim=(0, 109), ylim=(y - 1.0, -0.65), xticks=range(0, 101, 20))
    ax.set_yticks(ticks, labels)
    ax.set_xlabel("Exact intron-chain F1 (%)", labelpad=5)
    grid_x(ax)

    # the same option scored against the complete annotation, where WEFT is behind
    sets = [r for k, r in full.items() if k.startswith("wtc11_")]
    assert len(sets) == 3 and all(r["weft_f1"] < r["stringtie_f1"] for r in sets)
    assert all(recall(r["weft_f1"], r["weft_pr"]) < recall(r["stringtie_f1"], r["stringtie_pr"]) for r in sets)
    f1, pr = ({t: [r[f"{t}_{k}"] for r in sets] for t in ("weft", "stringtie")} for k in ("f1", "pr"))
    text_at(fig, 7.63, 6.7, "With full GENCODE as -G (WTC11, 8 threads), WEFT trails StringTie 3:",
            fontsize=SMALL, color=MUTED)
    text_at(fig, 7.63, 6.92, f"lower recall, F1 {span(f1['weft'], 1)} vs {span(f1['stringtie'], 1)}, precision "
                             f"{span(pr['weft'], 0)}% vs {span(pr['stringtie'], 0)}% ({len(sets)} sets).",
            fontsize=SMALL, color=MUTED)


# ---------------------------------------------------------------- panel c
def draw_c(fig, pe, lr):
    tools = (("WEFT", "weft"), ("rnaSPAdes 4.3", "rnaspades"), ("RNA-Bloom 2.0", "rnabloom"))
    everything = pe + lr
    assert all(r["weft_f1"] > max(r[f"{t}_f1"] for _, t in tools[1:] if f"{t}_f1" in r) for r in everything)
    top = 7.46
    heading(fig, 0.3, top, "c", f"Without a reference genome, WEFT has the highest F1 on all {len(everything)} real datasets")
    key(fig, 0.63, top + 0.34, [swatch(n) for n, _ in tools])
    text_at(fig, 13.7, top + 0.39, "Scored against every annotated isoform, as in a, from small read sets.", ha="right",
            fontsize=SMALL, color=MUTED)

    yeast = [r for r in pe if r["label"].startswith("S. pombe")]
    human = [r for r in pe if r not in yeast]
    assert len(yeast) == 1
    plot_top, plot_h, row_y = top + 0.95, 1.95, 0.235
    left0, right, gap_y, gap = 1.62, 13.7, 0.78, 0.35
    unit = (right - left0 - gap_y - gap) / (3.9 + 3 * 3.9 + 4 * 2.9)
    boxes = [("yeast", yeast, 3.9, left0), ("human", human, 3 * 3.9, left0 + 3.9 * unit + gap_y)]
    boxes.append(("long", lr, 4 * 2.9, boxes[1][3] + boxes[1][2] * unit + gap))

    # chimeric-contig counts sit directly under their bars, for every paired-end dataset
    band_l, band_r = boxes[0][3], boxes[1][3] + boxes[1][2] * unit
    fig.add_artist(Rectangle((band_l / W, 1 - (plot_top + plot_h + 0.05 + 0.29) / H), (band_r - band_l) / W, 0.29 / H,
                             facecolor=BAND, edgecolor="none", zorder=0))
    text_at(fig, left0 - 0.1, plot_top + plot_h + row_y, "Chimeric contigs", ha="right", fontsize=SMALL)

    for name, rows, span, left in boxes:
        ax = panel(fig, left, plot_top, span * unit, plot_h)
        ax.patch.set_alpha(0)
        per = 3 if name != "long" else 2
        used = [t for t in tools if f"{t[1]}_f1" in rows[0]]
        assert len(used) == per
        ymax = 54 if name == "yeast" else 5.4
        centers = []
        for g, r in enumerate(rows):
            start = g * (per + 0.9) + 0.95
            for i, (tool, k) in enumerate(used):
                v = r[f"{k}_f1"]
                ax.bar(start + i, v, width=0.86, color=COLOR[tool], zorder=3)
                ax.annotate(f"{v:.1f}" if v >= 10 else f"{v:.2f}", (start + i, v), xytext=(0, 4),
                            textcoords="offset points", ha="center", fontsize=SMALL, path_effects=HALO, zorder=6,
                            color=WEFT if tool == "WEFT" else INK, fontweight="bold" if tool == "WEFT" else "normal")
                if f"{k}_splits" in r:
                    text_at(fig, left + (start + i) * unit, plot_top + plot_h + row_y, f"{r[f'{k}_splits']}", ha="center",
                            fontsize=SMALL, color=WEFT if tool == "WEFT" else INK,
                            fontweight="bold" if tool == "WEFT" else "normal")
            centers.append(start + (per - 1) / 2)
        ax.set(xlim=(0, span), ylim=(0, ymax), yticks=[0, 10, 20, 30, 40, 50] if name == "yeast" else range(0, 6))
        ax.set_xticks(centers, [LABEL_C[r["label"]] for r in rows])
        ax.tick_params(axis="x", labelsize=BASE, pad=30 if name != "long" else 8)
        ax.tick_params(axis="y", labelsize=SMALL, labelleft=name != "long")
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=1)
        text_at(fig, left, plot_top - 0.12, {"yeast": "Yeast, 1M read pairs", "human": "Human, 2M read pairs each",
                                             "long": "Long reads, vs RNA-Bloom 2.0 (same scale)"}[name],
                fontweight="bold", fontsize=SMALL, color=MUTED)
        if name == "yeast":
            ax.set_ylabel("Exact one-to-one\nisoform F1 (%)", labelpad=8, linespacing=1.2)
            ax.get_xticklabels()[0].set_style("italic")


# ---------------------------------------------------------------- panel d
def check_denovo_ratios(eff, pe):
    """Each de novo ratio is WEFT's total over the rival's total for the datasets it covers."""
    yeast = [r for r in pe if r["label"].startswith("S. pombe")]
    human = [r for r in pe if r not in yeast]
    data = {r["mode"]: r for r in eff}
    for mode, rows, rival in (("De novo yeast (8t)\nvs rnaSPAdes 4.3", yeast, "rnaspades"),
                              ("De novo human (3 sets, 8t)\nvs rnaSPAdes 4.3", human, "rnaspades"),
                              ("De novo human (3 sets, 8t)\nvs RNA-Bloom 2.0", human, "rnabloom")):
        for field, k in (("time_ratio", "wall_s"), ("ram_ratio", "ram_gb")):
            ratio = sum(r[f"weft_{k}"] for r in rows) / sum(r[f"{rival}_{k}"] for r in rows)
            assert round(ratio, 2) == data[mode][field], (mode, field, ratio)


def draw_d(fig, eff, dna):
    top, plot_top, plot_h = 11.4, 12.02, 3.5
    data = {r["mode"]: r for r in eff}
    assert set(data) == {k for _, m in SECTION_D for k in m} and len(data) == len(eff)
    heading(fig, 0.3, top, "d", "Runtime and peak memory relative to rivals")
    key(fig, 0.63, top + 0.34, [Patch(facecolor=WEFT, label="WEFT runtime"),
                                Patch(facecolor=WEFT_LIGHT, label="WEFT peak memory")])

    left, width, limit = 2.92, 3.6, 2.62
    ax = panel(fig, left, plot_top, width, plot_h)
    ax.axvspan(1, limit, color=COSTLIER, lw=0, zorder=0)
    y, ticks, labels = 0.0, [], []
    for title, members in SECTION_D:
        ax.add_patch(Rectangle((-0.01, y - 0.42), 1.02, 0.76, transform=ax.get_yaxis_transform(), clip_on=False,
                               facecolor="white", edgecolor="none", zorder=5))
        ax.text(0, y, title, transform=ax.get_yaxis_transform(), ha="left", va="center_baseline",
                fontweight="bold", fontsize=SMALL, color=MUTED, zorder=6)
        ax.plot([1, 1], [y + 0.36, y + 0.4 + len(members)], color=INK, lw=1.3, ls=(0, (4, 3)), zorder=4)
        y += 0.86
        for k, label in members.items():
            for j, (field, c) in enumerate((("time_ratio", WEFT), ("ram_ratio", WEFT_LIGHT))):
                v, at = data[k][field], y + (j - 0.5) * 0.4
                assert v < limit - 0.3
                ax.barh(at, v, height=0.36, color=c, zorder=3)
                if 0.65 < v < 1:                 # beside the bar this label would lie on the 1× line
                    ax.annotate(f"{v:.2f}×", (v, at), xytext=(-5, 0), textcoords="offset points", ha="right",
                                va="center_baseline", fontsize=SMALL, color="white" if c == WEFT else INK, zorder=6)
                else:
                    ax.annotate(f"{v:.2f}×", (v, at), xytext=(5, 0), textcoords="offset points", ha="left",
                                va="center_baseline", fontsize=SMALL, fontweight="bold" if v > 1 else "normal",
                                path_effects=HALO_COSTLIER if v > 1 else HALO, zorder=6)
            ticks.append(y)
            labels.append(label)
            y += 1
        y -= 0.06
    note = dict(textcoords="offset points", ha="left", va="center_baseline", fontsize=SMALL,
                path_effects=HALO_COSTLIER, zorder=6)
    ax.annotate("rival = 1×", (1, ticks[-3]), xytext=(8, 0), **note)
    ax.annotate("Shaded: WEFT needs", (1, ticks[-2]), xytext=(8, 0), color=MUTED, **note)
    ax.annotate("more time or memory", (1, ticks[-2]), xytext=(8, -14.5), color=MUTED, **note)
    ax.set(xlim=(0, limit), ylim=(y - 0.45, -0.36), xticks=[0, 0.5, 1, 1.5, 2, 2.5])
    ax.set_xticklabels(["0", "0.5×", "1×", "1.5×", "2×", "2.5×"])
    ax.set_yticks(ticks, labels)
    ax.set_xlabel("Relative to the rival (lower is better)", labelpad=5)
    grid_x(ax)
    text_at(fig, 0.63, plot_top + plot_h + 0.75, "8 threads. WTC11 rows: geometric mean over sets. Human de novo: 3-set totals.",
            fontsize=SMALL, color=MUTED)

    data = {r["dataset"]: r for r in dna}
    assert set(data) == {k for _, m in DNA for k in m}
    assert all(r["weft"] == 0 for r in dna)
    heading(fig, 7.3, top, "", "Zero false splicing from human genomic DNA")
    key(fig, 7.3, top + 0.34, [swatch("WEFT"), swatch("StringTie 3")])
    each = 1.26
    for p, ((title, members), limit, ticks) in enumerate(zip(DNA, (15000, 113), ([0, 5000, 10000], [0, 40, 80]))):
        at_top = plot_top + 0.3 + p * (plot_h - each - 0.3)
        ax = panel(fig, 9.12, at_top, 4.58, each)
        for i, k in enumerate(members):
            for j, (tool, field) in enumerate((("WEFT", "weft"), ("StringTie 3", "stringtie"))):
                v, y = data[k][field], i + (j - 0.5) * 0.4
                assert v < limit
                ax.barh(y, v, height=0.36, color=COLOR[tool], zorder=3)
                value(ax, v, y, f"{v:,}", tool == "WEFT")
        ax.set(xlim=(0, limit), ylim=(1.5, -0.5), xticks=ticks)
        ax.set_xticklabels([f"{t:,}" for t in ticks])
        ax.set_yticks(range(len(members)), list(members.values()))
        text_at(fig, 9.12, at_top - 0.09, title, fontweight="bold", fontsize=SMALL, color=MUTED)
        grid_x(ax)
    ax.set_xlabel("False spliced transcripts (correct answer: 0)", labelpad=5)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=HERE / "weft_benchmarks_data.json")
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--font-dir", type=Path, default=None)
    args = ap.parse_args()
    data = json.loads(args.data.read_text())
    style(args.font_dir)

    efficiency = data["panel_d_efficiency_and_dna_nulls"]["efficiency_vs_incumbents"]
    check_denovo_ratios(efficiency, data["panel_c_denovo_pe"])

    fig = plt.figure(figsize=(W, H))
    draw_a(fig, data["panel_a_ref_guided_and_hybrid"])
    draw_b(fig, data["panel_b_annotation_guided"], data["panel_b_full_gencode_wtc11_note"])
    draw_c(fig, data["panel_c_denovo_pe"], data["panel_c_denovo_lr"])
    draw_d(fig, efficiency, data["panel_d_efficiency_and_dna_nulls"]["genomic_dna_spliced_fps"])

    args.outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.outdir / "weft_benchmarks.png", dpi=DPI, metadata={"Software": None})
    svg = args.outdir / "weft_benchmarks.svg"
    fig.savefig(svg, metadata={"Date": None, "Creator": None, "Title": "WEFT benchmarks"})
    return fig


if __name__ == "__main__":
    main()
