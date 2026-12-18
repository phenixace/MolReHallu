"""Render current Figures 1d,e, 2 and 3 from the released numerical workbooks.
Adapted from figures/make_nmi_figures.py with the same panel layouts and colours.
Run from the repository root.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd() / "figures"))
import nature_figures as nf

BLUE   = "#3E6DA0"   # Chem-R            / SMILES channel
GREEN  = "#5B9B79"   # ChemDFM-R         / faithful, correct, clean, performance (good)
GREY   = "#8A8E99"   # ether-0           / functional-group channel (neutral, decorative)
PURPLE = "#8A6BA6"   # R1-Distill-8B     / fabricated, wrong (bad)
BLUELT = "#8FB4D6"   # Chem-R-Faithful   (light-blue tint of the Chem-R lineage)
INDIGO = "#3B4E86"   # Chem-R-Faithful (deep blue-violet, lineage)
GRAYD  = "#4F5866"   # input copy  (dark neutral)
GRAYL  = "#C7CBD2"   # trace copy  (light neutral)
GOOD_LT = "#BBD9C8"  # light-green fill (good)
BAD_LT  = "#D6C7E0"  # light-purple fill (bad)
GRAYREF = "0.55"     # gridlines, reference / identity lines

PAL = {
    "Chem-R": BLUE, "ChemDFM-R": GREEN, "ether-0": GREY, "DeepSeek-R1-Distill": PURPLE,
    "Chem-R-Faithful": INDIGO,
}
# semantic / channel aliases -- reuse palette hues so a colour means one thing throughout
C_SMILES, C_FG, C_GOOD, C_BAD = BLUE, GREY, GREEN, PURPLE
# ONE cool sequential ramp for all continuous data (heatmap AND token saliency); darker = higher
CMAP = LinearSegmentedColormap.from_list(
    "cool_seq", ["#F3F3F1", "#CAD3DA", "#8FA3B8", "#546B8C", "#2C3E5C"])

# raw workbook name -> canonical display name
DISPLAY = {
    "Chem-R": "Chem-R", "ChemDFM-R": "ChemDFM-R", "ether-0": "ether-0",
    "DeepSeek-R1-Distill": "DeepSeek-R1-Distill", "Chem-R-Faithful": "Chem-RF",
}
# compact labels for tight legends / annotations
SHORT = {
    "Chem-R": "Chem-R", "ChemDFM-R": "ChemDFM-R", "ether-0": "ether-0",
    "DeepSeek-R1-Distill": "R1-Distill", "Chem-R-Faithful": "Chem-RF",
}

GEN12 = [
    ("cap2mol", "cap2mol"), ("mol2cap", "mol2cap"), ("retrosynthesis", "retro"),
    ("s2_MolCustom_AtomNum", "MC-Atom"), ("s2_MolCustom_BondNum", "MC-Bond"),
    ("s2_MolCustom_FunctionalGroup", "MC-FG"), ("s2_MolEdit_AddComponent", "ME-Add"),
    ("s2_MolEdit_DelComponent", "ME-Del"), ("s2_MolEdit_SubComponent", "ME-Sub"),
    ("s2_MolOpt_LogP", "MO-LogP"), ("s2_MolOpt_MR", "MO-MR"), ("s2_MolOpt_QED", "MO-QED"),
]


def pc(raw: str) -> str:
    return PAL[raw]

def plabel(ax, letter: str) -> None:
    """Bold panel letter, lifted above the title so it never collides."""
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-3, 9),
                textcoords="offset points", fontsize=8, fontweight="bold",
                ha="left", va="bottom", annotation_clip=False)

def title(ax, text: str) -> None:
    ax.set_title(text, fontsize=7, fontweight="bold", pad=4)

def _headroom(vals, pad=3.0, step=5.0):
    """Upper y-limit that leaves room for the value labels drawn just above each point.
    Derived from the data so a rung growing past a hardcoded limit cannot clip the series."""
    return float(np.ceil((max(vals) + pad) / step) * step)

def save(fig, stem):
    fig.savefig(HERE / (stem + ".pdf"), bbox_inches="tight", pad_inches=0.02,
                facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def read(n, sheet):
    return pd.read_excel(DATA / f"Source_Data_Figure_{n}.xlsx", sheet_name=sheet, header=1)


def _chemr_cap2mol():
    d = read(3, "Response scores")
    return d["ER"].to_numpy(dtype=float), d["Exact match (0 or 1)"].to_numpy(dtype=int)


def fig1_measures() -> None:
    d = read(1, "Task scores").rename(columns={"Model":"model", "Task":"task", "Performance":"perf"})
    d = d[d.task.isin([t for t, _ in GEN12])]
    MODELS = ["Chem-R", "Chem-R-Faithful", "ChemDFM-R", "ether-0", "DeepSeek-R1-Distill"]
    W = [("IR", 0.15, "#C7CBD2"), ("IO", 0.25, "#8A8E99"),
         ("ER", 0.25, "#8A6BA6"), ("EO", 0.35, "#3E6DA0")]

    def wmean(m, c):                       # simple mean over the generative tasks
        return float(d[d.model == m][c].mean())

    contrib = {m: [w * wmean(m, k) for k, w, _ in W] for m in MODELS}
    overall = {m: sum(contrib[m]) for m in MODELS}
    perf = {m: wmean(m, "perf") for m in MODELS}
    order = sorted(MODELS, key=lambda m: overall[m])          # ascending by overall
    x = np.arange(len(order))
    xl = [SHORT.get(m, m) for m in order]

    fig = plt.figure(figsize=(nf.COL2, nf.COL2 * 0.38), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.0])

    # (d) overall hallucination vs task performance
    axd = fig.add_subplot(gs[0, 0]); plabel(axd, "d")
    w = 0.38
    b1 = axd.bar(x - w / 2, [overall[m] for m in order], w, color=C_BAD, label="fixed-weight error score")
    b2 = axd.bar(x + w / 2, [perf[m] for m in order], w, color=C_GOOD, label="task performance")
    axd.bar_label(b1, fmt="%.1f", fontsize=5.0, padding=1)
    axd.bar_label(b2, fmt="%.1f", fontsize=5.0, padding=1)
    axd.set_xticks(x); axd.set_xticklabels(xl, rotation=18, ha="right", fontsize=5.6)
    axd.set_ylabel("score")
    axd.set_ylim(0, max(max(overall.values()), max(perf.values())) * 1.18)
    axd.legend(fontsize=5.0, loc="upper center", frameon=False, borderpad=0.2,
               handlelength=0.9, handletextpad=0.4, ncol=2, columnspacing=1.0)
    title(axd, "Scores averaged equally across 12 tasks")

    # (e) composition: share of each model's overall from the four error types
    axe = fig.add_subplot(gs[0, 1]); plabel(axe, "e")
    bottom = np.zeros(len(order))
    for j, (dim, wt, col) in enumerate(W):
        share = np.array([100 * contrib[m][j] / overall[m] for m in order])
        axe.bar(x, share, 0.64, bottom=bottom, color=col, label=f"{dim} ({wt:.0%})",
                edgecolor="white", linewidth=0.4)
        for xi, v, b in zip(x, share, bottom):
            if v >= 6:
                axe.text(xi, b + v / 2, f"{v:.0f}", ha="center", va="center",
                         fontsize=5.0, color="white")
        bottom += share
    axe.set_xticks(x); axe.set_xticklabels(xl, rotation=18, ha="right", fontsize=5.6)
    axe.set_ylabel("share of error score (%)")
    axe.set_ylim(0, 100)
    # Legend above the axes, with the title lifted clear of it. The bars are a 100%
    # stack, so there is no room inside; below the axes it collided with the rotated
    # tick labels.
    axe.legend(ncol=4, fontsize=5.0, loc="lower center", bbox_to_anchor=(0.5, 1.005),
               frameon=False, columnspacing=1.0, handlelength=1.0, handletextpad=0.4,
               borderpad=0.1, borderaxespad=0.0)
    axe.set_title("Contributions at fixed weights", fontsize=7, fontweight="bold", pad=13)
    save(fig, "fig1_measures")


def fig2_widespread() -> None:
    d = read(2, "Task measurements").rename(columns={
        "Model":"model", "Task":"task", "Mean ER":"ER", "Semantic entropy (nats)":"semantic_entropy",
        "Error score (active weights)":"overall", "Specific category precision (%)":"cp",
        "Trace length (characters)":"length"})
    entropy_r = read(2, "Model correlation").iloc[0, 1]
    SURV5 = ["Chem-R", "Chem-R-Faithful", "ChemDFM-R", "ether-0", "DeepSeek-R1-Distill"]
    # paper analyses the 12 generation+S2 tasks only (no classification/CLS tasks);
    # restrict here so every per-model aggregate (SE, overall, ER, cp, length) is
    # over the same 12-task universe as the panel-a heatmap.
    d = d[d.model.isin(SURV5) & d.task.isin([t for t, _ in GEN12])]

    def agg(m, c):
        return float(d[d.model == m][c].mean())

    fig = plt.figure(figsize=(nf.COL2, nf.COL2 * 0.82), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 1.0])

    # (a) heatmap models x 12 tasks
    axa = fig.add_subplot(gs[0, :])
    plabel(axa, "a")
    tasks = [t for t, _ in GEN12]
    mat = np.array([[float(d[(d.model == m) & (d.task == t)]["ER"].mean()) for t in tasks]
                    for m in SURV5])
    vmax = float(np.nanmax(mat))
    im = axa.imshow(mat, cmap=CMAP, vmin=0, vmax=vmax, aspect="auto")
    axa.set_xticks(range(len(tasks)))
    axa.set_xticklabels([lab for _, lab in GEN12], rotation=40, ha="right", fontsize=5.5)
    axa.set_yticks(range(len(SURV5)))
    axa.set_yticklabels([DISPLAY[m] for m in SURV5])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            axa.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.0,
                     color="white" if v > 0.5 * vmax else "0.15")
    axa.tick_params(length=0)
    for s in axa.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=axa, fraction=0.03, pad=0.025)
    cb.set_label("Mean ER", fontsize=6)
    cb.ax.tick_params(labelsize=5, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    title(axa, "Mean ER by model and task")

    # (b) bubble: semantic entropy vs overall, size ~ ER
    axb = fig.add_subplot(gs[1, 0])
    plabel(axb, "b")
    for m in SURV5:
        x, y, er = agg(m, "semantic_entropy"), agg(m, "overall"), agg(m, "ER")
        axb.scatter(x, y, s=er * 7 + 18, color=pc(m), alpha=0.85, edgecolor="white",
                    linewidth=0.6, zorder=3)
        is_rf = m == "Chem-R-Faithful"
        axb.annotate(DISPLAY[m], (x, y), textcoords="offset points",
                     xytext=(5, -1) if is_rf else (5, 4), ha="left",
                     va="center" if is_rf else "baseline",
                     fontsize=5.2, color=pc(m))
    axb.set_xlabel("Semantic entropy (nats)")
    axb.set_ylabel("Error score (active weights)")
    axb.set_xlim(0.99, 1.48)
    axb.set_ylim(5, 55)
    axb.text(0.97, 0.95, f"$r = {entropy_r:.2f}$, $n = 5$", transform=axb.transAxes, ha="right",
             va="top", fontsize=5.6, color=GRAYREF)
    title(axb, r"Sample diversity and error score")

    # (c) claim precision lollipop
    axc = fig.add_subplot(gs[1, 1])
    plabel(axc, "c")
    fab = {m: 100 - agg(m, "cp") for m in SURV5}
    order = sorted(SURV5, key=lambda m: fab[m])
    for i, m in enumerate(order):
        v = fab[m]
        axc.plot([0, v], [i, i], color=pc(m), lw=1.4, zorder=1)
        axc.scatter(v, i, s=26, color=pc(m), zorder=3, edgecolor="white", linewidth=0.5)
        axc.text(v + 2, i, f"{v:.1f}", va="center", fontsize=5.4, color=pc(m))
    axc.set_yticks(range(len(order)))
    axc.set_yticklabels([DISPLAY[m] for m in order], fontsize=5.6)
    axc.set_xlim(0, 62)
    axc.set_xlabel("Unsupported specific categories (%)")
    title(axc, "Unsupported categories remain detectable")

    # (d) length vs ER scatter (log-x)
    axd = fig.add_subplot(gs[2, 0])
    plabel(axd, "d")
    for m in SURV5:
        x, y = agg(m, "length"), agg(m, "ER")
        ha = "right" if m == SURV5[-1] else "left"
        dx = -5 if ha == "right" else 5
        axd.scatter(x, y, s=32, color=pc(m), edgecolor="white", linewidth=0.6, zorder=3)
        axd.annotate(DISPLAY[m], (x, y), xytext=(dx, 4), textcoords="offset points",
                     fontsize=5.2, color=pc(m), ha=ha)
    axd.set_ylim(0,30)
    axd.set_xscale("log")
    axd.set_xlim(7e2, 2.2e4)
    axd.set_xlabel("Trace length (characters)")
    axd.set_ylabel("Mean ER")
    title(axd, r"Trace length and ER")

    # (e) training-stage ladder: fabrication falls, performance saturates
    axe = fig.add_subplot(gs[2, 1])
    plabel(axe, "e")
    lad = read(2, "Training stages")
    labs = ["base", "SFT", "Chem-R", "Chem-RF"]
    fabv = lad["Unsupported specific categories (%)"].to_numpy()
    perf = lad["Response-weighted performance"].to_numpy()
    xx = np.arange(len(labs))
    axe.plot(xx, fabv, "-o", color=C_BAD, ms=3.5, lw=1.3)
    for xi, v in zip(xx, fabv):
        axe.text(xi, v + 1.4, f"{v:.1f}", ha="center", fontsize=5.0, color=C_BAD)
    axe.set_ylabel("Unsupported categories (%)", color=C_BAD)
    axe.tick_params(axis="y", labelcolor=C_BAD)
    axe.set_ylim(0, _headroom(fabv))
    axr = axe.twinx()
    axr.plot(xx, perf, "-s", color=C_GOOD, ms=3, lw=1.3)
    axr.set_ylabel("Response-weighted score", color=C_GOOD)
    axr.tick_params(axis="y", labelcolor=C_GOOD)
    axr.set_ylim(0, _headroom(perf))
    axr.spines["right"].set_visible(True)
    axr.spines["right"].set_color(C_GOOD)
    axr.spines["top"].set_visible(False)
    axe.set_xticks(xx)
    axe.set_xticklabels(labs, fontsize=5.4)
    title(axe, "Error rates across training stages")
    save(fig, "fig2_widespread")


def fig3_accuracy_gap() -> None:
    er, exact = _chemr_cap2mol()
    corr, wrong = er[exact == 1], er[exact == 0]
    fig = plt.figure(figsize=(nf.COL2, nf.COL2 * 0.56), layout="constrained")
    gs = fig.add_gridspec(2, 3)

    # (a) violin + inner quartile box -- correct vs wrong ER distributions
    axa = fig.add_subplot(gs[0, :2])
    plabel(axa, "a")
    data, cols = [corr, wrong], [C_GOOD, C_BAD]
    parts = axa.violinplot(data, positions=[1, 2], showextrema=False, widths=0.82)
    for pcbody, c in zip(parts["bodies"], cols):
        pcbody.set_facecolor(c); pcbody.set_alpha(0.28)
        pcbody.set_edgecolor(c); pcbody.set_linewidth(1.1)
    bp = axa.boxplot(data, positions=[1, 2], widths=0.12, showfliers=False,
                     patch_artist=True, medianprops=dict(color="white", lw=1.1),
                     whiskerprops=dict(color="0.4", lw=0.7), capprops=dict(color="0.4", lw=0.7),
                     boxprops=dict(lw=0), zorder=5)
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.95)
    for i, (v, c) in enumerate(zip(data, cols), start=1):
        axa.annotate(f"mean {v.mean():.1f}", (i, v.mean()), xytext=(11, 0),
                     textcoords="offset points", fontsize=5.6, color=c, va="center",
                     fontweight="bold", zorder=6)
    axa.set_xticks([1, 2]); axa.set_xticklabels([f"correct (n = {len(corr):,})", f"incorrect (n = {len(wrong):,})"])
    axa.set_ylabel("ER")
    axa.set_ylim(-3, 79)
    axa.set_yticks([0,15,30,45,60,75])
    r = np.corrcoef(er, exact)[0, 1]
    axa.text(0.5, 0.99, f"Pearson $r = {r:.2f}$",
             transform=axa.transAxes, ha="center", va="top", fontsize=5.8,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", lw=0.4))
    title(axa, "ER by exact match on cap2mol (Chem-R)")

    # (b) mosaic -- each cell's AREA is its share of responses (width = fabricating vs
    #     faithful, height within a column = correct vs wrong)
    axb = fig.add_subplot(gs[0, 2])
    plabel(axb, "b")
    n = len(er)
    rf = np.sum((exact == 1) & (er > 0)) / n
    rc = np.sum((exact == 1) & (er == 0)) / n
    wf = np.sum((exact == 0) & (er > 0)) / n
    wc = np.sum((exact == 0) & (er == 0)) / n
    fab, faith = rf + wf, rc + wc
    g = 0.012
    cells = [(0, fab, 1 - rf / fab, rf / fab, C_BAD, rf, "correct\nER > 0", "white"),
             (0, fab, 0, wf / fab, BAD_LT, wf, "incorrect\nER > 0", "0.15"),
             (fab, faith, 1 - rc / faith, rc / faith, C_GOOD, rc, "correct\nER = 0", "white"),
             (fab, faith, 0, wc / faith, GOOD_LT, wc, "incorrect\nER = 0", "0.15")]
    for x0, w, y0, h, c, pct, lab, tc in cells:
        axb.add_patch(Rectangle((x0 + g / 2, y0 + g / 2), w - g, h - g, facecolor=c,
                                edgecolor="none"))
        axb.text(x0 + w / 2, y0 + h / 2 + 0.055, f"{pct * 100:.1f}%", ha="center",
                 va="center", fontsize=8, fontweight="bold", color=tc)
        axb.text(x0 + w / 2, y0 + h / 2 - 0.11, lab, ha="center", va="center",
                 fontsize=5.0, color=tc)
    axb.set_xlim(0, 1); axb.set_ylim(0, 1); axb.set_aspect("equal")
    axb.set_xticks([fab / 2, fab + faith / 2])
    axb.set_xticklabels(["ER > 0", "ER = 0"], fontsize=5.2)
    axb.set_yticks([]); axb.tick_params(length=0)
    for s in axb.spines.values():
        s.set_visible(False)
    title(axb, r"Share of all 3,300 responses")

    # (c) clean vs fabricating performance scatter
    SURV5 = ["Chem-R", "Chem-R-Faithful", "ChemDFM-R", "ether-0", "DeepSeek-R1-Distill"]
    fam = read(3, "Task families").rename(columns={
        "Model":"model", "Task family":"family", "Performance at ER = 0":"perf_er0",
        "Performance at ER > 0":"perf_erpos", "Zero ER (%)":"pct_er0"})
    axc = fig.add_subplot(gs[1, :2])
    plabel(axc, "c")
    mk = {"cap2mol": "o", "mol2cap": "s", "retrosynthesis": "^", "s2": "D"}
    for _, row in fam.iterrows():
        axc.scatter(row["perf_er0"], row["perf_erpos"], s=28, color=pc(row["model"]),
                    marker=mk.get(row["family"], "o"), edgecolor="white", linewidth=0.5,
                    alpha=0.9, zorder=3)
    axc.plot([0, 72], [0, 72], color=GRAYREF, ls=(0, (4, 3)), lw=0.7, zorder=0)
    axc.set_xlim(-3, 72); axc.set_ylim(-3, 72)
    axc.set_xlabel("performance at ER = 0")
    axc.set_ylabel("performance at ER > 0")
    title(axc, "Task scores by ER (equal weights for the nine S² tasks)")
    tleg = [Line2D([], [], marker=mk[f], ls="", color="0.45", markersize=3.2,
                   label={"retrosynthesis":"retro","s2":"S²"}.get(f,f)) for f in mk]
    mleg = [Line2D([], [], marker="s", ls="", color=pc(m), markersize=3.2, label=DISPLAY[m])
            for m in SURV5]
    leg1 = axc.legend(handles=tleg, loc="lower right", fontsize=5.0, handletextpad=0.2,
                      labelspacing=0.2, title="task", title_fontsize=5.0, borderpad=0.3)
    axc.add_artist(leg1)
    axc.legend(handles=mleg, loc="upper left", fontsize=5.0, handletextpad=0.2,
               labelspacing=0.2, borderpad=0.3)

    # (d) % clean traces per family
    axd = fig.add_subplot(gs[1, 2])
    plabel(axd, "d")
    fams = ["cap2mol", "mol2cap", "retrosynthesis", "s2"]
    x = np.arange(len(fams)); w = 0.16
    for k, m in enumerate(SURV5):
        vals = [float(fam[(fam.model == m) & (fam.family == f)]["pct_er0"].mean()) for f in fams]
        axd.bar(x + (k - 2) * w, vals, w, color=pc(m))
    axd.set_xticks(x)
    axd.set_xticklabels(["cap2mol", "mol2cap", "retro", "S²"], rotation=25, ha="right", fontsize=5.2)
    axd.set_ylabel("Responses with ER = 0 (%)")
    axd.set_ylim(0, 100)
    title(axd, "Zero ER by response count")
    save(fig, "fig3_accuracy_gap")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("revision/Source_Data"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    DATA, HERE = args.data, args.out
    HERE.mkdir(exist_ok=True, parents=True)
    fig1_measures()
    fig2_widespread()
    fig3_accuracy_gap()
