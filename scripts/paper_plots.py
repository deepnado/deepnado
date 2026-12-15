"""Plot a compare_tornet group against the TorNet paper's 5-seed CNN.

usage: python paper_plots.py <compare prefix> <group> <out prefix> [epoch-curve JSON ...]
Writes <out>_metrics.png (every metric and view: seeds, mean ± sd, paper mean ± sd, Welch p)
<out>_pr.png (each seed's precision-recall curve per view) and, given epoch_curve.py JSON,
<out>_epochs.png (each seed's test score by epoch, per view, against the paper's band).
"""

import json
import os
import re
import sys

import numpy as np
from matplotlib.figure import Figure
from scipy.stats import ttest_ind_from_stats
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_tornet import PAPER_CNN, VIEWS  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
SEED_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
VIEW_NAMES = {
    "NC": "All nulls vs. tornadoes",
    "RC": "Random nulls vs. tornadoes",
    "WC": "Warnings vs. tornadoes",
}
METRICS = [
    ("AUC_PD_ap", 2, "AUC-PD"),
    ("AUC", 1, "AUC"),
    ("CSI_max", 3, "Best CSI"),
    ("ACC_max", 0, "Best accuracy"),
]

prefix, group, out = sys.argv[1:4]
epoch_files = sys.argv[4:]
d = json.load(open(prefix + ".json"))
members = d["groups"][group]
seed_of = {m: int(re.search(r"_seed(\d+)/", d["paths"][m]).group(1)) for m in members}
members = sorted(members, key=seed_of.get)
n = len(members)


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


fig = Figure(figsize=(11, 11), dpi=150, facecolor="white")
axes = fig.subplots(len(METRICS), len(VIEWS))
rng = np.random.default_rng(0)
for r, (key, pi, label) in enumerate(METRICS):
    for c, view in enumerate(VIEWS):
        ax = axes[r, c]
        style(ax)
        vals = np.array([d["runs"][m][view][key] for m in members])
        mean, sd = vals.mean(), vals.std(ddof=1)
        pm, ps = PAPER_CNN[view][pi]
        p = ttest_ind_from_stats(mean, sd, n, pm, ps, 5, equal_var=False).pvalue
        ax.errorbar(0, pm, yerr=ps, fmt="o", color=ORANGE, ms=8, capsize=6, lw=2)
        x = 1 + rng.uniform(-0.12, 0.12, n)
        ax.scatter(x, vals, s=22, color=BLUE, alpha=0.45, edgecolors="white", lw=0.8, zorder=3)
        ax.errorbar(1.32, mean, yerr=sd, fmt="o", color=BLUE, ms=8, capsize=6, lw=2)
        ax.set_xlim(-0.6, 1.9)
        ax.set_xticks([0, 1.15], ["Paper CNN\n(5 seeds)", f"t7\n({n} seeds)"], color=INK)
        diff = mean - pm
        ax.set_title(f"{label}: {diff:+.3f}, p = {p:.3g}", fontsize=9, color=INK, loc="left")
        if c == 0:
            ax.set_ylabel(label, color=INK)
        if r == 0:
            ax.annotate(
                VIEW_NAMES[view],
                (0.5, 1.22),
                xycoords="axes fraction",
                ha="center",
                fontsize=11,
                color=INK,
                weight="bold",
            )
fig.suptitle(
    f"t7 (identity start, seeds {', '.join(str(seed_of[m]) for m in members)}) "
    "vs. the TorNet paper's CNN on the test set",
    color=INK,
    fontsize=13,
    y=0.995,
)
fig.text(
    0.5,
    0.005,
    "Light dots: each seed. Solid dots and bars: mean ± sample std. "
    "p: Welch's t-test on the means.",
    ha="center",
    color=INK2,
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.015, 1, 0.975))
fig.savefig(out + "_metrics.png")

z = np.load(prefix + ".npz")
labels, category = z["labels"], z["category"]
fig = Figure(figsize=(13, 4.6), dpi=150, facecolor="white")
axes = fig.subplots(1, len(VIEWS))
for ax, (view, drop) in zip(axes, VIEWS.items()):
    style(ax)
    ax.grid(color=GRID, lw=0.8)
    keep = np.ones_like(labels, bool) if drop is None else category != drop
    for i, m in enumerate(members):
        prec, rec, _ = precision_recall_curve(labels[keep], z[m][keep])
        ax.plot(
            rec,
            prec,
            color=SEED_COLORS[i],
            lw=1.6,
            label=f"seed {seed_of[m]} (AUC-PD {d['runs'][m][view]['AUC_PD_ap']:.3f})",
        )
    base = labels[keep].mean()
    ax.axhline(base, color=INK2, lw=1, ls="--")
    ax.text(0.02, base + 0.015, f"chance ({base:.3f})", ha="left", color=INK2, fontsize=8)
    ax.set_title(
        f"{VIEW_NAMES[view]}\npaper CNN AUC-PD {PAPER_CNN[view][2][0]:.3f} ± "
        f"{PAPER_CNN[view][2][1]:.3f}",
        fontsize=10,
        color=INK,
    )
    ax.set_xlabel("Recall (share of tornadoes caught)", color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5, frameon=False, labelcolor=INK)
axes[0].set_ylabel("Precision (share of alarms that are tornadoes)", color=INK)
fig.suptitle("t7 precision-recall curves on the test set, by seed", color=INK, fontsize=13)
fig.tight_layout()
fig.savefig(out + "_pr.png")

if epoch_files:
    curves = {}
    for f in epoch_files:
        seed = int(re.search(r"seed(\d+)", f).group(1))
        curves[seed] = [
            r for r in json.load(open(f))["rows"] if r["set"] == "test" and r["year"] == "all"
        ]
    rows = [("AUC_PD_ap", 2, "AUC-PD"), ("AUC", 1, "AUC")]
    fig = Figure(figsize=(13, 8), dpi=150, facecolor="white")
    axes = fig.subplots(len(rows), len(VIEWS), sharex=True)
    for r, (key, pi, label) in enumerate(rows):
        for c, view in enumerate(VIEWS):
            ax = axes[r, c]
            style(ax)
            pm, ps = PAPER_CNN[view][pi]
            ax.axhspan(pm - ps, pm + ps, color=ORANGE, alpha=0.18, lw=0)
            ax.axhline(pm, color=ORANGE, lw=1.5, ls="--", label="paper CNN (mean ± std)")
            for i, seed in enumerate(sorted(curves)):
                pts = sorted((x["epoch"], x[key]) for x in curves[seed] if x["view"] == view)
                e, v = zip(*pts)
                ax.plot(e, v, color=SEED_COLORS[i], lw=2, marker="o", ms=4, label=f"seed {seed}")
            lo = min(
                x[key]
                for cs in curves.values()
                for x in cs
                if x["view"] == view and x["epoch"] >= 3
            )
            ax.set_ylim(min(lo, pm - ps) - 0.02, None)
            ax.set_xticks(range(1, 11))
            if r == 0:
                ax.set_title(VIEW_NAMES[view], fontsize=11, color=INK, weight="bold")
            if r == len(rows) - 1:
                ax.set_xlabel("Epoch", color=INK)
            if c == 0:
                ax.set_ylabel(f"Test {label}", color=INK)
    axes[0, 0].legend(fontsize=8, frameon=False, labelcolor=INK, loc="lower right")
    fig.suptitle(
        "t7 test score by epoch, by seed (epochs 1-2 below the axis are cut off)",
        color=INK,
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out + "_epochs.png")
    print("wrote", out + "_epochs.png")
print("wrote", out + "_metrics.png", out + "_pr.png")
