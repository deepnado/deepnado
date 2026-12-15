"""
Figures and statistics for the temporal model's paper (scripts/temporal_paper.py builds the PDF).

Reads only saved outputs: compare_tornet.py's scores for the baseline and temporal seed groups,
frame_ablation.py's scores, seed_curves.py's CSVs, the TorNet catalog (EF ratings) and the per-frame
labels of the tornadic test files. No GPU, no MLflow.

    python scripts/paper_figures.py -d /opt/tornet_data -o logs/paper

Writes <out>/fig_*.png and <out>/stats.json.
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from scipy import stats as sps  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from compare_tornet import CATEGORY, PAPER_CNN, VIEWS, scores  # noqa: E402

from deepnado.common.constants import ALL_VARIABLES  # noqa: E402
from deepnado.data.dataset import TornadoDataset  # noqa: E402
from deepnado.data.utils import query_catalog  # noqa: E402
from deepnado.plotting.legacy import get_cmap  # noqa: E402

# Colors (validated categorical slots 1-2 of the dataviz reference palette; the published
# reference is a neutral ink, not a series hue).
C_PAPER, C_BASE, C_TEMP = "#555555", "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
METRICS = [("ACC_max", "ACC"), ("AUC", "AUC"), ("AUC_PD_ap", "AUC-PD"), ("CSI_max", "CSI")]
VIEW_TITLE = {
    "NC": "(NC) All nulls vs. confirmed",
    "RC": "(RC) Random vs. confirmed",
    "WC": "(WC) Warnings vs. confirmed",
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)


def load_group(prefix, group):
    js = json.load(open(prefix + ".json"))
    npz = np.load(prefix + ".npz")
    members = js["groups"][group]
    return {
        "runs": [js["runs"][m] for m in members],
        "probs": [npz[m] for m in members],
        "labels": npz["labels"],
        "category": npz["category"],
        "paths": [js["paths"][m] for m in members],
    }


def seed_of(path):
    return int(path.split("_seed")[1].split("/")[0])


def ms(xs):
    xs = np.asarray(xs, float)
    return float(xs.mean()), float(xs.std(ddof=1))


def welch(m1, s1, m2, s2, n1=5, n2=5):
    return float(sps.ttest_ind_from_stats(m1, s1, n1, m2, s2, n2, equal_var=False).pvalue)


# ----------------------------------------------------------------------------- statistics
def table_stats(base, temp):
    """Mean, std and Welch p-values per view and metric: paper CNN, baseline, temporal."""
    out = {}
    for view in VIEWS:
        for i, (key, label) in enumerate(METRICS):
            pm_, ps_ = PAPER_CNN[view][i]
            bm, bs = ms([r[view][key] for r in base["runs"]])
            tm, ts = ms([r[view][key] for r in temp["runs"]])
            out[f"{view}/{label}"] = {
                "paper": [pm_, ps_],
                "baseline": [bm, bs],
                "temporal": [tm, ts],
                "p_baseline_vs_paper": welch(bm, bs, pm_, ps_),
                "p_temporal_vs_paper": welch(tm, ts, pm_, ps_),
                "p_temporal_vs_baseline": welch(tm, ts, bm, bs),
            }
    return out


def frame_patterns(data_root, catalog, file_list):
    """Per-frame label pattern (e.g. '0011') of every tornadic test sample, keyed by index."""
    pats = {}
    for i, f in enumerate(file_list):
        if not os.path.basename(f).startswith("TOR"):
            continue
        with netCDF4.Dataset(f) as nc:
            lab = np.asarray(nc.variables["frame_labels"][:]).astype(int).ravel()
        pats[i] = "".join(str(v) for v in lab[-4:])
    return pats


def detection_breakdown(group, ef, pattern):
    """POD by EF and by onset pattern, and false-alarm rate by null category, at each seed's own
    max-CSI threshold (all-nulls view). Mean and std over seeds."""
    y, cat = group["labels"], group["category"]
    rows = {}
    ongoing = np.array([pattern.get(i) == "1111" for i in range(len(y))])
    onset = np.array([pattern.get(i, "1111") != "1111" for i in range(len(y))]) & (y == 1)
    sets = {f"EF{k}": (y == 1) & (ef == k) for k in range(5)}
    sets["EF0-1"] = (y == 1) & (ef <= 1)
    sets["EF2+"] = (y == 1) & (ef >= 2)
    sets["ongoing (1111)"] = ongoing & (y == 1)
    sets["onset in window"] = onset
    sets["all tornadoes"] = y == 1
    nulls = {"warnings": cat == CATEGORY["WRN"], "random": cat == CATEGORY["NUL"]}
    for name, mask in sets.items():
        vals = [
            float((p[mask] >= r["NC"]["CSI_threshold"]).mean())
            for p, r in zip(group["probs"], group["runs"])
        ]
        rows[f"POD {name}"] = [*ms(vals), int(mask.sum())]
    for name, mask in nulls.items():
        vals = [
            float((p[mask] >= r["NC"]["CSI_threshold"]).mean())
            for p, r in zip(group["probs"], group["runs"])
        ]
        rows[f"FAR {name}"] = [*ms(vals), int(mask.sum())]
    return rows


def subset_auc_pd(group, mask_pos, view="NC"):
    """AUC-PD with only the positives in mask_pos (and every null of the view), per seed."""
    y, cat = group["labels"], group["category"]
    drop = VIEWS[view]
    keep = (y == 0) & (np.ones_like(y, bool) if drop is None else cat != drop) | mask_pos
    return ms([scores(p[keep], y[keep])["AUC_PD_ap"] for p in group["probs"]])


# ----------------------------------------------------------------------------- figures
def fig_metric_grid(tab, out):
    fig, axes = plt.subplots(3, 4, figsize=(7.0, 4.3), sharey=True)
    models = [
        ("paper", "TorNet CNN", C_PAPER, "s"),
        ("baseline", "Baseline (ours)", C_BASE, "o"),
        ("temporal", "Temporal (ours)", C_TEMP, "D"),
    ]
    for r, view in enumerate(VIEWS):
        for c, (_, label) in enumerate(METRICS):
            ax = axes[r, c]
            d = tab[f"{view}/{label}"]
            for k, (key, name, color, marker) in enumerate(models):
                m, s = d[key]
                ax.errorbar(
                    m,
                    2 - k,
                    xerr=s,
                    fmt=marker,
                    color=color,
                    ms=4.5,
                    capsize=2,
                    elinewidth=1.0,
                    mec="white",
                    mew=0.5,
                )
            lo = min(d[k][0] - d[k][1] for k, *_ in models)
            hi = max(d[k][0] + d[k][1] for k, *_ in models)
            pad = (hi - lo) * 0.35 + 1e-4
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(-0.7, 2.7)
            ax.set_yticks([2, 1, 0])
            ax.set_yticklabels([m[1] for m in models])
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="x", labelsize=6)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            p = d["p_temporal_vs_paper"]
            ax.text(
                0.98,
                0.04,
                f"p = {p:.2g}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6,
                color=INK2,
            )
            if r == 0:
                ax.set_title(label)
            if c == 0:
                ax.set_ylabel(view, rotation=0, labelpad=12, fontweight="bold", va="center")
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    fig.savefig(out)
    plt.close(fig)


def curves(p, y):
    order = np.argsort(-p, kind="stable")
    ys = y[order]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    pos, neg = ys.sum(), len(ys) - ys.sum()
    return fp / neg, tp / pos, tp / np.maximum(tp + fp, 1)


def fig_roc_pd(base, temp, out):
    y = base["labels"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.1))
    sr_g, pod_g = np.meshgrid(np.linspace(0.001, 1, 300), np.linspace(0.001, 1, 300))
    csi = 1 / (1 / sr_g + 1 / pod_g - 1)
    cf = a2.contourf(sr_g, pod_g, csi, levels=np.arange(0, 1.01, 0.1), cmap="Blues", alpha=0.45)
    cb = fig.colorbar(cf, ax=a2, fraction=0.05, pad=0.02)
    cb.set_label("Critical success index (CSI)")
    cb.outline.set_visible(False)
    for g, color, name in [(base, C_BASE, "Baseline (ours)"), (temp, C_TEMP, "Temporal (ours)")]:
        for i, (p, r) in enumerate(zip(g["probs"], g["runs"])):
            fpr, tpr, sr = curves(p, y)
            lab = f"{name}, 5 seeds" if i == 0 else None
            a1.plot(fpr, tpr, color=color, lw=0.8, alpha=0.85, label=lab)
            keep = tpr >= 0.01  # drop the noisy start, a handful of top-ranked samples
            a2.plot(sr[keep], tpr[keep], color=color, lw=0.8, alpha=0.85, label=lab)
            t = r["NC"]["CSI_threshold"]
            k = min(int((p >= t).sum()) - 1, len(sr) - 1)
            a2.plot(sr[k], tpr[k], "o", color=color, ms=3.5, mec="white", mew=0.5)
            a1.plot(fpr[k], tpr[k], "o", color=color, ms=3.5, mec="white", mew=0.5)
    a1.plot([0, 1], [0, 1], ls="--", color=INK2, lw=0.7, label="No skill")
    a1.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="ROC curve",
    )
    a1.legend(loc="lower right", frameon=False)
    inset = a1.inset_axes([0.5, 0.36, 0.46, 0.32])
    inset.set_facecolor("white")
    inset.set_zorder(5)
    for g, color in [(base, C_BASE), (temp, C_TEMP)]:
        for p in g["probs"]:
            fpr, tpr, _ = curves(p, y)
            inset.plot(fpr, tpr, color=color, lw=0.7)
    inset.set(xlim=(0, 0.1), ylim=(0.3, 0.7))
    inset.set_xticks([0, 0.05, 0.1])
    inset.set_yticks([0.3, 0.5, 0.7])
    inset.tick_params(labelsize=5.5)
    inset.set_title("FPR ≤ 0.1", fontsize=6, pad=2)
    inset.grid(True)
    a2.axvline(y.mean(), ls="--", color=INK2, lw=0.7)
    a2.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Success ratio (precision)",
        ylabel="Probability of detection",
        title="Performance diagram",
    )
    a2.grid(False)
    a2.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="none")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out)
    plt.close(fig)


def fig_seed_curves(t6_csv, t7_csv, out):
    t6, t7 = pd.read_csv(t6_csv), pd.read_csv(t7_csv)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharex=True)
    for df, color, name in [
        (t6, C_BASE, "Default init. (t6)"),
        (t7, C_TEMP, "Identity init. (t7)"),
    ]:
        for i, (_, d) in enumerate(df.groupby("seed")):
            lab = name if i == 0 else None
            axes[0].plot(d.epoch, d.test_AUCPR, color=color, lw=0.9, marker="o", ms=2, label=lab)
            axes[1].plot(d.epoch, d.val_AUCPR, color=color, lw=0.9, marker="o", ms=2, label=lab)
            axes[2].plot(d.epoch, d.train_val_gap, color=color, lw=0.9, marker="o", ms=2, label=lab)
    pm_, ps_ = PAPER_CNN["NC"][2]
    axes[0].axhspan(pm_ - ps_, pm_ + ps_, color=C_PAPER, alpha=0.15, lw=0)
    axes[0].axhline(pm_, color=C_PAPER, lw=0.8, ls="--")
    axes[0].text(1.1, pm_ + 0.012, "TorNet CNN", color=INK2, fontsize=6.5)
    axes[2].axhline(0.05, color=INK2, lw=0.8, ls="--")
    axes[2].text(1.1, 0.055, "gap limit", color=INK2, fontsize=6.5)
    axes[0].set(title="Test AUC-PD (NC)", xlabel="Epoch", ylim=(0, 0.62))
    axes[1].set(title="Validation AUC-PD", xlabel="Epoch", ylim=(0, 0.68))
    axes[2].set(title="Train − validation gap", xlabel="Epoch")
    axes[0].set_xticks(range(1, 11))
    axes[1].legend(loc="lower right", frameon=False)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out)
    plt.close(fig)


def fig_breakdown(bb, tb, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [3, 2]})
    groups = ["EF0", "EF1", "EF2", "EF3", "EF4", "onset in window", "ongoing (1111)"]
    labels = ["EF0", "EF1", "EF2", "EF3", "EF4", "Onset in\nwindow", "On ground,\nall 4 frames"]
    x = np.arange(len(groups))
    w = 0.36
    for off, d, color, name in [
        (-w / 2, bb, C_BASE, "Baseline (ours)"),
        (w / 2, tb, C_TEMP, "Temporal (ours)"),
    ]:
        m = [d[f"POD {g}"][0] for g in groups]
        s = [d[f"POD {g}"][1] for g in groups]
        a1.bar(
            x + off,
            m,
            w * 0.92,
            yerr=s,
            color=color,
            label=name,
            capsize=1.5,
            error_kw={"elinewidth": 0.7, "ecolor": INK},
        )
    a1.set_xticks(x)
    a1.set_xticklabels(
        [f"{lab}\nn = {bb[f'POD {g}'][2]}" for lab, g in zip(labels, groups)], fontsize=6
    )
    a1.axvline(4.5, color=INK2, lw=0.6)
    a1.set(
        ylabel="Probability of detection", ylim=(0, 1), title="Detection at the max-CSI threshold"
    )
    a1.grid(axis="x", visible=False)
    a1.legend(loc="upper left", frameon=False)
    nulls = ["warnings", "random"]
    x2 = np.arange(2)
    for off, d, color in [(-w / 2, bb, C_BASE), (w / 2, tb, C_TEMP)]:
        a2.bar(
            x2 + off,
            [d[f"FAR {g}"][0] for g in nulls],
            w * 0.92,
            yerr=[d[f"FAR {g}"][1] for g in nulls],
            color=color,
            capsize=1.5,
            error_kw={"elinewidth": 0.7, "ecolor": INK},
        )
    a2.set_xticks(x2)
    a2.set_xticklabels(
        [f"Warning nulls\nn = {bb['FAR warnings'][2]}", f"Random nulls\nn = {bb['FAR random'][2]}"],
        fontsize=6.5,
    )
    a2.set(ylabel="Fraction flagged tornadic", title="False alarms at the same threshold")
    a2.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out)
    plt.close(fig)


def fig_reliability(base, temp, out, clim_train):
    y = base["labels"]
    bins = np.linspace(0, 1, 11)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    clim = y.mean()  # observed tornado rate of the test set: the reference lines
    for ax, g, color, name in [
        (axes[0], base, C_BASE, "Baseline (ours)"),
        (axes[1], temp, C_TEMP, "Temporal (ours)"),
    ]:
        bss = []
        for p in g["probs"]:
            idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
            centers, freq = [], []
            for b in range(10):
                m = idx == b
                if m.sum() >= 20:
                    centers.append(p[m].mean())
                    freq.append(y[m].mean())
            ax.plot(centers, freq, color=color, lw=0.9, marker="o", ms=2.5)
            bs = np.mean((p - y) ** 2)
            bss.append(1 - bs / np.mean((clim_train - y) ** 2))  # the paper's BSS_climo
        xs = np.linspace(0, 1, 2001)
        ax.fill_between(xs, (xs + clim) / 2, np.where(xs < clim, 0, 1), color=GRID, alpha=0.6, lw=0)
        ax.fill_between(xs, (xs + clim) / 2, np.where(xs < clim, 1, 0), color="white", lw=0)
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.7)
        ax.axhline(clim, color=INK2, lw=0.6, ls=":")
        ax.axvline(clim, color=INK2, lw=0.6, ls=":")
        m, s = ms(bss)
        ax.set_title(f"{name}: BSS = {m:.3f} ± {s:.3f}")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Tornado likelihood")
        g["bss"] = (m, s)
        ins = ax.inset_axes([0.08, 0.62, 0.33, 0.3])
        ins.hist(np.concatenate(g["probs"]), bins=20, range=(0, 1), color=color, log=True)
        ins.set_title("Pred. counts", fontsize=5.5)
        ins.tick_params(labelsize=5)
        ins.grid(False)
    axes[0].set_ylabel("Observed frequency in TorNet")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out)
    plt.close(fig)


def box(ax, x, y, w, h, text, fc, ec=INK2, fs=6.3, bold=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fc, ec=ec, lw=0.7
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=INK,
        fontweight="bold" if bold else "normal",
        linespacing=1.15,
    )


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=7,
            color=INK2,
            lw=0.7,
            shrinkA=0,
            shrinkB=0,
        )
    )


def fig_architecture(out):
    fig, ax = plt.subplots(figsize=(7.0, 2.95))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.3, 4.6)
    ax.axis("off")
    blue, orange, gray = "#d6e6f9", "#fde0d0", "#f2f2f2"
    # (a) baseline
    ax.text(
        0.0,
        4.45,
        "(a) Single-frame CNN (TorNet reference, reimplemented)",
        fontsize=7.5,
        fontweight="bold",
        va="center",
    )
    y0, h = 3.35, 0.8
    xs = [0.0, 1.35, 2.75, 4.15, 5.55, 6.95, 8.35]
    texts = [
        "Latest frame\n14 channels\n14×120×240",
        "Block 1\n2 CoordConv\n48×60×120",
        "Block 2\n2 CoordConv\n96×30×60",
        "Block 3\n3 CoordConv\n192×15×30",
        "Block 4\n3 CoordConv\n384×8×15",
        "1×1 head\nlikelihood\n1×8×15",
        "Global max\n→ P(tornado)",
    ]
    for k, (x, t) in enumerate(zip(xs, texts)):
        box(ax, x, y0, 1.2, h, t, gray if k in (0, 6) else blue)
        if k:
            arrow(ax, xs[k - 1] + 1.2, y0 + h / 2, x, y0 + h / 2)
    # (b) temporal
    ax.text(
        0.0,
        2.85,
        "(b) Space–time attention model (this work)",
        fontsize=7.5,
        fontweight="bold",
        va="center",
    )
    fr = ["t − 15 min", "t − 10 min", "t − 5 min", "t (latest)"]
    for k, t in enumerate(fr):
        yy = 2.15 - k * 0.5
        box(ax, 0.0, yy, 1.2, 0.4, f"Frame {k + 1}\n{t}", gray, fs=5.8)
        box(ax, 1.45, yy, 1.5, 0.4, "Blocks 1–3 (shared)\n192×15×30", blue, fs=5.8)
        arrow(ax, 1.2, yy + 0.2, 1.45, yy + 0.2)
        arrow(ax, 2.95, yy + 0.2, 3.25, 1.4)
    box(
        ax,
        3.25,
        0.75,
        1.55,
        1.3,
        "Tokens\n4 × 450 = 1,800\nwidth 192\n+ learned time\nembedding",
        orange,
    )
    arrow(ax, 4.8, 1.4, 5.05, 1.4)
    box(
        ax,
        5.05,
        0.75,
        1.65,
        1.3,
        "Transformer encoder\n2 pre-norm layers\n4 heads, full\nspace–time attention\n"
        "(identity at init.)",
        orange,
    )
    arrow(ax, 6.7, 1.4, 6.95, 1.4)
    box(ax, 6.95, 0.75, 1.2, 1.3, "Latest-frame\ntokens\n→ 192×15×30", orange)
    arrow(ax, 8.15, 1.4, 8.35, 1.4)
    box(ax, 8.35, 0.75, 1.2, 1.3, "Block 4\n+ 1×1 head\n+ global max\n→ P(tornado)", blue)
    ax.annotate(
        "",
        xy=(6.95, 0.6),
        xytext=(3.25, 0.6),
        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, ls="--"),
    )
    ax.text(
        5.1,
        0.42,
        "residual path: at initialization the latest frame's block-3 features pass "
        "through unchanged",
        ha="center",
        fontsize=5.8,
        color=INK2,
        style="italic",
    )
    fig.savefig(out)
    plt.close(fig)


def fig_radar(data_root, file, p_base, p_temp, out):
    d = TornadoDataset([file], variables=ALL_VARIABLES, n_frames=4)[0]
    az0, az1 = np.deg2rad(float(d["az_lower"][0])), np.deg2rad(float(d["az_upper"][0]))
    r0, r1 = float(d["rng_lower"][0]) / 1e3, float(d["rng_upper"][0]) / 1e3
    T, R = np.meshgrid(np.linspace(az0, az1, 120), np.linspace(r0, r1, 240), indexing="ij")
    fig = plt.figure(figsize=(7.0, 3.3))
    fig.subplots_adjust(left=0.04, right=0.91, wspace=0.05, hspace=0.25)
    labels = d["label"].astype(int)
    for row, var in enumerate(["DBZ", "VEL"]):
        cmap, norm = get_cmap(var)
        for t in range(4):
            ax = fig.add_subplot(2, 4, row * 4 + t + 1, polar=True)
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.set_rorigin(-r0)
            ax.set_thetalim([az0, az1])
            ax.grid(False)
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            im = ax.pcolormesh(
                T,
                R - r0,
                np.float64(d[var][t, :, :, 0]),
                shading="nearest",
                cmap=cmap,
                norm=norm,
                rasterized=True,
            )
            if row == 0:
                when = "latest" if t == 3 else f"−{5 * (3 - t)} min"
                ax.set_title(f"Frame {t + 1} ({when})\nframe label {labels[t]}", fontsize=7)
            if t == 3:
                pos = ax.get_position()
                cax = fig.add_axes([0.93, pos.y0 + pos.height * 0.15, 0.012, pos.height * 0.7])
                cb = fig.colorbar(im, cax=cax)
                cb.set_label("dBZ" if var == "DBZ" else "m s$^{-1}$", fontsize=6.5)
                cb.ax.tick_params(labelsize=5.5)
            if t == 0:
                ax.text(
                    -0.18,
                    0.5,
                    "Reflectivity" if var == "DBZ" else "Radial velocity",
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    fontsize=7,
                )
    fig.suptitle(
        f"EF{int(d['ef_number'][0])} tornado, {os.path.basename(file)[:-3]}.  "
        f"Baseline p = {p_base:.2f};  temporal p = {p_temp:.2f}",
        fontsize=7,
        y=0.02,
        color=INK2,
    )
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("-d", "--data-root", required=True)
    ap.add_argument("-o", "--out", default="logs/paper")
    ap.add_argument("--compare", default="logs/compare")
    ap.add_argument("--seed-curves", default="logs/seed_curves")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    o = lambda name: os.path.join(args.out, name)  # noqa: E731

    base = load_group(os.path.join(args.compare, "v4_seeds"), "v4")
    temp = load_group(os.path.join(args.compare, "t7_seeds"), "t7_seeds")
    t6 = load_group(os.path.join(args.compare, "t6_seeds"), "t6_seeds")
    if not (base["labels"] == temp["labels"]).all():
        raise SystemExit("baseline and temporal scores are not in the same sample order")

    # The compare outputs are in query_catalog's order (test, 2013-2022, random_state 1234).
    cat = pd.read_csv(
        os.path.join(args.data_root, "catalog.csv"), parse_dates=["start_time", "end_time"]
    )
    files = query_catalog(args.data_root, "test", list(range(2013, 2023)), 1234, catalog=cat)
    rel = [os.path.relpath(f, args.data_root) for f in files]
    sub = cat.set_index("filename").loc[rel]
    if not ((sub.category.values == "TOR").astype(int) == base["labels"]).all():
        raise SystemExit("catalog order does not match the saved scores")
    ef = sub.ef_number.values.astype(int)
    pattern = frame_patterns(args.data_root, cat, files)

    stats = {"table": table_stats(base, temp)}
    stats["seeds"] = {
        "baseline": [seed_of(p) for p in base["paths"]],
        "temporal": [seed_of(p) for p in temp["paths"]],
    }
    stats["per_seed"] = {
        "baseline": [{v: r[v] for v in VIEWS} for r in base["runs"]],
        "temporal": [{v: r[v] for v in VIEWS} for r in temp["runs"]],
        "t6": [{v: r[v] for v in VIEWS} for r in t6["runs"]],
    }
    stats["t6_nc_auc_pd"] = ms([r["NC"]["AUC_PD_ap"] for r in t6["runs"]])
    bb, tb = detection_breakdown(base, ef, pattern), detection_breakdown(temp, ef, pattern)
    stats["breakdown"] = {"baseline": bb, "temporal": tb}
    pats = pd.Series(list(pattern.values())).value_counts().to_dict()
    stats["frame_patterns"] = pats
    y = base["labels"]
    onset = np.array([pattern.get(i, "1111") != "1111" for i in range(len(y))]) & (y == 1)
    ongoing = (y == 1) & ~onset
    stats["auc_pd_subsets"] = {
        name: {"baseline": subset_auc_pd(base, m), "temporal": subset_auc_pd(temp, m)}
        for name, m in [
            ("onset", onset),
            ("ongoing", ongoing),
            ("EF0-1", (y == 1) & (ef <= 1)),
            ("EF2+", (y == 1) & (ef >= 2)),
        ]
    }
    for k, v in stats["auc_pd_subsets"].items():
        v["p"] = welch(*v["temporal"], *v["baseline"])

    abl_path = os.path.join(args.compare, "t7_frame_ablation")
    if os.path.exists(abl_path + ".json"):
        abl = json.load(open(abl_path + ".json"))
        npz = np.load(abl_path + ".npz")
        names = abl["groups"]["t7"]
        res = {}
        for view in VIEWS:
            for key, label in METRICS:
                full = [abl["runs"][n]["full"][view][key] for n in names]
                stat = [abl["runs"][n]["static"][view][key] for n in names]
                res[f"{view}/{label}"] = {
                    "full": ms(full),
                    "static": ms(stat),
                    "drop": ms(np.subtract(full, stat)),
                }
        # The full pass must reproduce compare_tornet's scores of the same checkpoints.
        repro = max(float(np.abs(npz[f"{n}|full"] - p).max()) for n, p in zip(names, temp["probs"]))
        res["max_abs_diff_vs_compare"] = repro
        st = {
            "probs": [npz[f"{n}|static"] for n in names],
            "runs": [abl["runs"][n]["static"] for n in names],
            "labels": y,
            "category": base["category"],
        }
        res["auc_pd_subsets_static"] = {
            "onset": subset_auc_pd(st, onset),
            "ongoing": subset_auc_pd(st, ongoing),
        }
        stats["ablation"] = res

    # Illustrative sample: a tornado that begins inside the 15-minute window, which every temporal
    # seed detects at its own threshold and no baseline seed does; the strongest such case.
    tb_thr = [r["NC"]["CSI_threshold"] for r in temp["runs"]]
    bb_thr = [r["NC"]["CSI_threshold"] for r in base["runs"]]
    t_hit = np.all([p >= t for p, t in zip(temp["probs"], tb_thr)], axis=0)
    b_miss = np.all([p < t for p, t in zip(base["probs"], bb_thr)], axis=0)
    cand = np.where(onset & t_hit & b_miss & (ef >= 1))[0]
    pt = np.mean(temp["probs"], axis=0)
    pb = np.mean(base["probs"], axis=0)
    stats["onset_hits_only_temporal"] = int((onset & t_hit & b_miss).sum())
    stats["onset_hits_only_baseline"] = int(
        (
            onset
            & np.all([p >= t for p, t in zip(base["probs"], bb_thr)], axis=0)
            & np.all([p < t for p, t in zip(temp["probs"], tb_thr)], axis=0)
        ).sum()
    )
    if len(cand):
        i = cand[np.argmax(ef[cand] * 10 + pt[cand] - pb[cand])]
        stats["example"] = {
            "file": rel[i],
            "ef": int(ef[i]),
            "pattern": pattern[i],
            "p_baseline": float(pb[i]),
            "p_temporal": float(pt[i]),
        }
        fig_radar(args.data_root, files[i], pb[i], pt[i], o("fig_radar.png"))

    fig_architecture(o("fig_architecture.png"))
    fig_metric_grid(stats["table"], o("fig_metrics.png"))
    fig_roc_pd(base, temp, o("fig_roc_pd.png"))
    fig_seed_curves(
        os.path.join(args.seed_curves, "t6.csv"),
        os.path.join(args.seed_curves, "t7.csv"),
        o("fig_seed_curves.png"),
    )
    fig_breakdown(bb, tb, o("fig_breakdown.png"))
    clim_train = float((cat[cat.type == "train"].category == "TOR").mean())
    stats["climatology_train"] = clim_train
    fig_reliability(base, temp, o("fig_reliability.png"), clim_train)
    stats["bss"] = {"baseline": base["bss"], "temporal": temp["bss"]}
    with open(o("stats.json"), "w") as f:
        json.dump(stats, f, indent=2, default=float)
    print(
        json.dumps(
            {k: v for k, v in stats.items() if k not in ("table", "per_seed")},
            indent=1,
            default=float,
        )
    )


if __name__ == "__main__":
    main()
