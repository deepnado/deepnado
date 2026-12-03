"""
Build the PDF report for a multi-seed baseline: how the config was chosen, each seed's training run,
and the comparison with the TorNet paper's CNN (Table 2), as mean ± std over the seeds.

Inputs are the config, the compare_tornet.py output for the seed group (--out PREFIX, which writes
PREFIX.json and PREFIX.npz), and the MLflow server named in the config (training histories and
tags of each seed's run, found from the run id in its checkpoint path). The PDF is self-contained:
it copies the numbers in and never links or cites MLflow runs.

    python scripts/compare_tornet.py -d /opt/tornet_data --cache-dir /home/reedjo/tornet_cache \\
        --out logs/compare/v4_seeds v4='logs/v4_dropout0.1_seed*/*/checkpoints/best-*.ckpt'
    python scripts/baseline_report.py -c config/versions/v4_dropout0.1.json \\
        --compare logs/compare/v4_seeds --group v4 -o docs/baseline/baseline-report.pdf

Needs the `report` extra (reportlab, scipy): pip install -e .[report]
"""

import argparse
import json
import math
import os
import re
import sys
import tempfile
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from scipy import stats  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_tornet import PAPER_CNN, VIEWS, scores  # noqa: E402

GAP_LIMIT_DEFAULT = 0.05
VIEW_NAMES = {
    "NC": "All nulls vs. confirmed",
    "RC": "Random nulls vs. confirmed",
    "WC": "Warning nulls vs. confirmed",
}
# (key in compare_tornet results, label, index in PAPER_CNN tuples (ACC, AUC, AUC-PD, CSI))
METRICS = [
    ("AUC", "AUC", 1),
    ("AUC_PD_ap", "AUC-PD", 2),
    ("CSI_max", "CSI", 3),
    ("ACC_max", "ACC", 0),
]
PAPER_N = 5

# Print palette: categorical slots 1-5 for the seeds, a neutral for the paper, text inks.
SEED_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
OURS = "#257de0"
PAPER = "#666666"
INK = "#191919"
INK2 = "#666666"
GRIDC = "#e6e6e6"
LIMIT = "#c62828"

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13)
SMALL = ParagraphStyle(
    "small", parent=BODY, fontSize=8, leading=10.5, textColor=colors.HexColor(INK2)
)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8, leading=10)
H1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=17, leading=21, alignment=0)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, spaceBefore=10)
H3 = ParagraphStyle("h3", parent=ss["Heading3"], fontSize=10.5, spaceBefore=6)
MONO = ParagraphStyle("mono", parent=BODY, fontName="Courier", fontSize=7.5, leading=9)


def P(text, style=BODY):
    return Paragraph(text, style)


def fmt(v, d=3, sign=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def pm(mean, std, d=3):
    return f"{fmt(mean, d)} ± {fmt(std, d)}"


def table(rows, widths, header=True, zebra=True, font=8):
    cell = ParagraphStyle("c", parent=CELL, fontSize=font, leading=font + 2)
    head = ParagraphStyle("head", parent=cell, textColor=colors.white, fontName="Helvetica-Bold")
    pad = 4 if font >= 8 else 2.5
    body = []
    for i, row in enumerate(rows):
        style = head if header and i == 0 else cell
        body.append([c if not isinstance(c, str) else Paragraph(c, style) for c in row])
    t = Table(body, colWidths=[w * inch for w in widths], repeatRows=1 if header else 0)
    st = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#cfd8dc")),
        ("LEFTPADDING", (0, 0), (-1, -1), pad),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263238")))
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f3f6f8")))
    t.setStyle(TableStyle(st))
    return t


# --------------------------------------------------------------------------------------- data


def run_id_from_path(path):
    """logs/<job>/<run id>/checkpoints/<file>.ckpt -> run id."""
    parts = os.path.normpath(path).split(os.sep)
    return parts[parts.index("checkpoints") - 1]


def load_seed_runs(client, compare, group):
    """One dict per member of the compare group: MLflow params, tags, metrics and histories."""
    runs = []
    for member in compare["groups"][group]:
        rid = run_id_from_path(compare["paths"][member])
        r = client.get_run(rid)

        def hist(key):
            h = sorted(client.get_metric_history(rid, key), key=lambda m: m.step)
            return [m.value for m in h]

        runs.append(
            {
                "member": member,
                "run_id": rid,
                "name": r.info.run_name,
                "seed": int(r.data.params.get("seed", -1)),
                "params": r.data.params,
                "tags": r.data.tags,
                "metrics": r.data.metrics,
                "minutes": (
                    (r.info.end_time - r.info.start_time) / 60000 if r.info.end_time else None
                ),
                "val": hist("val_AUCPR"),
                "train": hist("train_AUCPR"),
                "gap": hist("train_val_gap"),
                "compare": compare["runs"][member],
            }
        )
    return sorted(runs, key=lambda x: x["seed"])


def outcome(run, gap_limit):
    planned = int(run["params"].get("epochs", 0))
    if len(run["val"]) < planned:
        return "Stopped early (gap)"
    if run["metrics"].get("best_train_val_gap", 0) > gap_limit:
        return "Over the gap limit"
    if run["tags"].get("stopped_on_gap_epoch") not in (None, "none", "None"):
        # The stop rule fired on the final epoch: the schedule still ran to the end, but the
        # last epochs were over the limit, so an earlier epoch was chosen.
        return LATE_GAP
    return "Completed within the gap"


LATE_GAP = "Completed; last epochs over the gap"


def seed_list(rs):
    seeds = [str(r["seed"]) for r in rs]
    if len(seeds) == 1:
        return f"seed {seeds[0]}"
    return f"seeds {', '.join(seeds[:-1])} and {seeds[-1]}"


def versions_table(path):
    """Rows of config/versions/README.md's first table (the results), keyed by its header."""
    rows, header = [], None
    for line in open(path):
        if not line.startswith("|"):
            if header is not None:
                break
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
        elif not set(cells[0]) <= set("- "):
            rows.append(dict(zip(header, cells)))
    return rows


def md_inline(text):
    """Markdown links and code spans in the versions table -> reportlab markup."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"`([^`]+)`", r"<font face='Courier'>\1</font>", text)


def welch(ours, paper_mean, paper_std):
    """Welch's t-test of our seeds against the paper's mean/std over PAPER_N seeds. -> p-value."""
    x = np.asarray(ours, float)
    n1, n2 = len(x), PAPER_N
    v1, v2 = x.var(ddof=1) / n1, paper_std**2 / n2
    se = math.sqrt(v1 + v2)
    if se == 0:
        return float("nan")
    t = (x.mean() - paper_mean) / se
    dof = (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
    return float(2 * stats.t.sf(abs(t), dof))


def comparison_rows(runs):
    """[(view, label, paper mean, paper std, our values, our mean, our std, p)]."""
    out = []
    for view in VIEWS:
        for key, label, idx in METRICS:
            pmean, pstd = PAPER_CNN[view][idx]
            vals = [r["compare"][view][key] for r in runs]
            out.append(
                (
                    view,
                    label,
                    pmean,
                    pstd,
                    vals,
                    float(np.mean(vals)),
                    float(np.std(vals, ddof=1)),
                    welch(vals, pmean, pstd),
                )
            )
    return out


def verdict(diff, p):
    if math.isnan(p) or p >= 0.05:
        return "No significant difference"
    return "Higher" if diff > 0 else "Lower"


# ------------------------------------------------------------------------------------- charts


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9e9e9e")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)


def chart_curves(runs, gap_limit, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0))
    for i, r in enumerate(runs):
        ep = range(1, len(r["val"]) + 1)
        c = SEED_COLORS[i % len(SEED_COLORS)]
        lbl = f"seed {r['seed']}"
        axes[0].plot(ep, r["val"], color=c, lw=1.6, label=lbl)
        axes[1].plot(range(1, len(r["gap"]) + 1), r["gap"], color=c, lw=1.6, label=lbl)
        best = int(r["tags"].get("best_epoch", len(r["val"])))
        axes[0].plot(best, r["val"][best - 1], "o", ms=4, color=c, mec="white", mew=1)
    axes[0].set_title("Validation AUCPR", fontsize=9.5, color=INK, loc="left")
    axes[1].set_title("Train − validation AUCPR gap", fontsize=9.5, color=INK, loc="left")
    axes[1].axhline(gap_limit, color=LIMIT, lw=1, ls="--")
    axes[1].text(1, gap_limit + 0.004, f"limit {gap_limit:.2f}", color=LIMIT, fontsize=7.5)
    axes[1].axhline(0, color="#9e9e9e", lw=0.6)
    for ax in axes:
        style_axes(ax)
        ax.set_xlabel("epoch", fontsize=8, color=INK2)
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def chart_comparison(rows, path):
    shown = [m for m in METRICS if m[1] != "ACC"]
    fig, axes = plt.subplots(len(VIEWS), len(shown), figsize=(7.5, 6.2))
    for vi, view in enumerate(VIEWS):
        for mi, (_, label, _) in enumerate(shown):
            ax = axes[vi][mi]
            row = next(r for r in rows if r[0] == view and r[1] == label)
            _, _, pmean, pstd, vals, mean, std, _ = row
            ax.errorbar([0], [pmean], yerr=[pstd], fmt="s", color=PAPER, ms=6, capsize=4, lw=1.5)
            jitter = np.linspace(-0.08, 0.08, len(vals))
            ax.plot(1 + jitter, vals, "o", ms=4.5, color=OURS, alpha=0.45, mec="none")
            ax.errorbar([1.28], [mean], yerr=[std], fmt="o", color=OURS, ms=6, capsize=4, lw=1.5)
            ax.set_xlim(-0.5, 1.7)
            ax.set_xticks([0, 1.1])
            ax.set_xticklabels(["TorNet CNN", "deepnado"], fontsize=7.5)
            lo = min(min(vals), pmean - pstd)
            hi = max(max(vals), pmean + pstd)
            pad = max((hi - lo) * 0.35, 0.004)
            ax.set_ylim(lo - pad, hi + pad)
            style_axes(ax)
            ax.grid(axis="x", visible=False)
            if vi == 0:
                ax.set_title(label, fontsize=9.5, color=INK)
            if mi == 0:
                ax.set_ylabel(
                    VIEW_NAMES[view].replace(" vs. confirmed", ""), fontsize=8.5, color=INK
                )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def curve_points(probs, labels):
    order = np.argsort(-probs, kind="stable")
    y = labels[order].astype(np.int64)
    tp, fp = np.cumsum(y).astype(float), np.cumsum(1 - y).astype(float)
    pos, neg = y.sum(), len(y) - y.sum()
    return fp / neg, tp / pos, tp / (tp + fp)  # FPR, POD (recall), success ratio (precision)


def chart_roc_pd(runs, npz, members, path):
    labels = npz["labels"]
    keep = np.ones_like(labels, bool)  # all-nulls view
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5))
    sr_grid, pod_grid = np.meshgrid(np.linspace(0.01, 1, 200), np.linspace(0.01, 1, 200))
    csi = 1 / (1 / sr_grid + 1 / pod_grid - 1)
    cs = axes[1].contour(
        sr_grid, pod_grid, csi, levels=np.arange(0.1, 1.0, 0.1), colors=GRIDC, linewidths=0.8
    )
    axes[1].clabel(cs, fontsize=6.5, fmt="%.1f", colors=INK2)
    for r in runs:
        p = npz[r["member"]][keep]
        fpr, pod, sr = curve_points(p, labels[keep])
        step = max(len(fpr) // 2000, 1)
        axes[0].plot(fpr[::step], pod[::step], color=OURS, lw=1, alpha=0.6)
        axes[1].plot(sr[::step], pod[::step], color=OURS, lw=1, alpha=0.6)
        s = scores(p, labels[keep])
        i = int(np.argmin(np.abs(np.sort(p)[::-1] - s["CSI_threshold"])))
        axes[1].plot(sr[i], pod[i], "o", ms=4, color=OURS, mec="white", mew=1)
    axes[0].plot([0, 1], [0, 1], color="#9e9e9e", lw=0.8, ls="--")
    axes[0].set_xlabel("False positive rate", fontsize=8, color=INK2)
    axes[0].set_ylabel("Probability of detection", fontsize=8, color=INK2)
    axes[0].set_title("ROC curve", fontsize=9.5, color=INK, loc="left")
    axes[1].set_xlabel("Success ratio (1 − false alarm ratio)", fontsize=8, color=INK2)
    axes[1].set_title("Performance diagram (CSI contours)", fontsize=9.5, color=INK, loc="left")
    for ax in axes:
        style_axes(ax)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------- report


def build(args):
    config = json.load(open(args.config))
    gap_limit = config.get("max_train_val_gap", GAP_LIMIT_DEFAULT)
    compare = json.load(open(args.compare + ".json"))
    npz = np.load(args.compare + ".npz")
    if args.group not in compare["groups"]:
        raise SystemExit(
            f"group {args.group!r} not in {args.compare}.json: {list(compare['groups'])}"
        )
    client = mlflow.MlflowClient(config.get("mlflow_tracking_uri"))
    runs = load_seed_runs(client, compare, args.group)
    rows = comparison_rows(runs)
    versions = versions_table(args.versions)
    job = config["job_name"]
    n = len(runs)
    tmp = tempfile.mkdtemp()
    figs = {k: os.path.join(tmp, f"{k}.png") for k in ("curves", "compare", "rocpd")}
    chart_curves(runs, gap_limit, figs["curves"])
    chart_comparison(rows, figs["compare"])
    chart_roc_pd(runs, npz, compare["groups"][args.group], figs["rocpd"])

    done = [r for r in runs if outcome(r, gap_limit) in ("Completed within the gap", LATE_GAP)]
    late = [r for r in runs if outcome(r, gap_limit) == LATE_GAP]
    nc = {r[1]: r for r in rows if r[0] == "NC"}
    pd_row = nc["AUC-PD"]
    lower = [r for r in rows if r[1] != "ACC" and verdict(r[5] - r[2], r[7]) == "Lower"]
    higher = [r for r in rows if r[1] != "ACC" and verdict(r[5] - r[2], r[7]) == "Higher"]
    tuning = next((v for v in versions if job in v.get(next(iter(v)), "")), None)

    doc = SimpleDocTemplate(
        args.output,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="deepnado single-frame baseline",
        author="deepnado",
    )
    s = []
    s.append(P("deepnado single-frame baseline: comparison with the TorNet CNN", H1))
    s.append(
        P(
            f"Config <font face='Courier'>{os.path.basename(args.config)}</font>, {n} seeds "
            f"({', '.join(str(r['seed']) for r in runs)}). Generated "
            f"{datetime.now():%Y-%m-%d %H:%M}.",
            SMALL,
        )
    )
    s.append(Spacer(1, 8))

    # Summary
    s.append(P("Summary", H2))
    s.append(
        P(
            "deepnado reimplements the TorNet paper's CNN (Veillette et al. 2025) in PyTorch "
            "Lightning. Before the model is extended to use several radar frames (temporal "
            "input), this report establishes that the single-frame model, built and trained our "
            "way, is <b>comparable</b> to the published CNN under the paper's own evaluation "
            f"protocol: {n} random seeds, the full TorNet test split, and the paper's three test "
            "views and four metrics."
        )
    )
    s.append(Spacer(1, 4))
    summary = [
        f"<b>{len(done)} of {n} seeds</b> trained all {config['epochs']} epochs with the "
        f"train − validation AUCPR gap within {gap_limit:.2f} at the chosen checkpoint."
        + (
            f" In {len(late)} of them ({seed_list(late)}) the gap "
            f"went over the limit in the final epochs, so an earlier epoch was chosen."
            if late
            else ""
        ),
        f"Headline metric, AUC-PD on all nulls: <b>{pm(pd_row[5], pd_row[6])}</b> against the "
        f"paper's {pm(pd_row[2], pd_row[3])} (difference {fmt(pd_row[5] - pd_row[2], 3, True)}, "
        f"Welch's t-test p = {fmt(pd_row[7], 2)}).",
        f"AUC on all nulls: {pm(nc['AUC'][5], nc['AUC'][6])} against "
        f"{pm(nc['AUC'][2], nc['AUC'][3])}; CSI: {pm(nc['CSI'][5], nc['CSI'][6])} against "
        f"{pm(nc['CSI'][2], nc['CSI'][3])}.",
        f"Across the 3 views × 3 threshold-free and skill metrics (AUC, AUC-PD, CSI), deepnado is "
        f"significantly higher on {len(higher)}, significantly lower on {len(lower)}, and not "
        f"significantly different on {9 - len(higher) - len(lower)} (p &lt; 0.05)."
        + (" Lower: " + ", ".join(f"{r[1]} ({r[0]})" for r in lower) + "." if lower else ""),
    ]
    for line in summary:
        s.append(P("• " + line))
    s.append(Spacer(1, 4))

    # Setup
    s.append(P("Setup", H2))
    s.append(P("Data", H3))
    s.append(
        P(
            "TorNet v1.1: NEXRAD level-II radar chips (6 variables × 2 elevation tilts, 120 "
            "azimuths × 240 range gates) labelled as confirmed tornadoes, tornado warnings without "
            "a tornado, or random null cases. Only the last of each sample's 4 time frames is used. "
            f"Training uses the train split for {config['train_years'][0]}–"
            f"{config['train_years'][-1]}, with {config['val_fraction']:.0%} of storm episodes "
            "(whole episodes, so near-duplicate frames never straddle the split) held out for "
            "validation. Testing uses the whole test split for "
            f"{config['test_years'][0]}–{config['test_years'][-1]} "
            f"({runs[0]['compare']['NC']['n']:,} samples, "
            f"{runs[0]['compare']['NC']['pos_rate']:.1%} tornadic), which is never used for "
            "training or model selection."
        )
    )
    s.append(P("Model", H3))
    width = config.get("start_filters", 48)
    s.append(
        P(
            "The TorNet CNN: four VGG-style blocks of CoordConv layers (convolutions that also "
            f"see each cell's range from the radar), starting at {width} filters and doubling per "
            "block, a 1×1 convolutional head that outputs a tornado-likelihood map, and a global "
            "max pool that turns the map into one score per sample (about 4.7 million trainable "
            "parameters at 48 filters)."
        )
    )
    s.append(P("Training", H3))
    cfg_rows = [
        ["Setting", "Value", "Setting", "Value"],
        [
            "Epochs",
            str(config["epochs"]),
            "Batch size",
            f"{config['batch_size']} per GPU × 6 GPUs",
        ],
        [
            "Optimizer",
            f"AdamW, LR {config['learning_rate']:g}",
            "LR schedule",
            f"{config.get('warmup_epochs', 0)}-epoch warmup, cosine decay to 0",
        ],
        ["Weight decay", f"{config.get('weight_decay', 0):g}", "Dropout", f"{config['dropout']:g}"],
        [
            "Label smoothing",
            f"{config.get('label_smooth', 0):g}",
            "Augmentation",
            f"random rotation about the radar, ±{config.get('augment_az_shift', 0)} azimuths",
        ],
        [
            "Sample weights",
            f"EF2+ {config['w2']:g}, warnings {config['wW']:g}, others 1",
            "Loss",
            "Cross-entropy on the max-pooled score",
        ],
        [
            "Checkpoint",
            f"best validation AUCPR with gap ≤ {gap_limit:g}",
            "Early stop",
            f"after {config.get('stop_after_gap_epochs', 2)} epochs in a row over the gap limit",
        ],
    ]
    s.append(table(cfg_rows, [1.2, 2.0, 1.1, 2.7]))
    s.append(Spacer(1, 3))
    s.append(
        P(
            "The <b>gap rule</b>: a run counts only if it trains its whole schedule without "
            f"the early stop and its chosen checkpoint's train − validation AUCPR gap is at most "
            f"{gap_limit:g}. It guards against a model that memorizes its training data. Runs "
            "used PyTorch 2.7.1 with distributed data parallel on 6 NVIDIA Pascal GPUs (4 × GTX "
            "1080, 2 × GTX 1070), about 7 minutes per epoch.",
            SMALL,
        )
    )

    # Differences from the paper
    s.append(P("Differences from the TorNet paper", H2))
    diff_rows = [
        ["Aspect", "TorNet paper (CNN)", "deepnado"],
        ["Framework", "Keras", "PyTorch Lightning"],
        ["Data release", "TorNet v1", "TorNet v1.1"],
        ["Width", "48 filters in the first block", f"{width}"],
        [
            "Epochs",
            "9, chosen by 5-fold cross-validation on AUC",
            f"{config['epochs']}, chosen in development runs (below) under the gap rule",
        ],
        [
            "Final training data",
            "Whole train split (retrained after cross-validation)",
            f"Train split minus the {config['val_fraction']:.0%} validation hold-out",
        ],
        [
            "Checkpoint",
            "Model after the last (9th) epoch",
            "Best validation AUCPR among epochs within the gap limit",
        ],
        ["Label smoothing", "10–20%", f"{config.get('label_smooth', 0):.0%}"],
        ["Sample weights", "EF2+ 2.0, warnings 0.5, others 1.0", "Same"],
        [
            "Augmentation",
            "None described",
            f"Random rotation, ±{config.get('augment_az_shift')} azimuths",
        ],
        [
            "Hardware",
            "2 × V100, about 2 h per model",
            f"6 × Pascal GPUs, about {_ms([r['minutes'] for r in runs])[0]:.0f} min per model",
        ],
        [
            "Config selection",
            "5-fold cross-validation on the train split; test set untouched",
            "One-change-at-a-time development runs, compared on validation and test scores",
        ],
        ["Seeds", "5", str(n)],
    ]
    s.append(table(diff_rows, [1.3, 2.75, 2.95]))
    s.append(Spacer(1, 3))
    s.append(
        P(
            "The paper's optimizer, learning rate and dropout rate are not stated in the text, so "
            "they are not compared. Its metrics are reproduced exactly by "
            "<font face='Courier'>scripts/compare_tornet.py</font>: AUC, AUC-PD (area under the "
            "performance diagram, equal to average precision), and the maximum CSI and accuracy "
            "over all thresholds.",
            SMALL,
        )
    )

    # How the config was chosen
    s.append(P("How the config was chosen", H2))
    s.append(
        P(
            "Each development run changed one setting from the one before it, holding the model "
            f"width ({width} filters), epochs ({config['epochs']}) and batch size "
            f"({config['batch_size']}) fixed. All used seed 1234. They were compared on both "
            "validation and test scores, so the chosen config's own seed-1234 test score is "
            "optimistic; the seed runs below are fresh runs, but the config itself was still "
            "picked partly by looking at the test set, which the paper's cross-validation "
            "avoided."
        )
    )
    s.append(Spacer(1, 3))
    vrows = [["Version", "Change", "Chosen epoch, gap", "Test AUCPR", "Result"]]
    for v in versions:
        vrows.append(
            [
                md_inline(v.get("Version", "")),
                md_inline(v.get("Change from the previous version", "")),
                md_inline(v.get("Chosen epoch, gap", "")),
                md_inline(v.get("Test AUCPR", "")),
                md_inline(v.get("Result", "")),
            ]
        )
    s.append(table(vrows, [0.55, 2.7, 0.85, 0.7, 2.2]))
    s.append(Spacer(1, 3))
    s.append(
        P(
            "Lowering dropout raised the test score while the gap widened toward the limit; the "
            "learning rate made no difference. "
            + (f"The chosen config is {md_inline(tuning.get('Version', ''))}." if tuning else ""),
            SMALL,
        )
    )

    # Seed runs
    s.append(PageBreak())
    s.append(P(f"The {n} seed runs", H2))
    s.append(
        P(
            "The seed sets the weight initialization, dropout masks, sample order and "
            "augmentation; everything else is identical. Each run's chosen checkpoint is scored "
            "on the whole test split."
        )
    )
    s.append(Spacer(1, 3))
    srows = [
        [
            "Seed",
            "Epochs",
            "Chosen epoch",
            "Gap",
            "Val AUCPR",
            "Test AUC",
            "Test AUC-PD",
            "Test CSI",
            "Minutes",
            "Outcome",
        ]
    ]
    for r in runs:
        c = r["compare"]["NC"]
        srows.append(
            [
                str(r["seed"]),
                f"{len(r['val'])}/{r['params'].get('epochs')}",
                str(r["tags"].get("best_epoch", "–")),
                fmt(r["metrics"].get("best_train_val_gap"), 3, True),
                fmt(r["metrics"].get("best_val_AUCPR")),
                fmt(c["AUC"]),
                fmt(c["AUC_PD_ap"]),
                fmt(c["CSI_max"]),
                fmt(r["minutes"], 0),
                outcome(r, gap_limit),
            ]
        )
    srows.append(
        [
            "<b>Mean ± std</b>",
            "",
            "",
            pm(*_ms([r["metrics"].get("best_train_val_gap") for r in runs])),
            pm(*_ms([r["metrics"].get("best_val_AUCPR") for r in runs])),
            pm(nc["AUC"][5], nc["AUC"][6]),
            pm(nc["AUC-PD"][5], nc["AUC-PD"][6]),
            pm(nc["CSI"][5], nc["CSI"][6]),
            "",
            "",
        ]
    )
    s.append(table(srows, [0.75, 0.55, 0.6, 0.5, 0.75, 0.75, 0.75, 0.75, 0.55, 1.0]))
    s.append(Spacer(1, 3))
    s.append(
        P("Test scores are for the all-nulls view. Std is the sample standard deviation.", SMALL)
    )
    s.append(Spacer(1, 6))
    s.append(Image(figs["curves"], width=7.0 * inch, height=2.8 * inch))
    s.append(
        P(
            "Figure 1. Validation AUCPR and the train − validation gap by epoch, one line per seed; "
            "dots mark each run's chosen checkpoint. With augmentation and dropout on, training "
            "scores sit below validation early in a run, so the gap starts negative.",
            SMALL,
        )
    )

    # Comparison
    s.append(PageBreak())
    s.append(P("Comparison with the TorNet paper (Table 2, CNN)", H2))
    s.append(
        P(
            "Both columns are mean ± standard deviation over 5 seeds on the TorNet test set. "
            "The p-value is from Welch's t-test (two-sided, unequal variances) on the two sets "
            "of seeds; with 5 seeds a side, only fairly large differences reach p &lt; 0.05, so "
            '"no significant difference" means the two are within each other\'s run-to-run '
            "noise."
        )
    )
    s.append(Spacer(1, 4))
    crows = [["View", "Metric", "TorNet CNN", "deepnado", "Difference", "p", "Verdict"]]
    for view, label, pmean, pstd, _, mean, std, p in rows:
        crows.append(
            [
                VIEW_NAMES[view],
                label,
                pm(pmean, pstd, 4),
                pm(mean, std, 4),
                fmt(mean - pmean, 4, True),
                fmt(p, 2),
                verdict(mean - pmean, p),
            ]
        )
    s.append(table(crows, [1.55, 0.6, 1.05, 1.05, 0.75, 0.45, 1.55]))
    s.append(Spacer(1, 3))
    s.append(
        P(
            "ACC is the best accuracy over thresholds, which the large share of non-tornadic "
            'samples keeps close to the always-"no tornado" rate, so it says little about skill.',
            SMALL,
        )
    )
    s.append(Spacer(1, 6))
    s.append(
        KeepTogether(
            [
                Image(figs["compare"], width=7.0 * inch, height=5.8 * inch),
                P(
                    "Figure 2. TorNet CNN (grey square: mean ± std over its 5 seeds) against "
                    "deepnado (faint dots: each seed; solid dot: mean ± std), per view and metric.",
                    SMALL,
                ),
            ]
        )
    )
    s.append(Spacer(1, 6))
    s.append(
        KeepTogether(
            [
                Image(figs["rocpd"], width=7.0 * inch, height=3.27 * inch),
                P(
                    "Figure 3. ROC curves and performance diagrams on the all-nulls view, one line "
                    "per seed. Dots mark each seed's maximum-CSI threshold.",
                    SMALL,
                ),
            ]
        )
    )

    # Conclusion
    s.append(P("Conclusion and next step", H2))

    def listing(rs):
        return ", ".join(f"{r[1]} ({r[0]})" for r in rs)

    same = 9 - len(higher) - len(lower)
    pd_verdict = verdict(pd_row[5] - pd_row[2], pd_row[7])
    concl = (
        "On the paper's protocol, the single-frame deepnado model is "
        + ("comparable to" if not lower else "close to")
        + " the published TorNet CNN. On the headline metric, AUC-PD on all nulls, it is "
        + (
            "within the run-to-run noise of the paper"
            if pd_verdict not in ("Higher", "Lower")
            else f"significantly {pd_verdict.lower()}"
        )
        + f". Of the 9 AUC, AUC-PD and CSI scores, {same} are not significantly different"
        + (f"; it is significantly higher on {listing(higher)}" if higher else "")
        + (f" and significantly lower on {listing(lower)}" if lower else "")
        + "."
    )
    s.append(P(concl))
    s.append(Spacer(1, 4))
    s.append(
        P(
            "This is the baseline for the next step: feeding the model all 4 radar frames of each "
            "sample, so it can see how rotation develops over time. The TorNet paper used only the "
            "last frame and named more frames as future work. The temporal model will be compared "
            "against this baseline with the same seeds, data split, gap rule and test views."
        )
    )

    # Appendix
    s.append(PageBreak())
    s.append(P("Appendix A. Reproducing these results", H2))
    out_rel = os.path.relpath(args.output)
    cmds = (
        f"for s in {' '.join(str(r['seed']) for r in runs)}; do\n"
        f"    deepnado -v -c {args.config} -s $s\n"
        "done\n"
        "python scripts/compare_tornet.py -d /opt/tornet_data \\\n"
        "    --cache-dir /home/reedjo/tornet_cache --out <prefix> \\\n"
        f"    {args.group}='logs/{job}_seed*/*/checkpoints/best-*.ckpt'\n"
        f"python scripts/baseline_report.py -c {args.config} \\\n"
        f"    --compare <prefix> --group {args.group} -o {out_rel}"
    )
    s.append(Preformatted(cmds, MONO))
    s.append(P("Appendix B. Config", H2))
    s.append(Preformatted(_compact_json(config), MONO))
    s.append(PageBreak())
    s.append(P("Appendix C. Per-epoch training history", H2))
    for r in runs:
        best = int(r["tags"].get("best_epoch", len(r["val"])))
        hdr = ["Epoch"] + [str(i) for i in range(1, len(r["val"]) + 1)]
        gaps = [
            f"<font color='{LIMIT}'>{fmt(g, 3, True)}</font>" if g > gap_limit else fmt(g, 3, True)
            for g in r["gap"]
        ]
        data = [
            hdr,
            ["val AUCPR"] + [fmt(v) for v in r["val"]],
            ["train AUCPR"] + [fmt(v) for v in r["train"]],
            ["gap"] + gaps,
        ]
        w = min(0.5, 6.15 / max(len(hdr) - 1, 1))
        t = table(data, [0.85] + [w] * (len(hdr) - 1), zebra=False, font=7)
        t.setStyle(TableStyle([("BACKGROUND", (best, 1), (best, 3), colors.HexColor("#fff3bf"))]))
        s.append(KeepTogether([P(f"Seed {r['seed']}", H3), t]))
    s.append(Spacer(1, 3))
    s.append(P(f"Highlighted: chosen epoch. Red: gap over {gap_limit:g}.", SMALL))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    doc.build(s)
    print(f"wrote {args.output}")


def _ms(values):
    x = np.asarray([v for v in values if v is not None], float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else float("nan")


def _compact_json(config):
    """The config as JSON, with year lists on one line and no MLflow server settings."""
    config = {k: v for k, v in config.items() if not k.startswith("mlflow_")}
    text = json.dumps(config, indent=4)
    return re.sub(
        r"\[\s+([\d,\s]+?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]", text
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    ap.add_argument("-c", "--config", required=True, help="the baseline's version config")
    ap.add_argument("--compare", required=True, help="compare_tornet.py --out prefix")
    ap.add_argument("--group", required=True, help="the seed group's NAME in the compare output")
    ap.add_argument("--versions", default="config/versions/README.md", help="versions index")
    ap.add_argument("-o", "--output", required=True, help="PDF to write")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
