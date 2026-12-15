"""
Build the PDF report for a multi-seed temporal run: the model, why this config exists, each seed's
training run, and the comparison with the TorNet paper's CNN (Table 2) as mean ± std over the seeds,
with Welch's t-test.

Inputs are the config, the compare_tornet.py output for the seed group, the figures from
paper_plots.py and seed_curves.py, and the MLflow server named in the config (each seed's
tags and metrics, found from the run id in its checkpoint path). The PDF is self-contained: it copies
the numbers and figures in and never links MLflow or names server settings.

    python scripts/paper_plots.py logs/compare/t7_seeds t7_seeds logs/paper_plots/t7 \\
        logs/epoch_curve/t7_seed*.json
    python scripts/temporal_report.py -c config/temporal/t7_attention_4f_10ep_identity_init.json \\
        --compare logs/compare/t7_seeds --group t7_seeds --paper-plots logs/paper_plots/t7 \\
        --seed-curves logs/seed_curves/t7 -o docs/temporal_model/t7-report.pdf

Needs the `report` extra (reportlab, scipy): pip install -e .[report]
"""

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlflow  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    PageBreak,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
)

from baseline_report import (  # noqa: E402
    BODY,
    GAP_LIMIT_DEFAULT,
    H1,
    H2,
    MONO,
    SMALL,
    P,
    _compact_json,
    _ms,
    comparison_rows,
    fmt,
    load_seed_runs,
    pm,
    table,
    verdict,
)

VIEW_NAMES = {
    "NC": "All nulls vs. tornadoes",
    "RC": "Random nulls vs. tornadoes",
    "WC": "Warnings vs. tornadoes",
}
PAGE_W = 7.0  # usable width in inches (letter, 0.75 in margins)

# The temporal series so far, for the history section (test AUC-PD, all nulls vs. tornadoes).
HISTORY = [
    (
        "t1",
        "Attention arm, 4 frames, lr 3e-4, 10 epochs",
        "0.555 (1 run); 0.548 ± 0.010 over " "seeds 1–5",
        "Two seeds ran up to 0.020 over the gap late; runs purged",
    ),
    ("t2", "(2+1)D convolution arm", "0.520 (1 run)", "Below t1; arm no longer evaluated"),
    ("t3", "t1 with lr 2e-4", "0.548 (1 run)", "Overfit more (epoch-10 gap 0.072)"),
    ("t4", "t1 with lr 4e-4", "0.568 (1 run)", "Best single run; late gap unchanged"),
    ("t5", "t1 for 15 epochs, every epoch kept", "not compared", "Overfitting study only"),
    (
        "t6",
        "t1 with the early stop off, every epoch kept",
        "0.520 ± 0.040 over seeds 1–5",
        "Seeds stalled for 2–4 epochs; not distinguishable from the paper",
    ),
    ("t7", "t6 with the transformer started as the identity", "", "This report"),
]


def img(path, width):
    """An Image scaled to width inches, keeping the file's aspect ratio."""
    from reportlab.lib.utils import ImageReader

    w, h = ImageReader(path).getSize()
    return Image(path, width=width * inch, height=width * inch * h / w)


def figure(path, width, caption, number):
    return KeepTogether(
        [
            img(path, width),
            Spacer(1, 3),
            P(f"<b>Figure {number}.</b> {caption}", SMALL),
            Spacer(1, 8),
        ]
    )


def build(args):
    config = json.load(open(args.config))
    gap_limit = config.get("max_train_val_gap", GAP_LIMIT_DEFAULT)
    compare = json.load(open(args.compare + ".json"))
    if args.group not in compare["groups"]:
        raise SystemExit(f"group {args.group!r} not in {args.compare}.json")
    client = mlflow.MlflowClient(config.get("mlflow_tracking_uri"))
    runs = load_seed_runs(client, compare, args.group)
    rows = comparison_rows(runs)
    n = len(runs)
    seeds = ", ".join(str(r["seed"]) for r in runs)
    by = {(r[0], r[1]): r for r in rows}
    figs = {
        "metrics": args.paper_plots + "_metrics.png",
        "epochs": args.paper_plots + "_epochs.png",
        "pr": args.paper_plots + "_pr.png",
        "gap": args.seed_curves + "_gap.png",
        "aucpr": args.seed_curves + "_aucpr.png",
    }
    for k, f in figs.items():
        if not os.path.exists(f):
            raise SystemExit(f"missing figure {f} ({k})")
    temporal = config.get("temporal", {})
    last_gaps = [r["gap"][-1] for r in runs]
    over_late = [r for r in runs if r["gap"][-1] > gap_limit]
    spread = _ms([r["compare"]["NC"]["AUC_PD_ap"] for r in runs])[1]

    doc = SimpleDocTemplate(
        args.output,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title=f"deepnado temporal model {config['job_name']}",
        author="deepnado",
    )
    s = []
    s.append(P("deepnado temporal model: comparison with the TorNet CNN", H1))
    s.append(
        P(
            f"Config <font face='Courier'>{os.path.basename(args.config)}</font>, {n} seeds "
            f"({seeds}). Generated {datetime.now():%Y-%m-%d %H:%M}.",
            SMALL,
        )
    )
    s.append(Spacer(1, 8))

    # ----------------------------------------------------------------------------- summary
    s.append(P("Summary", H2))
    pd_nc, pd_rc, pd_wc = by[("NC", "AUC-PD")], by[("RC", "AUC-PD")], by[("WC", "AUC-PD")]
    auc_p = max(by[(v, "AUC")][7] for v in VIEW_NAMES)
    bullets = [
        f"The 4-frame model (CNN + transformer) beats the paper's 5-seed CNN on its headline "
        f"measure, AUC-PD, in all three test views: {pd_nc[5]:.3f} vs. {pd_nc[2]:.3f} (all nulls, "
        f"p = {pd_nc[7]:.3g}), {pd_rc[5]:.3f} vs. {pd_rc[2]:.3f} (random nulls, p = "
        f"{pd_rc[7]:.3g}) and {pd_wc[5]:.3f} vs. {pd_wc[2]:.3f} (warnings, p = {pd_wc[7]:.3g}).",
        f"AUC is also higher in every view (all p &lt; {max(auc_p, 0.001):.3f}). Best accuracy is "
        "level with the paper except on random nulls, as expected for a measure dominated by the "
        "easy non-tornado cases.",
        f"The seeds land close together: AUC-PD (all nulls) varies by ±{spread:.3f} across seeds, "
        "like the paper's ±0.009, against ±0.040 for the previous run of the same setup (t6).",
        "That consistency comes from one change: the transformer now starts as the identity, so "
        "the model starts as the single-frame CNN on the latest frame and learns how much to use "
        "the earlier frames. With the default start, some seeds stalled for 2–4 epochs and "
        "finished lower.",
        f"Every seed's chosen checkpoint was within the {gap_limit} overfitting limit. "
        + (
            f"{len(over_late)} of {n} seeds ended slightly over it in the last epoch "
            f"({', '.join(f'seed {r['seed']}: {r['gap'][-1]:.3f}' for r in over_late)})."
            if over_late
            else "No seed went over it at any epoch."
        ),
    ]
    for b in bullets:
        s.append(P("• " + b))
        s.append(Spacer(1, 2))

    # ----------------------------------------------------------------------------- setup
    s.append(P("1. Setup", H2))
    s.append(
        P(
            "<b>Task.</b> Each sample is a radar image chip from NEXRAD (6 variables, 2 elevation "
            "angles, 120 × 240 in azimuth and range) labelled tornado or not. The TorNet paper's CNN "
            "uses the latest of the four frames each sample holds; this model uses all four "
            "(about 15 minutes of radar history)."
        )
    )
    s.append(
        P(
            "<b>Model.</b> The baseline CNN's first three blocks run on each frame with shared "
            "weights. A transformer then reads every frame's block-3 features, plus a learned "
            f"embedding of each frame's position in time ({temporal.get('attention_layers', '?')} "
            f"layers, {temporal.get('attention_heads', '?')} heads). The latest frame's features "
            "go on through the baseline's block 4 and output layer. "
            "<b>Identity start</b> (<font face='Courier'>attention_identity_init</font>): each "
            "transformer layer's two output projections start at zero and there is no final "
            "normalization, so at the start the transformer adds exactly nothing and the model is "
            "the baseline CNN on the latest frame. The zeroed weights still receive gradients, so "
            "the model learns how much to add from the earlier frames."
        )
    )
    s.append(
        P(
            "<b>Data.</b> Training uses the train split for 2013–2022, with 10% of storm episodes "
            "held out (whole episodes) for validation and checkpoint choice. Every number compared "
            "with the paper is from the full test split, 2013–2022 (31,467 samples, 6.3% "
            "tornadoes), which training never sees."
        )
    )
    cfg_rows = [
        ["Setting", "Value", "Setting", "Value"],
        ["Frames", str(config.get("n_frames")), "Epochs", str(config.get("epochs"))],
        [
            "Filters",
            str(config.get("start_filters")),
            "Batch",
            f"{config.get('batch_size')} × accumulate {config.get('accumulate_grad_batches', 1)}",
        ],
        [
            "Optimizer",
            f"AdamW, lr {config.get('learning_rate')}",
            "Weight decay",
            str(config.get("weight_decay")),
        ],
        [
            "LR schedule",
            f"{config.get('lr_schedule')}, warmup {config.get('warmup_epochs')} epoch",
            "Dropout",
            str(config.get("dropout")),
        ],
        [
            "Rotation augmentation",
            f"±{config.get('augment_az_shift')}",
            "Label smoothing",
            str(config.get("label_smooth")),
        ],
        [
            "Gap limit",
            str(gap_limit),
            "Early stop on gap",
            (
                "off"
                if not config.get("stop_after_gap_epochs")
                else f"after {config.get('stop_after_gap_epochs')} epochs"
            ),
        ],
        [
            "Checkpoint choice",
            "best validation AUCPR within the gap limit",
            "GPUs",
            "6 (DDP), mixed GTX 1080/1070",
        ],
    ]
    s.append(Spacer(1, 4))
    s.append(table(cfg_rows, [1.45, 2.05, 1.45, 2.05]))
    s.append(Spacer(1, 4))
    s.append(P("<b>Table 1.</b> Training settings. The full config is in the appendix.", SMALL))

    # ----------------------------------------------------------------------------- history
    s.append(PageBreak())
    s.append(P("2. How this config was reached", H2))
    s.append(
        P(
            "The temporal series is numbered in run order. Each row changed one thing from an "
            "earlier run; the AUC-PD column is on the test set, all nulls vs. tornadoes (paper "
            "CNN: 0.529 ± 0.009)."
        )
    )
    hist = [["Run", "Change", "Test AUC-PD", "Outcome"]]
    for run, change, score, note in HISTORY:
        if run == "t7":
            score = f"{pd_nc[5]:.3f} ± {pd_nc[6]:.3f} over seeds {seeds}"
        hist.append([run, change, score, note])
    s.append(Spacer(1, 4))
    s.append(table(hist, [0.45, 2.35, 1.9, 2.3]))
    s.append(Spacer(1, 4))
    s.append(P("<b>Table 2.</b> The temporal runs so far.", SMALL))
    s.append(
        P(
            "<b>What went wrong before t7.</b> The t6 seeds varied four to five times as much as "
            "the paper's. Seeding was checked and works: two runs with the same seed start from "
            "identical weights and batches and match to six decimals over 60 steps; only GPU "
            "(cuDNN) arithmetic differs slightly between runs. The variation came from the start "
            "of training. With PyTorch's default start, the transformer's updates were about 2.2 "
            "times the size of the CNN features at initialization (3–5 times later), and a final "
            "normalization rescaled the result, so block 4 received mostly random transformer "
            "output rather than the CNN features it was built for. Training first had to recover "
            "from that, and how long it took varied by seed: seeds 1, 4 and 5 sat on a plateau "
            "for 2–4 epochs, and with the learning rate decaying to zero by epoch 10, they never "
            "caught up. t7 removes the problem by starting the transformer as the identity."
        )
    )

    # ----------------------------------------------------------------------------- runs
    s.append(PageBreak())
    s.append(P("3. The seed runs", H2))
    s.append(
        P(
            f"The config was run with seeds {seeds}, back to back on the same machine (about 5 h "
            "15 min each). The early stop was off and every epoch's checkpoint kept, so each run "
            "trained all 10 epochs and could be scored at every epoch. The chosen checkpoint is the "
            "epoch with the best validation AUCPR among epochs within the gap limit."
        )
    )
    rr = [
        [
            "Seed",
            "Time",
            "Chosen epoch",
            "Gap there",
            "Gap at epoch 10",
            "Validation AUCPR",
            "Test AUC-PD (all nulls)",
        ]
    ]
    for r in runs:
        rr.append(
            [
                str(r["seed"]),
                f"{r['minutes'] / 60:.1f} h" if r["minutes"] else "–",
                str(r["tags"].get("best_epoch", "–")),
                fmt(r["metrics"].get("best_train_val_gap"), 3),
                fmt(r["gap"][-1], 3) + (" (over)" if r["gap"][-1] > gap_limit else ""),
                fmt(r["metrics"].get("best_val_AUCPR")),
                fmt(r["compare"]["NC"]["AUC_PD_ap"]),
            ]
        )
    rr.append(
        [
            "Mean",
            "",
            "",
            pm(*_ms([r["metrics"].get("best_train_val_gap") for r in runs])),
            pm(*_ms(last_gaps)),
            pm(*_ms([r["metrics"].get("best_val_AUCPR") for r in runs])),
            pm(*_ms([r["compare"]["NC"]["AUC_PD_ap"] for r in runs])),
        ]
    )
    s.append(table(rr, [0.5, 0.6, 0.9, 0.95, 1.15, 1.3, 1.6]))
    s.append(Spacer(1, 4))
    s.append(
        P(
            "<b>Table 3.</b> Each seed's run. The gap is training AUCPR minus validation AUCPR; "
            f"over {gap_limit} counts as overfitting. Training AUCPR is measured with dropout and "
            "augmentation on, so early in a run it sits below validation and the gap is negative.",
            SMALL,
        )
    )
    s.append(Spacer(1, 8))
    s.append(
        figure(
            figs["gap"],
            PAGE_W * 0.9,
            "Training–validation gap by epoch for every seed, with the overfitting limit. The gap "
            "climbs steadily over the second half of training; the chosen checkpoints are all "
            "within the limit.",
            1,
        )
    )
    s.append(
        figure(
            figs["aucpr"],
            PAGE_W,
            "Training, validation and test AUCPR by epoch, one panel per seed. Test is scored on "
            "every saved epoch afterwards; it is never used for choosing checkpoints.",
            2,
        )
    )

    # ----------------------------------------------------------------------------- results
    s.append(PageBreak())
    s.append(P("4. Comparison with the TorNet paper", H2))
    s.append(
        P(
            "Each seed's chosen checkpoint was re-scored on the test set with the paper's measures "
            "and views (Table 2 of the paper): AUC, AUC-PD (area under the precision-recall "
            "curve, the paper's headline measure), the best critical success index (CSI) over "
            "thresholds, and the best accuracy. The three views compare confirmed tornadoes with "
            "all non-tornado samples, with random non-tornado storms only, and with storms that "
            "were warned on but produced no tornado (the hardest). Our seeds' mean and sample "
            f"standard deviation are compared with the paper's 5-seed CNN by Welch's t-test "
            f"({n} against 5 seeds, unequal variances)."
        )
    )
    cr = [["View", "Measure", "Paper CNN (5)", f"t7 ({n})", "Difference", "p", "Verdict"]]
    for view, label, pmean, pstd, vals, mean, std, p in rows:
        cr.append(
            [
                VIEW_NAMES[view],
                label,
                pm(pmean, pstd),
                pm(mean, std),
                fmt(mean - pmean, 3, True),
                f"{p:.2g}",
                verdict(mean - pmean, p),
            ]
        )
    s.append(Spacer(1, 4))
    s.append(table(cr, [1.65, 0.7, 1.05, 1.05, 0.75, 0.55, 1.25], font=7.5))
    s.append(Spacer(1, 4))
    s.append(
        P(
            "<b>Table 4.</b> Test-set scores against the paper's CNN, mean ± sample standard "
            "deviation over seeds. Verdict: higher or lower at p &lt; 0.05, otherwise no "
            "significant difference.",
            SMALL,
        )
    )
    s.append(Spacer(1, 8))
    s.append(
        figure(
            figs["metrics"],
            PAGE_W * 0.58,
            "Every measure in every view: the paper's CNN (mean ± std over 5 seeds) beside each "
            "t7 seed (light dots) and their mean ± std. Each panel's title gives the difference "
            "in means and the Welch p-value. Each panel has its own scale.",
            3,
        )
    )
    s.append(
        figure(
            figs["epochs"],
            PAGE_W,
            "Test AUC-PD and AUC by epoch for every seed, with the paper's CNN as a band (mean ± "
            "std). Every seed passes the paper by epochs 6–8 in all three views and stays above "
            "it. Epochs 1–2, far below, are cut off.",
            4,
        )
    )
    s.append(
        figure(
            figs["pr"],
            PAGE_W,
            "Precision-recall curves of each seed's chosen checkpoint on the test set, per view. "
            "The curves nearly coincide, which is the seed consistency of Table 3 seen across all "
            "thresholds. The dashed line is chance (the share of tornadoes).",
            5,
        )
    )

    # ----------------------------------------------------------------------------- discussion
    s.append(P("5. Discussion and limitations", H2))
    notes = [
        "<b>The improvement is consistent but moderate.</b> The gain in AUC-PD is "
        f"{pd_nc[5] - pd_nc[2]:+.3f} (all nulls), {pd_rc[5] - pd_rc[2]:+.3f} (random nulls) and "
        f"{pd_wc[5] - pd_wc[2]:+.3f} (warnings). Telling tornadoes from ordinary storms improves "
        "most; telling them from warned non-tornadic storms, which is the most useful for "
        f"forecasters, improves least and only just clears significance (p = {pd_wc[7]:.2g}).",
        "<b>Accuracy is not a useful measure here.</b> Always answering 'no tornado' is already "
        "93.7% accurate on the full test set, so every model is squeezed into a few points.",
        "<b>Late overfitting.</b> In the second half of training the training score keeps rising "
        "while validation levels off. The gap rule kept every chosen checkpoint within the limit; "
        + (
            f"seeds {', '.join(str(r['seed']) for r in over_late)} went slightly over in the "
            "last epoch only, the same small late overrun accepted for earlier runs. "
            if over_late
            else ""
        )
        + "Test scores did not fall in the late epochs (Figure 4).",
        "<b>Checkpoint choice uses validation, not test.</b> Validation scores are therefore "
        "slightly optimistic; all comparisons with the paper use the separate test set.",
        "<b>Paper numbers are taken from its Table 2</b> (mean ± std over 5 seeds); the paper's "
        "per-seed values are not available, so the t-test uses its summary statistics.",
        "<b>Seeds differ from earlier runs.</b> t7 used seeds that no earlier run used, so it "
        "cannot be compared seed by seed with t6; the comparison is of the spread over seeds.",
        "<b>One machine, one software stack.</b> Runs are repeatable up to small GPU arithmetic "
        "differences (cuDNN); results on other hardware may vary slightly.",
    ]
    for t in notes:
        s.append(P("• " + t))
        s.append(Spacer(1, 2))

    # ----------------------------------------------------------------------------- appendix
    s.append(PageBreak())
    s.append(P("Appendix A. Configuration", H2))
    s.append(
        P(
            f"<font face='Courier'>{os.path.basename(args.config)}</font> (MLflow server "
            "settings omitted). Each seed was run with <font face='Courier'>-s N</font>, which "
            "sets the seed and appends <font face='Courier'>_seedN</font> to the job name.",
            BODY,
        )
    )
    s.append(Spacer(1, 4))
    s.append(Preformatted(_compact_json(config), MONO))
    s.append(P("Appendix B. Per-seed test scores", H2))
    pr = [["Seed"] + [f"{v} {m}" for v in VIEW_NAMES for m in ("AUC", "AUC-PD", "CSI")]]
    for r in runs:
        c = r["compare"]
        pr.append(
            [str(r["seed"])]
            + [fmt(c[v][k]) for v in VIEW_NAMES for k in ("AUC", "AUC_PD_ap", "CSI_max")]
        )
    s.append(table(pr, [0.5] + [0.72] * 9, font=7.5))
    s.append(Spacer(1, 4))
    s.append(
        P(
            "<b>Table 5.</b> Each seed's chosen checkpoint on the test set (NC: all nulls, "
            "RC: random nulls, WC: warnings).",
            SMALL,
        )
    )

    doc.build(s)
    print(f"wrote {args.output}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    ap.add_argument("-c", "--config", required=True, help="the temporal run's config")
    ap.add_argument("--compare", required=True, help="compare_tornet.py --out prefix")
    ap.add_argument("--group", required=True, help="the seed group's NAME in the compare output")
    ap.add_argument("--paper-plots", required=True, help="paper_plots.py output prefix")
    ap.add_argument("--seed-curves", required=True, help="seed_curves.py --out prefix")
    ap.add_argument("-o", "--output", required=True, help="PDF to write")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
