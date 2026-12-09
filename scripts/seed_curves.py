"""
Plot several seeds of one config epoch by epoch: the train/validation AUCPR gap of every seed on
one chart, and each seed's training, validation and test AUCPR.

    python scripts/seed_curves.py --runs 'logs/t6_attention_4f_10ep_nostop_seed*/*/' \
        --epoch-curves 'logs/epoch_curve/t6_seed*.json' --out logs/seed_curves/t6

--runs takes run directories (logs/<job_name>/<mlflow run id>, quoted globs are expanded); the
logged train_AUCPR, val_AUCPR and train_val_gap of each come from its MLflow run, reached through
the config saved in its checkpoints. --epoch-curves optionally adds each seed's test AUCPR by
epoch from scripts/epoch_curve.py's JSON (matched by job name), for runs trained with
save_every_epoch.

Writes <out>.csv (seed, epoch, train, validation, gap, test), <out>_gap.png (the gap by epoch,
every seed, with the gap limit) and <out>_aucpr.png (one panel per seed: training, validation
and test AUCPR by epoch).
"""

import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epoch_curve as ec  # noqa: E402

# The dataviz skill's validated categorical order: blue, orange, aqua, yellow, magenta, ...
SEED_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
LIMIT = "#ec4647"  # the gap limit line


def expand(patterns):
    paths = []
    for pattern in patterns:
        found = sorted(glob.glob(pattern))
        paths += found if found else [pattern]
    return [os.path.normpath(p) for p in paths]


def seed_label(job):
    m = re.search(r"_seed(\d+)$", job)
    return f"seed {m.group(1)}" if m else job


def load_run(run_dir):
    """{"job", "label", "config", "curves"} for one run directory."""
    ckpts = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "*.ckpt")))
    if not ckpts:
        raise SystemExit(f"No checkpoints in {run_dir}/checkpoints")
    config = torch.load(ckpts[0], map_location="cpu", weights_only=False)["hyper_parameters"]
    job = config.get("job_name", os.path.basename(os.path.dirname(run_dir)))
    curves = ec.mlflow_curves(config, os.path.basename(run_dir))
    return {"job": job, "label": seed_label(job), "config": config, "curves": curves}


def attach_test(runs, json_paths):
    """Add each run's test AUCPR by epoch from epoch_curve.py JSON files with its job name."""
    by_job = {}
    for path in json_paths:
        with open(path) as f:
            data = json.load(f)
        by_job[data["job"]] = ec.pick(data["rows"], "test")
    for run in runs:
        run["test"] = by_job.get(run["job"], {})


def table(runs):
    rows = []
    for run in runs:
        c = run["curves"]
        for epoch in sorted(c.get("train_val_gap", {})):
            rows.append(
                {
                    "seed": run["label"],
                    "epoch": epoch,
                    "train_AUCPR": c.get("train_AUCPR", {}).get(epoch),
                    "val_AUCPR": c.get("val_AUCPR", {}).get(epoch),
                    "train_val_gap": c["train_val_gap"][epoch],
                    "test_AUCPR": run.get("test", {}).get(epoch),
                }
            )
    return rows


def plot_gap(runs, limit, title, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 4.8), dpi=150)
    ax = fig.add_subplot()
    ec._axes_style(ax)
    ax.axhline(0, color=ec.INK2, linewidth=0.8)
    ax.axhline(limit, color=LIMIT, linewidth=1.2, linestyle="--")
    ends = []
    for run, color in zip(runs, SEED_COLORS):
        gap = run["curves"].get("train_val_gap", {})
        xs, ys = list(gap), list(gap.values())
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4, label=run["label"])
        ends.append((xs[-1], ys[-1], f"{run['label']} {ys[-1]:+.3f}"))
    epochs = sorted({e for run in runs for e in run["curves"].get("train_val_gap", {})})
    ends.append((epochs[-1], limit, f"limit {limit:.2f}"))
    low, high = ax.get_ylim()
    ec._end_labels(ax, ends, 0.045 * (high - low))
    over = sum(max(r["curves"]["train_val_gap"].values()) > limit for r in runs)
    ax.set_xticks(epochs)
    ax.set_xlim(0.5, epochs[-1] + 2.6)
    ax.set_xlabel("Epoch", color=ec.INK2, fontsize=9)
    ax.set_ylabel("Gap: training AUCPR − validation AUCPR", color=ec.INK2, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=ec.INK)
    fig.text(
        0.01,
        0.01,
        f"{over} of {len(runs)} seeds went over the {limit} limit at some epoch. "
        "Negative early: training is scored with dropout and rotation on.",
        fontsize=8,
        color=ec.INK2,
    )
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)


def plot_aucpr(runs, limit, title, path):
    from matplotlib.figure import Figure

    n = len(runs)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig = Figure(figsize=(4.2 * cols, 3.4 * rows + 0.5), dpi=150)
    axes = np.atleast_1d(fig.subplots(rows, cols, sharey=True)).ravel()
    for ax, run in zip(axes, runs):
        ec._axes_style(ax)
        c = run["curves"]
        ec._shade_over_gap(ax, ec._over_gap_epochs(c, limit))
        for name, data, color in [
            ("Training", c.get("train_AUCPR", {}), ec.AQUA),
            ("Validation", c.get("val_AUCPR", {}), ec.ORANGE),
            ("Test", run.get("test", {}), ec.BLUE),
        ]:
            if data:
                ax.plot(list(data), list(data.values()), color=color, linewidth=2, label=name)
        test = run.get("test", {})
        note = (
            f"; best test {max(test.values()):.3f} (epoch {max(test, key=test.get)})"
            if test
            else ""
        )
        ax.set_title(f"{run['label']}{note}", loc="left", fontsize=9, color=ec.INK)
        ax.set_xlabel("Epoch", color=ec.INK2, fontsize=9)
    for ax in axes[n:]:
        ax.set_visible(False)
    axes[0].set_ylabel("AUCPR, all nulls vs. tornadoes", color=ec.INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=ec.INK)
    fig.text(0.01, 0.005, f"Shaded: epochs over the {limit} gap limit.", fontsize=8, color=ec.INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--runs", nargs="+", required=True, help="run directories or quoted globs")
    ap.add_argument("--epoch-curves", nargs="*", default=[], help="epoch_curve.py JSON files")
    ap.add_argument("--out", required=True, help="output prefix, e.g. logs/seed_curves/t6")
    args = ap.parse_args()

    runs = [load_run(d) for d in expand(args.runs)]
    runs.sort(key=lambda r: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", r["label"])])
    attach_test(runs, expand(args.epoch_curves))
    limit = runs[0]["config"].get("max_train_val_gap", 0.05)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows = table(runs)
    with open(args.out + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    base = re.sub(r"_seed\d+$", "", runs[0]["job"])
    plot_gap(
        runs,
        limit,
        f"{base}: train/validation gap by epoch, {len(runs)} seeds",
        args.out + "_gap.png",
    )
    plot_aucpr(runs, limit, f"{base}: AUCPR by epoch, per seed", args.out + "_aucpr.png")
    print(f"{'seed':>8} " + " ".join(f"{e:>6}" for e in sorted(runs[0]["curves"]["train_val_gap"])))
    for run in runs:
        gaps = run["curves"]["train_val_gap"]
        print(f"{run['label']:>8} " + " ".join(f"{gaps[e]:+6.3f}" for e in sorted(gaps)))
    print(f"Wrote {args.out}.csv, {args.out}_gap.png, {args.out}_aucpr.png")


if __name__ == "__main__":
    main()
