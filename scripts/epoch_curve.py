"""
Score every epoch checkpoint of one training run on the test split and on the validation set,
every year, to see how test performance moves as the model trains (and overfits).

    python scripts/epoch_curve.py -d /opt/tornet_data --cache-dir /opt/tornet_cache \
        --run-dir logs/t5_attention_4f_15ep_every_epoch/<mlflow run id> --out logs/epoch_curve/t5

The run must have kept a checkpoint per epoch (save_every_epoch in its config): the script reads
<run-dir>/checkpoints/epochNN.ckpt. The sets and years come from the run's own config (saved in
each checkpoint): the test split over test_years, and the validation set (the val_fraction of
train-split storm episodes held out from training) over train_years. Every checkpoint is scored
on every sample of both sets, split across the GPUs as in compare_tornet.py.

Metrics are compare_tornet.py's, with the paper's AUC-PD (AP form, the AUCPR deepnado logs) as the
headline: overall, per paper view (NC, RC, WC) on the test split, and per year on both sets. With
--mlflow (the default), the run's logged train_AUCPR, val_AUCPR and train_val_gap are fetched from
its MLflow run (the run id is the run directory's name) and plotted beside them.

Writes <out>.csv (one row per set, epoch, view and year), <out>.json (the same plus the MLflow
curves), <out>_<set>.npz (per-sample probabilities, one array per epoch) and three figures:
<out>_aucpr.png (AUCPR by epoch: training, validation, test, and the paper's CNN unless
--no-paper),
<out>_views.png (test AUC-PD by epoch in the paper's three views) and <out>_years.png (AUCPR by
year and epoch, test and validation).
"""

import argparse
import csv
import glob
import json
import multiprocessing
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_tornet as ct  # noqa: E402

from deepnado.data.loader import TornadoDataLoader  # noqa: E402

METRICS = ["AUC_PD_ap", "AUC", "CSI_max", "ACC_max"]
LABELS = {"AUC_PD_ap": "AUCPR (AUC-PD)", "AUC": "AUC", "CSI_max": "max CSI", "ACC_max": "max ACC"}
# Colours: the dataviz skill's validated categorical order (blue, orange, aqua); text in grays.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, PAPER = "#191919", "#666666", "#e6e6e6", "#9c9c9c"


def epoch_checkpoints(run_dir):
    """{epoch (1-based): path} for <run-dir>/checkpoints/epochNN.ckpt (NN counts from 0)."""
    found = {}
    for path in glob.glob(os.path.join(run_dir, "checkpoints", "epoch*.ckpt")):
        m = re.fullmatch(r"epoch(\d+)\.ckpt", os.path.basename(path))
        if m:
            found[int(m.group(1)) + 1] = path
    if not found:
        raise SystemExit(
            f"No epochNN.ckpt in {run_dir}/checkpoints: was the run trained with save_every_epoch?"
        )
    return dict(sorted(found.items()))


def run_config(path):
    return torch.load(path, map_location="cpu", weights_only=False)["hyper_parameters"]


def eval_sets(config):
    """The run's test split and validation set, as compare_tornet.score_shard options."""
    sets = {"test": dict(split="test", years=list(config["test_years"]))}
    if config.get("val_fraction", 0) > 0:
        sets["validation"] = dict(
            split="train",
            years=list(config["train_years"]),
            subset="holdout",
            holdout_fraction=config["val_fraction"],
        )
    return sets


def set_size(opts):
    import pandas as pd

    # query_catalog can't take an empty selection (the bundled sample data has no train files).
    catalog = pd.read_csv(
        os.path.join(opts["data_root"], "catalog.csv"), parse_dates=["start_time"]
    )
    chosen = (catalog["type"] == opts["split"]) & catalog["start_time"].dt.year.isin(opts["years"])
    if not chosen.any():
        return 0
    return len(
        TornadoDataLoader()
        .get_dataloader(
            opts["data_root"],
            opts["split"],
            opts["years"],
            workers=0,
            tilt_last=False,
            cache_dir=opts["cache_dir"],
            subset=opts.get("subset", "all"),
            holdout_fraction=opts.get("holdout_fraction", 0.0),
        )
        .dataset
    )


def score_set(members, opts, devices):
    """Every checkpoint on every sample of one set: (labels, category, {name: probs}, years)."""
    jobs = [(i, len(devices), dev, members, opts) for i, dev in enumerate(devices)]
    if len(jobs) == 1:
        return ct.merge_shards([ct.score_shard(*jobs[0])])
    # As compare_tornet.main: non-daemon workers (they start loader workers), spawned for CUDA.
    with ProcessPoolExecutor(len(jobs), mp_context=multiprocessing.get_context("spawn")) as pool:
        return ct.merge_shards(list(pool.map(ct.score_shard, *zip(*jobs))))


def metric_rows(set_name, labels, category, probs, years):
    """One row per epoch, view and year ("all" for every year)."""
    rows = []
    views = ct.VIEWS if set_name == "test" else {"NC": None}
    for name, p in probs.items():
        epoch = int(name[1:])
        for view, drop in views.items():
            keep = np.ones_like(labels, bool) if drop is None else category != drop
            groups = [("all", keep)]
            if view == "NC":
                groups += [(int(y), keep & (years == y)) for y in np.unique(years)]
            for year, mask in groups:
                m = ct.scores(p[mask], labels[mask])
                rows.append(
                    {"set": set_name, "epoch": epoch, "view": view, "year": year}
                    | {k: m[k] for k in ["n", "pos_rate"] + METRICS}
                )
    return rows


def pick(rows, set_name, view="NC", year="all", metric="AUC_PD_ap"):
    """{epoch: value} for one set, view and year."""
    return {
        r["epoch"]: r[metric]
        for r in rows
        if r["set"] == set_name and r["view"] == view and r["year"] == year
    }


def mlflow_curves(config, run_id):
    """The run's logged per-epoch train_AUCPR, val_AUCPR and train_val_gap, epochs from 1."""
    from mlflow import MlflowClient

    client = MlflowClient(config.get("mlflow_tracking_uri"))
    curves = {}
    for key in ("train_AUCPR", "val_AUCPR", "train_val_gap"):
        history = sorted(client.get_metric_history(run_id, key), key=lambda m: m.step)
        curves[key] = {i + 1: m.value for i, m in enumerate(history)}
    return curves


def _axes_style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _over_gap_epochs(curves, limit):
    gap = curves.get("train_val_gap", {})
    return [e for e, g in gap.items() if g > limit]


def _shade_over_gap(ax, epochs):
    for e in epochs:
        ax.axvspan(e - 0.5, e + 0.5, color="#f2f2f2", zorder=0, linewidth=0)


def _end_labels(ax, labels, min_gap):
    """Label each line at its last point, spreading labels at least min_gap apart in y."""
    labels = sorted(labels, key=lambda item: item[1])  # (x, y, text)
    placed = []
    for x, y, text in labels:
        placed.append(max(y, placed[-1] + min_gap) if placed else y)
    top = ax.get_ylim()[1] - min_gap / 2
    if placed and placed[-1] > top:  # keep the stack inside the axes: shift it down
        placed = [ty - (placed[-1] - top) for ty in placed]
    for (x, y, text), ty in zip(labels, placed):
        moved = abs(ty - y) > min_gap / 4
        ax.annotate(
            text,
            (x, y),
            xytext=(x + 0.35, ty),
            va="center",
            fontsize=9,
            color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6) if moved else None,
        )


def plot_aucpr(rows, curves, config, title, path, paper=True):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 4.8), dpi=150)
    ax = fig.add_subplot()
    _axes_style(ax)
    limit = config.get("max_train_val_gap", 0.05)
    over = _over_gap_epochs(curves, limit)
    _shade_over_gap(ax, over)
    mean, std = ct.PAPER_CNN["NC"][2]
    if paper:
        ax.axhspan(mean - std, mean + std, color=PAPER, alpha=0.25, linewidth=0)
        ax.axhline(mean, color=PAPER, linewidth=1, linestyle="--")
    ends = []
    series = [
        ("Training (logged)", curves.get("train_AUCPR", {}), AQUA),
        ("Validation", pick(rows, "validation"), ORANGE),
        ("Test", pick(rows, "test"), BLUE),
    ]
    for name, data, color in series:
        if not data:
            continue
        xs, ys = list(data), list(data.values())
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4, label=name)
        ends.append((xs[-1], ys[-1], f"{name.split(' ')[0]} {ys[-1]:.3f}"))
    test = pick(rows, "test")
    epochs = sorted(test)
    if paper:
        ends.append((epochs[-1], mean, f"Paper CNN {mean:.3f}"))
    low, high = ax.get_ylim()
    _end_labels(ax, ends, 0.045 * (high - low))
    best = max(test, key=test.get)
    ax.annotate(
        f"best test: epoch {best}, {test[best]:.3f}",
        (best, test[best]),
        xytext=(0, -16),  # below the test line: training and validation run above it
        textcoords="offset points",
        ha="center",
        fontsize=8,
        color=INK2,
    )
    ax.set_ylim(low, high + 0.06 * (high - low))  # room for the best-epoch note
    ax.set_xticks(epochs)
    ax.set_xlim(0.5, epochs[-1] + 3.2)
    ax.set_xlabel("Epoch", color=INK2, fontsize=9)
    ax.set_ylabel("AUCPR, all nulls vs. tornadoes", color=INK2, fontsize=9)
    note = f"Shaded: epochs whose train−validation gap was over {limit}." if over else ""
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    if note:
        fig.text(0.01, 0.01, note, fontsize=8, color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(path)


def plot_views(rows, curves, config, title, path, paper=True):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 3.6), dpi=150)
    names = {
        "NC": "All nulls vs. tornadoes",
        "RC": "Random nulls vs. tornadoes",
        "WC": "Warnings vs. tornadoes",
    }
    over = _over_gap_epochs(curves, config.get("max_train_val_gap", 0.05))
    axes = fig.subplots(1, 3)
    for ax, view in zip(axes, ct.VIEWS):
        _axes_style(ax)
        _shade_over_gap(ax, over)
        mean, std = ct.PAPER_CNN[view][2]
        if paper:
            ax.axhspan(mean - std, mean + std, color=PAPER, alpha=0.25, linewidth=0)
            ax.axhline(mean, color=PAPER, linewidth=1, linestyle="--")
        data = pick(rows, "test", view=view)
        xs, ys = list(data), list(data.values())
        ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=4)
        best = max(data, key=data.get)
        ax.set_title(
            f"{names[view]}\nbest epoch {best}: {data[best]:.3f}"
            + (f" (paper {mean:.3f})" if paper else ""),
            fontsize=9,
            color=INK,
            loc="left",
        )
        ax.set_xticks(xs[::2])
        ax.set_xlabel("Epoch", color=INK2, fontsize=9)
    axes[0].set_ylabel("Test AUC-PD", color=INK2, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)


def plot_years(rows, title, path):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    # The skill's sequential blue ramp, light to dark.
    cmap = LinearSegmentedColormap.from_list(
        "blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
    )
    sets = [s for s in ("test", "validation") if any(r["set"] == s for r in rows)]
    fig = Figure(figsize=(10, 3.4 * len(sets) + 0.4), dpi=150)
    axes = np.atleast_1d(fig.subplots(len(sets), 1))
    for ax, set_name in zip(axes, sets):
        cells = [
            r for r in rows if r["set"] == set_name and r["view"] == "NC" and r["year"] != "all"
        ]
        years = sorted({r["year"] for r in cells})
        epochs = sorted({r["epoch"] for r in cells})
        grid = np.full((len(years), len(epochs)), np.nan)
        for r in cells:
            grid[years.index(r["year"]), epochs.index(r["epoch"])] = r["AUC_PD_ap"]
        image = ax.imshow(
            grid, cmap=cmap, aspect="auto", vmin=np.nanmin(grid), vmax=np.nanmax(grid)
        )
        mid = (np.nanmin(grid) + np.nanmax(grid)) / 2
        for i in range(len(years)):
            best = np.nanargmax(grid[i]) if not np.isnan(grid[i]).all() else -1
            for j in range(len(epochs)):
                if np.isnan(grid[i, j]):
                    continue
                ax.text(
                    j,
                    i,
                    f"{grid[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if grid[i, j] > mid else INK,
                    fontweight="bold" if j == best else "normal",
                )
        n = {r["year"]: r["n"] for r in cells}
        ax.set_yticks(range(len(years)), [f"{y} (n={n[y]})" for y in years], fontsize=8)
        ax.set_xticks(range(len(epochs)), epochs, fontsize=8)
        ax.set_xlabel("Epoch", color=INK2, fontsize=9)
        ax.tick_params(colors=INK2, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(
            f"{set_name.capitalize()}: AUCPR by year (bold: that year's best epoch)",
            loc="left",
            fontsize=10,
            color=INK,
        )
        fig.colorbar(image, ax=ax, fraction=0.02, pad=0.01).ax.tick_params(labelsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)


def print_table(rows, curves):
    print(
        f"\n{'epoch':>5} {'train':>7} {'val(log)':>8} {'val':>7} {'gap':>7} "
        f"{'test NC':>8} {'RC':>7} {'WC':>7}"
    )
    val, test = pick(rows, "validation"), pick(rows, "test")
    views = {v: pick(rows, "test", view=v) for v in ("RC", "WC")}

    def cell(d, e, w=7):
        return f"{d[e]:{w}.4f}" if e in d else " " * (w - 1) + "-"

    for e in sorted(test):
        print(
            f"{e:>5} {cell(curves.get('train_AUCPR', {}), e)} "
            f"{cell(curves.get('val_AUCPR', {}), e, 8)} {cell(val, e)} "
            f"{cell(curves.get('train_val_gap', {}), e)} {cell(test, e, 8)} "
            f"{cell(views['RC'], e)} {cell(views['WC'], e)}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("-d", "--data-root", required=True)
    ap.add_argument("--cache-dir")
    ap.add_argument("--run-dir", required=True, help="logs/<job_name>/<mlflow run id>")
    ap.add_argument("--out", required=True, help="output prefix, e.g. logs/epoch_curve/t5")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2, help="data loader workers per device")
    ap.add_argument("--devices", default=ct.default_devices())
    ap.add_argument("--sets", nargs="+", choices=["test", "validation"])
    ap.add_argument("--no-mlflow", dest="mlflow", action="store_false")
    ap.add_argument(
        "--no-paper",
        dest="paper",
        action="store_false",
        help="leave the TorNet paper's CNN out of the figures",
    )
    args = ap.parse_args()

    checkpoints = epoch_checkpoints(args.run_dir)
    config = run_config(next(iter(checkpoints.values())))
    members = {f"e{epoch:02d}": path for epoch, path in checkpoints.items()}
    job = config.get("job_name", os.path.basename(os.path.dirname(args.run_dir)))
    print(f"{job}: {len(members)} epoch checkpoints ({', '.join(members)})")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    devices = args.devices.split(",")

    rows = []
    for set_name, set_opts in eval_sets(config).items():
        if args.sets and set_name not in args.sets:
            continue
        opts = dict(
            set_opts,
            data_root=args.data_root,
            cache_dir=args.cache_dir,
            batch_size=args.batch_size,
            workers=args.workers,
        )
        n = set_size(opts)
        if n == 0:
            print(f"{set_name}: no samples, skipped")
            continue
        print(
            f"Scoring {set_name} ({n} samples, years {opts['years']}) on {len(devices)} device(s)"
        )
        sys.stdout.flush()
        labels, category, probs, years = score_set(members, opts, devices)
        np.savez(
            f"{args.out}_{set_name}.npz", labels=labels, category=category, years=years, **probs
        )
        rows += metric_rows(set_name, labels, category, probs, years)

    curves = {}
    if args.mlflow:
        try:
            curves = mlflow_curves(config, os.path.basename(os.path.normpath(args.run_dir)))
        except Exception as e:  # the scores stand without the logged curves
            print(f"MLflow curves not fetched ({e.__class__.__name__}: {e})")

    with open(args.out + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(args.out + ".json", "w") as f:
        json.dump({"job": job, "checkpoints": members, "rows": rows, "mlflow": curves}, f, indent=2)
    print_table(rows, curves)
    title = f"{job}: score by epoch"
    plot_aucpr(rows, curves, config, title, args.out + "_aucpr.png", paper=args.paper)
    plot_views(rows, curves, config, title, args.out + "_views.png", paper=args.paper)
    plot_years(rows, title, args.out + "_years.png")
    print(f"\nWrote {args.out}.csv, .json, _<set>.npz, _aucpr.png, _views.png, _years.png")


if __name__ == "__main__":
    main()
