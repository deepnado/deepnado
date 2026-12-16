"""
Score deepnado checkpoints on the TorNet test split with the metrics of the TorNet paper
(Veillette et al. 2025, AIES 4(1), e240006, Table 2), so the numbers can be compared directly.

    python scripts/compare_tornet.py -d /opt/tornet_data --cache-dir /opt/tornet_cache \
        v2=logs/.../best-epoch20-val_AUCPR0.6151.ckpt v3=logs/.../best-epoch18-....ckpt

Several seeds of one config: give them one NAME, either repeated or with a glob (quote it so the
shell doesn't expand it). Each checkpoint is scored on its own (NAME#1, NAME#2, ...), then the
group is summarized as mean ± sample standard deviation, next to the paper's 5-seed CNN result:

    python scripts/compare_tornet.py -d /opt/tornet_data --cache-dir /opt/tornet_cache \
        base='logs/full_..._seed*/*/checkpoints/best-*.ckpt'

Metrics, per the paper's section 3c:
- AUC: area under the ROC curve.
- AUC-PD: area under (and to the left of) the performance diagram, i.e. success ratio
  (precision) integrated over probability of detection (recall). Reported two ways: AP (step
  sum, as torchmetrics/sklearn average precision, which deepnado logs as AUCPR) and trapezoidal.
- CSI and ACC: the maximum over all thresholds, with the threshold that gives the max CSI.

--split train --subset holdout --holdout-fraction 0.1 scores a val_fraction run's validation
episodes instead (used to fit a post-hoc calibration on data the test scores never see).

Views, as in the paper: NC (all nulls vs. confirmed), RC (random nulls only), WC (warnings only).
Positives are samples whose label is tornadic. The script prints each view's positive rate, which
must match the paper's NoTornado AUC-PD (0.0633, 0.0959, 0.1568) for the views to be the same.
"""

import argparse
import glob
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from deepnado.common.constants import ALL_VARIABLES
from deepnado.data.loader import TornadoDataLoader
from deepnado.models.baseline import TornadoLikelihood
from deepnado.trainer import build_model
from torch.utils.data import DataLoader, Subset

CATEGORY = {"TOR": 0, "NUL": 1, "WRN": 2}
VIEWS = {"NC": None, "RC": CATEGORY["WRN"], "WC": CATEGORY["NUL"]}  # category dropped per view
SUMMARY_METRICS = ["ACC_max", "AUC", "AUC_PD_ap", "CSI_max"]  # the paper's Table 2 columns

# The paper's CNN baseline, Table 2: mean (std) over 5 seeds, as (ACC, AUC, AUC-PD, CSI).
PAPER_CNN = {
    "NC": [(0.9505, 7.8e-4), (0.8760, 5.3e-3), (0.5294, 8.8e-3), (0.3487, 6.9e-3)],
    "RC": [(0.9471, 1.5e-3), (0.9245, 5.6e-3), (0.7436, 1.1e-2), (0.5163, 1.3e-2)],
    "WC": [(0.8797, 2.1e-3), (0.7910, 4.9e-3), (0.5698, 7.3e-3), (0.3617, 7.1e-3)],
}


def parse_checkpoints(specs):
    """
    NAME=PATH or NAME=GLOB specs -> ({member: path}, {group: [members]}). A name with one
    checkpoint keeps its name; a name with several (repeated, or a glob matching several) becomes
    a group whose members are NAME#1, NAME#2, ... in sorted path order.
    """
    paths = {}
    for spec in specs:
        name, pattern = spec.split("=", 1)
        matches = sorted(glob.glob(pattern)) if glob.has_magic(pattern) else [pattern]
        if not matches:
            raise SystemExit(f"{name}: no checkpoint matches {pattern}")
        paths.setdefault(name, []).extend(matches)
    members, groups = {}, {}
    for name, found in paths.items():
        if len(found) == 1:
            members[name] = found[0]
        else:
            groups[name] = [f"{name}#{i + 1}" for i in range(len(found))]
            members.update(zip(groups[name], found))
    return members, groups


def summarize(results, groups):
    """
    {name: {view: {metric: (mean, sample std, n)}}} for each group over its members, and for each
    checkpoint outside a group as a group of one (std NaN), so every run is set against the paper.
    """
    singles = {n: [n] for n in results if not any(n in names for names in groups.values())}
    summary = {}
    for group, names in {**groups, **singles}.items():
        for view in VIEWS:
            for metric in SUMMARY_METRICS:
                values = np.array([results[name][view][metric] for name in names])
                std = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
                entry = (float(values.mean()), std, len(values))
                summary.setdefault(group, {}).setdefault(view, {})[metric] = entry
    return summary


def print_summary(summary):
    for view in VIEWS:
        print(f"\n{view} vs. the paper: mean ± std (sample std over seeds; one run has none)")
        print(f"{'':>14} {'ACC':>16} {'AUC':>16} {'AUC-PD':>16} {'CSI':>16}")
        rows = [
            (f"{g} (n={s[view]['AUC'][2]})", [s[view][m][:2] for m in SUMMARY_METRICS])
            for g, s in summary.items()
        ]
        rows.append(("paper CNN (5)", PAPER_CNN[view]))
        for label, cells in rows:
            print(f"{label:>14} " + " ".join(_cell(m, s) for m, s in cells))


def _cell(mean, std):
    return f"{mean:7.4f}         " if np.isnan(std) else f"{mean:7.4f} ± {std:6.4f}"


def load_model(path, device):
    """(model, start_filters, n_frames) for a checkpoint. Checkpoints that saved their config
    (hyper_parameters) are rebuilt from it, temporal ones included; older ones are baselines."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = {k[len("model.") :]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    start_filters = state["blk1.conv_block.0.conv.weight"].shape[0]  # width from the weights
    config = dict(ckpt.get("hyper_parameters") or {})
    if config:
        model = build_model({**config, "start_filters": start_filters})
    else:
        model = TornadoLikelihood(start_filters=start_filters)
    model.load_state_dict(state, strict=False)  # normalizer buffers are rebuilt in __init__
    return model.to(device).eval(), start_filters, config.get("n_frames", 1)


def frames_for(x, n_frames, loaded_frames):
    """The last n_frames of a batch loaded with loaded_frames frames (1 drops the time axis)."""
    if loaded_frames == 1:
        return x
    frame_keys = set(ALL_VARIABLES) | {"range_folded_mask"}
    out = dict(x)
    for k in frame_keys & set(x):
        out[k] = x[k][:, -1] if n_frames == 1 else x[k][:, -n_frames:]
    return out


def scores(probs, labels):
    if len(labels) == 0 or labels.min() == labels.max():  # metrics need both classes
        nan = float("nan")
        keys = ["AUC", "AUC_PD_ap", "AUC_PD_trapz", "CSI_max", "CSI_threshold", "ACC_max"]
        return {
            "n": int(len(labels)),
            "pos_rate": float(np.mean(labels)) if len(labels) else nan,
            **{k: nan for k in keys},
        }
    order = np.argsort(-probs, kind="stable")
    p, y = probs[order], labels[order].astype(np.int64)
    last = np.r_[np.nonzero(np.diff(p))[0], len(p) - 1]  # last index of each tied threshold
    tp = np.cumsum(y)[last].astype(float)
    fp = np.cumsum(1 - y)[last].astype(float)
    pos, neg = y.sum(), len(y) - y.sum()
    tpr, fpr = np.r_[0, tp / pos], np.r_[0, fp / neg]
    sr = tp / (tp + fp)
    rec = tp / pos
    csi = tp / (pos + fp)
    acc = (tp + neg - fp) / len(y)
    best = int(np.argmax(csi))
    return {
        "n": int(len(y)),
        "pos_rate": float(pos / len(y)),
        "AUC": float(np.trapezoid(tpr, fpr)),
        "AUC_PD_ap": float(np.sum(np.diff(np.r_[0, rec]) * sr)),
        "AUC_PD_trapz": float(np.trapezoid(np.r_[sr[0], sr], np.r_[0, rec])),
        "CSI_max": float(csi[best]),
        "CSI_threshold": float(p[last][best]),
        "ACC_max": float(max(acc.max(), neg / len(y))),  # threshold 1: predict no tornado at all
    }


def sample_years(dataset, index):
    """
    The catalog year of each sample: the cache's year directory (keyed by the catalog's
    start_time year, as query_catalog selects), or the .nc file's year folder without a cache.
    """
    if hasattr(dataset, "items"):  # CachedTornadoDataset: (year dir, row) per sample
        return np.array([int(os.path.basename(dataset.items[i][0])) for i in index], dtype=int)
    return np.array(
        [int(os.path.basename(os.path.dirname(dataset.file_list[i]))) for i in index], dtype=int
    )


def score_shard(shard, n_shards, device, paths, opts):
    """
    Score every n_shards-th sample, starting at index shard, with every checkpoint in paths
    ({name: path}) on device. Returns (sample indices, labels, categories, {name: P(tornado)},
    years). Run one per GPU (see main); shard 0 of 1 scores the whole set.

    The set is the test split by default. opts may name another: "split" (test or train),
    "subset" (all, fit or holdout) and "holdout_fraction", as the trainer passes them; the
    validation set of a val_fraction run is split "train", subset "holdout", holdout_fraction
    val_fraction.
    """
    models, frames = {}, {}
    for name, path in paths.items():
        models[name], _, frames[name] = load_model(path, device)
    loaded_frames = max(frames.values())  # one loader; each model takes the frames it needs
    dataset = (
        TornadoDataLoader()
        .get_dataloader(
            opts["data_root"],
            opts.get("split", "test"),
            opts["years"],
            subset=opts.get("subset", "all"),
            holdout_fraction=opts.get("holdout_fraction", 0.0),
            batch_size=opts["batch_size"],
            workers=0,  # only the dataset is used; the shard's loader below has the workers
            tilt_last=False,  # the model expects [batch, tilt, az, rng]
            cache_dir=opts["cache_dir"],
            n_frames=loaded_frames,
        )
        .dataset
    )
    index = np.arange(shard, len(dataset), n_shards)
    loader = DataLoader(
        Subset(dataset, index.tolist()),
        batch_size=opts["batch_size"],
        num_workers=opts["workers"],
        pin_memory=device.startswith("cuda"),
    )
    probs = {name: [] for name in models}
    labels, category = [], []
    with torch.no_grad():
        for x, y in loader:
            labels.append(y.reshape(-1).numpy())
            category.append(x["category"].reshape(-1).numpy())
            x = {
                k: (v.float() if v.is_floating_point() else v).to(device)
                for k, v in x.items()
                if torch.is_tensor(v)
            }
            for name, model in models.items():
                z = model(frames_for(x, frames[name], loaded_frames)).amax(
                    dim=(1, 2, 3)
                )  # global max pool, as LightningWrapper does
                probs[name].append(torch.sigmoid(2 * z).cpu().numpy())  # softmax([-z, z])[1]
    return (
        index,
        np.concatenate(labels),
        np.concatenate(category),
        {k: np.concatenate(v) for k, v in probs.items()},
        sample_years(dataset, index),
    )


def merge_shards(shards):
    """Put the shards' samples back in the set's order: (labels, category, {name: probs}, years)."""
    index = np.concatenate([s[0] for s in shards])
    order = np.argsort(index, kind="stable")
    labels = np.concatenate([s[1] for s in shards])[order]
    category = np.concatenate([s[2] for s in shards])[order]
    probs = {name: np.concatenate([s[3][name] for s in shards])[order] for name in shards[0][3]}
    years = np.concatenate([s[4] for s in shards])[order]
    return labels, category, probs, years


def default_devices():
    n = torch.cuda.device_count()
    return ",".join(f"cuda:{i}" for i in range(n)) if n else "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("-d", "--data-root", required=True)
    ap.add_argument("--cache-dir")
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2023)))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2, help="data loader workers per device")
    ap.add_argument(
        "--devices",
        default=default_devices(),
        help="comma-separated devices to split the test set across (default: every GPU)",
    )
    ap.add_argument(
        "--split",
        default="test",
        choices=["test", "train"],
        help="split to score (default test; the validation set is train with --subset holdout)",
    )
    ap.add_argument("--subset", default="all", choices=["all", "fit", "holdout"])
    ap.add_argument(
        "--holdout-fraction",
        type=float,
        default=0.0,
        help="the runs' val_fraction, to rebuild their held-out validation episodes",
    )
    ap.add_argument("--out", help="write metrics (JSON) and per-sample probabilities (.npz)")
    ap.add_argument("checkpoints", nargs="+", metavar="NAME=CKPT_OR_GLOB")
    args = ap.parse_args()

    members, groups = parse_checkpoints(args.checkpoints)
    for name, path in members.items():
        _, width, n_frames = load_model(path, "cpu")
        print(f"{name}: {path} (start_filters={width}, n_frames={n_frames})")
    devices = args.devices.split(",")
    opts = {
        k: getattr(args, k)
        for k in (
            "data_root",
            "years",
            "batch_size",
            "workers",
            "cache_dir",
            "split",
            "subset",
            "holdout_fraction",
        )
    }
    if (args.subset == "all") != (args.holdout_fraction == 0):
        ap.error("--subset fit/holdout needs --holdout-fraction, and the reverse")
    jobs = [(i, len(devices), dev, members, opts) for i, dev in enumerate(devices)]
    print(
        f"Scoring {args.split}/{args.subset} on {len(devices)} device(s): {', '.join(devices)}",
        flush=True,
    )
    if len(jobs) == 1:
        shards = [score_shard(*jobs[0])]
    else:
        # One process per device, each with its own loader workers. ProcessPoolExecutor's workers
        # are not daemons (multiprocessing.Pool's are, and can't start loader workers); "spawn"
        # because CUDA can't be used in forked children.
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(len(jobs), mp_context=ctx) as pool:
            shards = list(pool.map(score_shard, *zip(*jobs)))
    labels, category, probs, years = merge_shards(shards)

    results = {}
    for view, drop in VIEWS.items():
        keep = np.ones_like(labels, bool) if drop is None else category != drop
        for name, p in probs.items():
            results.setdefault(name, {})[view] = scores(p[keep], labels[keep])
    for view in VIEWS:
        first = next(iter(results.values()))[view]
        print(f"\n{view}: n={first['n']} positive rate={first['pos_rate']:.4f}")
        print(
            f"{'model':>9} {'ACC':>7} {'AUC':>7} {'PD(AP)':>7} {'PD(tr)':>7} {'CSI':>7} {'T*':>6}"
        )
        for name, r in results.items():
            m = r[view]
            print(
                f"{name:>9} {m['ACC_max']:7.4f} {m['AUC']:7.4f} {m['AUC_PD_ap']:7.4f} "
                f"{m['AUC_PD_trapz']:7.4f} {m['CSI_max']:7.4f} {m['CSI_threshold']:6.3f}"
            )
    summary = summarize(results, groups)
    if summary:
        print_summary(summary)
    if args.out:
        with open(args.out + ".json", "w") as f:
            json.dump(
                {"runs": results, "groups": groups, "summary": summary, "paths": members},
                f,
                indent=2,
            )
        np.savez(args.out + ".npz", labels=labels, category=category, years=years, **probs)


if __name__ == "__main__":
    main()
