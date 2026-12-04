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

Views, as in the paper: NC (all nulls vs. confirmed), RC (random nulls only), WC (warnings only).
Positives are samples whose label is tornadic. The script prints each view's positive rate, which
must match the paper's NoTornado AUC-PD (0.0633, 0.0959, 0.1568) for the views to be the same.
"""

import argparse
import glob
import json

import numpy as np
import torch

from deepnado.common.constants import ALL_VARIABLES
from deepnado.data.loader import TornadoDataLoader
from deepnado.models.baseline import TornadoLikelihood
from deepnado.trainer import build_model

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
    """{group: {view: {metric: (mean, sample std, n)}}} over each group's members."""
    summary = {}
    for group, names in groups.items():
        for view in VIEWS:
            for metric in SUMMARY_METRICS:
                values = np.array([results[name][view][metric] for name in names])
                std = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
                entry = (float(values.mean()), std, len(values))
                summary.setdefault(group, {}).setdefault(view, {})[metric] = entry
    return summary


def print_summary(summary):
    for view in VIEWS:
        print(f"\n{view} summary: mean ± std (sample std over seeds)")
        print(f"{'':>10} {'ACC':>16} {'AUC':>16} {'AUC-PD':>16} {'CSI':>16}")
        rows = [
            (f"{g} (n={s[view]['AUC'][2]})", [s[view][m][:2] for m in SUMMARY_METRICS])
            for g, s in summary.items()
        ]
        rows.append(("paper CNN", PAPER_CNN[view]))
        for label, cells in rows:
            print(f"{label:>10} " + " ".join(f"{m:7.4f} ± {s:6.4f}" for m, s in cells))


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("-d", "--data-root", required=True)
    ap.add_argument("--cache-dir")
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2023)))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", help="write metrics (JSON) and per-sample probabilities (.npz)")
    ap.add_argument("checkpoints", nargs="+", metavar="NAME=CKPT_OR_GLOB")
    args = ap.parse_args()

    members, groups = parse_checkpoints(args.checkpoints)
    models, frames = {}, {}
    for name, path in members.items():
        models[name], width, frames[name] = load_model(path, args.device)
        print(f"{name}: {path} (start_filters={width}, n_frames={frames[name]})")
    loaded_frames = max(frames.values())  # one loader; each model takes the frames it needs

    loader = TornadoDataLoader().get_dataloader(
        args.data_root,
        "test",
        args.years,
        batch_size=args.batch_size,
        workers=args.workers,
        tilt_last=False,  # the model expects [batch, tilt, az, rng]
        cache_dir=args.cache_dir,
        n_frames=loaded_frames,
    )
    probs = {name: [] for name in models}
    labels, category = [], []
    with torch.no_grad():
        for x, y in loader:
            labels.append(y.reshape(-1).numpy())
            category.append(x["category"].reshape(-1).numpy())
            x = {
                k: (v.float() if v.is_floating_point() else v).to(args.device)
                for k, v in x.items()
                if torch.is_tensor(v)
            }
            for name, model in models.items():
                z = model(frames_for(x, frames[name], loaded_frames)).amax(
                    dim=(1, 2, 3)
                )  # global max pool, as LightningWrapper does
                probs[name].append(torch.sigmoid(2 * z).cpu().numpy())  # softmax([-z, z])[1]
    labels, category = np.concatenate(labels), np.concatenate(category)
    probs = {k: np.concatenate(v) for k, v in probs.items()}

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
        np.savez(args.out + ".npz", labels=labels, category=category, **probs)


if __name__ == "__main__":
    main()
