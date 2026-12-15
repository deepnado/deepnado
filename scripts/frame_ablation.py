"""
Does a multi-frame model use the earlier frames? Score temporal checkpoints on the test split twice:
as trained ("full"), and with every earlier frame replaced by a copy of the latest one ("static":
the same storm, frozen, so nothing moves or evolves). The drop from full to static is what the
model draws from the time history. The latest frame, the coordinates and the labels are unchanged.

    python scripts/frame_ablation.py -d /opt/tornet_data --cache-dir /opt/tornet_cache \\
        --out logs/compare/t7_frame_ablation \\
        t7='logs/t7_attention_4f_10ep_identity_init_seed*/*/checkpoints/best-*.ckpt'

Writes <out>.json (each checkpoint's scores per mode and view, as compare_tornet.py) and <out>.npz
(per-sample probabilities, keys "<name>|<mode>", in the test set's order). The "full" scores
reproduce compare_tornet.py's. Splits the test set across every GPU, one process each.
"""

import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from compare_tornet import (  # noqa: E402
    VIEWS,
    default_devices,
    load_model,
    parse_checkpoints,
    scores,
)

from deepnado.common.constants import ALL_VARIABLES  # noqa: E402
from deepnado.data.loader import TornadoDataLoader  # noqa: E402

MODES = ("full", "static")


def static_history(x):
    """Every frame of [batch, time, ...] radar inputs replaced by the latest frame."""
    out = dict(x)
    for k in (set(ALL_VARIABLES) | {"range_folded_mask"}) & set(x):
        out[k] = x[k][:, -1:].expand_as(x[k]).contiguous()
    return out


def score_shard(shard, n_shards, device, paths, opts):
    """(sample indices, labels, categories, {"name|mode": P(tornado)}) for every n_shards-th
    test sample, starting at shard."""
    models = {}
    for name, path in paths.items():
        model, _, n_frames = load_model(path, device)
        if n_frames < 2:
            raise SystemExit(f"{name} is a single-frame model; nothing to ablate")
        models[name] = (model, n_frames)
    loaded = {n for _, n in models.values()}
    if len(loaded) != 1:
        raise SystemExit("give checkpoints with the same n_frames")
    dataset = (
        TornadoDataLoader()
        .get_dataloader(
            opts["data_root"],
            "test",
            opts["years"],
            batch_size=opts["batch_size"],
            workers=0,
            tilt_last=False,  # the model expects [batch, tilt, az, rng]
            cache_dir=opts["cache_dir"],
            n_frames=loaded.pop(),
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
    probs = {f"{name}|{mode}": [] for name in models for mode in MODES}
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
            inputs = {"full": x, "static": static_history(x)}
            for name, (model, _) in models.items():
                for mode in MODES:
                    z = model(inputs[mode]).amax(dim=(1, 2, 3))  # global max pool, as in training
                    probs[f"{name}|{mode}"].append(torch.sigmoid(2 * z).cpu().numpy())
    return (
        index,
        np.concatenate(labels),
        np.concatenate(category),
        {k: np.concatenate(v) for k, v in probs.items()},
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("-d", "--data-root", required=True)
    ap.add_argument("--cache-dir")
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2023)))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2, help="data loader workers per device")
    ap.add_argument("--devices", default=default_devices())
    ap.add_argument("--out", required=True, help="output prefix for .json and .npz")
    ap.add_argument("checkpoints", nargs="+", metavar="NAME=CKPT_OR_GLOB")
    args = ap.parse_args()

    members, groups = parse_checkpoints(args.checkpoints)
    for name, path in members.items():
        print(f"{name}: {path}", flush=True)
    devices = args.devices.split(",")
    opts = {
        k: getattr(args, k) for k in ("data_root", "years", "batch_size", "workers", "cache_dir")
    }
    jobs = [(i, len(devices), dev, members, opts) for i, dev in enumerate(devices)]
    if len(jobs) == 1:
        shards = [score_shard(*jobs[0])]
    else:
        ctx = multiprocessing.get_context("spawn")  # CUDA can't be used in forked children
        with ProcessPoolExecutor(len(jobs), mp_context=ctx) as pool:
            shards = list(pool.map(score_shard, *zip(*jobs)))
    order = np.argsort(np.concatenate([s[0] for s in shards]), kind="stable")
    labels = np.concatenate([s[1] for s in shards])[order]
    category = np.concatenate([s[2] for s in shards])[order]
    probs = {k: np.concatenate([s[3][k] for s in shards])[order] for k in shards[0][3]}

    results = {}
    for key, p in probs.items():
        name, mode = key.split("|")
        for view, drop in VIEWS.items():
            keep = np.ones_like(labels, bool) if drop is None else category != drop
            results.setdefault(name, {}).setdefault(mode, {})[view] = scores(p[keep], labels[keep])
    for view in VIEWS:
        print(f"\n{view}: AUC-PD full -> static (drop)")
        for name, r in results.items():
            f, s = r["full"][view]["AUC_PD_ap"], r["static"][view]["AUC_PD_ap"]
            print(f"{name:>14} {f:.4f} -> {s:.4f} ({f - s:+.4f})")
    with open(args.out + ".json", "w") as f:
        json.dump({"runs": results, "groups": groups, "paths": members}, f, indent=2)
    np.savez(args.out + ".npz", labels=labels, category=category, **probs)


if __name__ == "__main__":
    main()
