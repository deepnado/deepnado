"""
Does a multi-frame model use the earlier frames, and does it need this storm's own history? Score
temporal checkpoints on the test split as trained ("full") and with the earlier frames (all but
the latest) replaced in three ways:

- "static": copies of the latest frame (the same storm, frozen: nothing moves or evolves). An input
  the model never saw in training, so a drop mixes "lost the history" with "out of distribution".
- "reversed": the real earlier frames in reverse order (frames 3, 2, 1, then the latest). Real
  radar data of this storm, but its evolution runs backwards.
- "other": the earlier frames of another test sample, drawn at random from a different storm
  episode whatever its category. Realistic history of the wrong storm, carrying no information
  about this sample's label.
- "other_same": as "other", but the donor has the same category (tornado, warning or random
  cell). Not an ablation: the donor's history now carries the label (a tornadic sample gets
  another tornado's earlier frames), so a rise over "full" shows how much label information the
  model reads from earlier frames.

The latest frame, the coordinates and the labels are unchanged in every mode. A model that uses the
storm's own history loses skill under "other"; one that merely needs plausible-looking earlier
frames does not.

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
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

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
from deepnado.data.utils import query_catalog  # noqa: E402

MODES = ("full", "static", "reversed", "other", "other_same")
FRAME_KEYS = set(ALL_VARIABLES) | {"range_folded_mask"}
DONOR_PREFIX = "donor_"  # the "other" donor's frames
SAME_PREFIX = "samecat_"  # the "other_same" donor's frames
DONOR_PREFIXES = (DONOR_PREFIX, SAME_PREFIX)


def static_history(x):
    """Every frame of [batch, time, ...] radar inputs replaced by the latest frame."""
    out = dict(x)
    for k in (set(ALL_VARIABLES) | {"range_folded_mask"}) & set(x):
        out[k] = x[k][:, -1:].expand_as(x[k]).contiguous()
    return out


def reversed_history(x):
    """The earlier frames in reverse order; the latest frame stays last."""
    out = dict(x)
    for k in FRAME_KEYS & set(x):
        t = x[k].shape[1]
        out[k] = x[k][:, list(range(t - 2, -1, -1)) + [t - 1]]
    return out


def without_donors(x):
    return {k: v for k, v in x.items() if not k.startswith(DONOR_PREFIXES)}


def other_history(x, prefix=DONOR_PREFIX):
    """The earlier frames of each sample's donor (loaded as <prefix><key>), then its own latest."""
    out = without_donors(x)
    for k in FRAME_KEYS & set(out):
        out[k] = torch.cat([x[prefix + k][:, :-1], x[k][:, -1:]], dim=1)
    return out


def pick_donors(category, episode, seed=0):
    """
    For each sample, another sample of the same category from a different storm episode (so the
    earlier frames come from an unrelated storm). Pass one category for all to ignore it.
    Deterministic for a seed.
    """
    rng = np.random.default_rng(seed)
    donors = np.empty(len(category), dtype=int)
    for c in np.unique(category):
        idx = np.flatnonzero(category == c)
        perm = rng.permutation(idx)
        for _ in range(100):  # re-draw the few that landed on their own episode
            same = np.flatnonzero(episode[perm] == episode[idx])
            if not len(same):
                break
            for a in same:  # one swap at a time, so the result stays a permutation
                b = rng.integers(len(idx))
                perm[a], perm[b] = perm[b], perm[a]
        else:
            raise RuntimeError(f"could not find other-episode donors for category {c}")
        donors[idx] = perm
    return donors


class WithDonor(Dataset):
    """Samples index[j] of dataset, with the frames of sample donors[prefix][index[j]] added as
    <prefix><key> for every prefix in donors ({prefix: donor index per sample})."""

    def __init__(self, dataset, index, donors):
        self.dataset, self.index, self.donors = dataset, index, donors

    def __len__(self):
        return len(self.index)

    def __getitem__(self, j):
        i = int(self.index[j])
        x, y = self.dataset[i]
        x = dict(x)
        for prefix, donors in self.donors.items():
            dx, _ = self.dataset[int(donors[i])]
            for k in FRAME_KEYS & set(dx):
                x[prefix + k] = dx[k]
        return x, y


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
        WithDonor(dataset, index, opts["donors"]),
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
            full = without_donors(x)
            inputs = {
                "full": full,
                "static": static_history(full),
                "reversed": reversed_history(full),
                "other": other_history(x, DONOR_PREFIX),
                "other_same": other_history(x, SAME_PREFIX),
            }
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
    # The test set in the loader's order (query_catalog, random_state 1234), for the donors.
    cat = pd.read_csv(os.path.join(args.data_root, "catalog.csv"), parse_dates=["start_time"])
    files = query_catalog(args.data_root, "test", args.years, 1234, catalog=cat)
    rows = cat.set_index("filename").loc[[os.path.relpath(f, args.data_root) for f in files]]
    episode = rows.episode_id.values
    opts["donors"] = {
        DONOR_PREFIX: pick_donors(np.zeros(len(rows), int), episode),
        SAME_PREFIX: pick_donors(rows.category.values, episode),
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
        print(f"\n{view}: AUC-PD full, then each ablation (drop)")
        for name, r in results.items():
            f = r["full"][view]["AUC_PD_ap"]
            drops = "  ".join(
                f"{m} {r[m][view]['AUC_PD_ap']:.4f} ({f - r[m][view]['AUC_PD_ap']:+.4f})"
                for m in MODES[1:]
            )
            print(f"{name:>14} full {f:.4f}  {drops}")
    with open(args.out + ".json", "w") as f:
        json.dump({"runs": results, "groups": groups, "paths": members}, f, indent=2)
    np.savez(args.out + ".npz", labels=labels, category=category, **probs)


if __name__ == "__main__":
    main()
