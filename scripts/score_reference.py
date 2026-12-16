"""
Score the TorNet reference CNN's released weights with deepnado's own data pipeline and metrics.

The TorNet authors released one trained CNN (Keras 3, tornet-ml/tornado_detector_baseline_v1 on
Hugging Face, file tornado_detector_baseline.keras). Its layers match deepnado's TornadoLikelihood
one for one, so this script copies the Keras weights into a TornadoLikelihood and scores the test
split exactly as scripts/compare_tornet.py scores deepnado checkpoints. That checks two things at
once: that our metric code reproduces the published numbers for their own model, and whether our
Brier skill score matches theirs (0.314).

    curl -L -o ref.keras \
        https://huggingface.co/tornet-ml/tornado_detector_baseline_v1/resolve/main/\
tornado_detector_baseline.keras
    python scripts/score_reference.py -d /opt/tornet_data --cache-dir /opt/tornet_cache \
        --keras ref.keras --out logs/compare/reference

The .keras file is a zip of config.json and model.weights.h5; only those are read (json and h5py,
no code from the file is run). Differences the conversion has to respect:
- Normalization: the reference maps each variable to [-1, 1], (x - mid) / half-range, with the
  same min/max constants deepnado maps to [0, 1]. The Keras Normalization layers' mean and
  variance are copied into the model's normalizers.
- Output: the reference's likelihood is sigmoid(max of the map); deepnado's 2-class head gives
  sigmoid(2 * max). Ranking metrics don't care; the Brier score does, so sigmoid(z) is used here.
- Kernels: Keras stores [kh, kw, in, out]; torch wants [out, in, kh, kw]. CoordConv concatenates
  the image channels, then the coordinates, in both.

Writes <out>.json (metrics per view, Brier skill score) and <out>.npz (labels, category, years
and the probabilities as "reference", in the order of compare_tornet's .npz files).
Needs h5py (the "reference" extra).
"""

import argparse
import json
import os
import sys
import zipfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_tornet import VIEWS, sample_years, scores  # noqa: E402

from deepnado.common.constants import ALL_VARIABLES  # noqa: E402
from deepnado.data.loader import TornadoDataLoader  # noqa: E402
from deepnado.models.baseline import NormalizeVariable, TornadoLikelihood  # noqa: E402

TRAIN_TORNADO_RATE = 11866 / 171666  # the BSS climatology, as the reference paper defines it


def read_keras(path):
    """(config dict, {h5 dataset path: array}) from a Keras 3 .keras zip."""
    import h5py

    with zipfile.ZipFile(path) as z:
        config = json.loads(z.read("config.json"))
        tmp = os.path.join(os.path.dirname(os.path.abspath(path)), ".ref_weights.h5")
        with open(tmp, "wb") as f:
            f.write(z.read("model.weights.h5"))
    weights = {}
    with h5py.File(tmp, "r") as h5:
        h5.visititems(
            lambda n, o: weights.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None
        )
    os.remove(tmp)
    return config, weights


def _index(name, base):
    """Creation order of a Keras layer named base, base_1, base_2, ... (base alone is 0)."""
    suffix = name[len(base) :]
    return 0 if not suffix else int(suffix.lstrip("_"))


def convert(config, weights):
    """A TornadoLikelihood (eval mode) holding the reference's weights and normalization."""
    model = TornadoLikelihood(start_filters=48, drop_rate=0.0)
    layers = {L["name"]: L for L in config["config"]["layers"]}
    for v in ALL_VARIABLES:
        cfg = layers[f"Normalize_{v}"]["config"]
        mean, var = float(cfg["mean"][0]), float(cfg["variance"][0])
        model.input_norm_layers[v] = NormalizeVariable(1 / np.sqrt(var), mean)

    def grouped(base):
        names = {n.split("/")[1] for n in weights if n.split("/")[1].rstrip("_0123456789") == base}
        return sorted(names, key=lambda n: _index(n, base))

    convs = grouped("coord_conv2d")
    torch_convs = [layer.conv for blk in model.blocks for layer in blk.conv_block]
    heads = grouped("conv2d")
    torch_heads = [model.head[0], model.head[2], model.conv_out]
    assert len(convs) == len(torch_convs) == 10 and len(heads) == 3, (convs, heads)
    pairs = [(f"layers/{n}/conv/vars", t) for n, t in zip(convs, torch_convs)]
    pairs += [(f"layers/{n}/vars", t) for n, t in zip(heads, torch_heads)]
    with torch.no_grad():
        for prefix, conv in pairs:
            kernel = torch.from_numpy(weights[f"{prefix}/0"]).permute(3, 2, 0, 1)
            assert kernel.shape == conv.weight.shape, (prefix, kernel.shape, conv.weight.shape)
            conv.weight.copy_(kernel)
            conv.bias.copy_(torch.from_numpy(weights[f"{prefix}/1"]))
    return model.eval()


def brier_skill(probs, labels, climatology=TRAIN_TORNADO_RATE):
    bs = np.mean((probs - labels) ** 2)
    ref = np.mean((climatology - labels) ** 2)
    return float(1 - bs / ref)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("-d", "--data-root", required=True)
    ap.add_argument("--cache-dir")
    ap.add_argument("--keras", required=True, help="tornado_detector_baseline.keras")
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2013, 2023)))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (device cpu)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    model = convert(*read_keras(args.keras)).to(args.device)
    loader = TornadoDataLoader().get_dataloader(
        args.data_root,
        "test",
        args.years,
        batch_size=args.batch_size,
        workers=args.workers,
        tilt_last=False,
        cache_dir=args.cache_dir,
    )
    probs, labels, category = [], [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            labels.append(y.reshape(-1).numpy())
            category.append(x["category"].reshape(-1).numpy())
            x = {k: v.float().to(args.device) for k, v in x.items() if torch.is_tensor(v)}
            z = model(x).amax(dim=(1, 2, 3))
            probs.append(torch.sigmoid(z).cpu().numpy())  # the reference's sigmoid(max logit)
            if i % 50 == 0:
                print(f"batch {i}/{len(loader)}", flush=True)
    probs, labels, category = map(np.concatenate, (probs, labels, category))
    years = sample_years(loader.dataset, np.arange(len(labels)))

    results = {}
    for view, drop in VIEWS.items():
        keep = np.ones_like(labels, bool) if drop is None else category != drop
        results[view] = scores(probs[keep], labels[keep])
        print(view, {k: round(v, 4) for k, v in results[view].items()})
    bss = brier_skill(probs, labels.astype(float))
    print(f"Brier skill score (NC, vs. the training tornado rate): {bss:.3f}")
    with open(args.out + ".json", "w") as f:
        json.dump({"runs": {"reference": results}, "bss_nc": bss, "keras": args.keras}, f, indent=2)
    np.savez(args.out + ".npz", labels=labels, category=category, years=years, reference=probs)


if __name__ == "__main__":
    main()
