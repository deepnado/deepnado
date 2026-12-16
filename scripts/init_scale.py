"""
How much does the attention model's transformer change the CNN features at initialization?

For each seed, builds the attention model (4 frames, 48 filters) twice, with the default
initialization (t1-t6) and with the identity initialization (t7), runs a batch of real test samples
through blocks 1-3 and the transformer in eval mode, and compares what reaches block 4 (the latest
frame's tokens after the transformer) with the latest frame's block-3 CNN features F:

- update ratio: ||out - F|| / ||F|| per token, the size of what the transformer adds (with the
  default model's final LayerNorm, out is the normalized stream);
- cosine: cos(out, F) per token, how much of the CNN's signal survives in direction;
- update ratio before norm: the same ratio for the residual stream before the default model's
  final LayerNorm (equal to the update ratio when there is no final norm).

    python scripts/init_scale.py -d /opt/tornet_data --cache-dir /opt/tornet_cache \
        --out logs/paper/init_scale.json

CPU is enough (a few dozen samples). Writes the per-seed medians and their mean as JSON.
"""

import argparse
import json

import numpy as np
import pytorch_lightning as pl
import torch

from deepnado.data.loader import TornadoDataLoader
from deepnado.models.temporal import FUSION_BLOCK, AttentionFusion


def measure(model, x):
    """(update ratio, cosine) per latest-frame token, at initialization."""
    model.eval()
    with torch.no_grad():
        s = model.stack_inputs(x)
        b, t = s.shape[:2]
        c = x["coordinates"]
        cf = c.unsqueeze(1).expand(b, t, *c.shape[1:]).reshape(b * t, *c.shape[1:])
        f, _ = model.encode(s.reshape(b * t, *s.shape[2:]), cf, upto_block=FUSION_BLOCK)
        _, w, h, wd = f.shape
        tokens = f.reshape(b, t, w, h, wd).permute(0, 1, 3, 4, 2)
        cnn = tokens[:, -1].reshape(b, h * wd, w)  # the latest frame's CNN features
        z = (tokens + model.time_embedding[None, :, None, None, :]).reshape(b, t * h * wd, w)
        for layer in model.transformer.layers:  # the residual stream, before any final norm
            z = layer(z)
        pre = z.reshape(b, t, h * wd, w)[:, -1]
        out = model.transformer.norm(z) if model.transformer.norm is not None else z
        out = out.reshape(b, t, h * wd, w)[:, -1]
    keep = cnn.norm(dim=-1) > 0  # tokens with no CNN signal have no direction to keep

    def ratio(a):
        return ((a - cnn).norm(dim=-1) / cnn.norm(dim=-1).clamp_min(1e-12))[keep].numpy()

    cos = torch.nn.functional.cosine_similarity(out, cnn, dim=-1)[keep].numpy()
    return ratio(out), cos, ratio(pre)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("-d", "--data-root", required=True)
    ap.add_argument("--cache-dir")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    loader = TornadoDataLoader().get_dataloader(
        args.data_root,
        "test",
        list(range(2013, 2023)),
        batch_size=args.samples,
        workers=0,
        tilt_last=False,
        cache_dir=args.cache_dir,
        n_frames=4,
    )
    x, _ = next(iter(loader))
    x = {k: v.float() for k, v in x.items() if torch.is_tensor(v) and v.is_floating_point()}
    result = {}
    for init in ("default", "identity"):
        per_seed = []
        for seed in args.seeds:
            pl.seed_everything(seed, verbose=False)
            model = AttentionFusion(
                n_frames=4, start_filters=48, attention_identity_init=(init == "identity")
            )
            ratio, cos, pre = measure(model, x)
            per_seed.append(
                {
                    "seed": seed,
                    "update_ratio": float(np.median(ratio)),
                    "cosine": float(np.median(cos)),
                    "update_ratio_before_norm": float(np.median(pre)),
                }
            )
        result[init] = {
            "per_seed": per_seed,
            "update_ratio": [
                float(np.min([s["update_ratio"] for s in per_seed])),
                float(np.max([s["update_ratio"] for s in per_seed])),
            ],
            "cosine": [
                float(np.min([s["cosine"] for s in per_seed])),
                float(np.max([s["cosine"] for s in per_seed])),
            ],
        }
        print(init, json.dumps(result[init]["update_ratio"]), json.dumps(result[init]["cosine"]))
    result["samples"] = args.samples
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
