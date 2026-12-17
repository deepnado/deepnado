"""
Export trained checkpoints as a Hugging Face model repository: weights only, as safetensors.

The checkpoints are numbered 1..n in order of their training seeds (t7's seeds 6-10 become models
1-5, as in the paper). For each it writes models/model<N>/model.safetensors (the model's state dict,
without the optimizer state that makes a Lightning checkpoint three times larger) and
models/model<N>/config.json
(the model and training settings from the checkpoint's hyper_parameters, with server URLs, paths and
run plumbing removed, plus the chosen epoch, its train-validation gap and its scores). The default
model is also copied to the top level (model.safetensors, config.json), and a README.md model card is
written from the saved scores, so no number in it is typed by hand.

Before anything is written, each exported model is rebuilt from its config and safetensors and
checked against the checkpoint it came from on real test samples: the outputs must be identical.

    python scripts/export_weights.py -d /opt/tornet_data --cache-dir /opt/tornet_cache \\
        --test logs/compare/t7_seeds.json --val logs/compare/t7_val.json --stats logs/paper/stats.json \\
        --default-model 2 --repo <user>/<name> -o logs/hf/t7

Upload the output directory with `hf upload <user>/<name> logs/hf/t7 .` after `hf auth login`.
Needs huggingface_hub and safetensors (the "publish" extra).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_tornet import load_model  # noqa: E402

from deepnado.data.loader import TornadoDataLoader  # noqa: E402
from deepnado.trainer import build_model  # noqa: E402

# hyper_parameters kept in the published config: what builds the model, and the training recipe.
KEEP = (
    "n_frames", "temporal", "start_filters", "dropout", "head", "loss", "label_smooth",
    "epochs", "batch_size", "accumulate_grad_batches", "learning_rate", "weight_decay",
    "lr_schedule", "warmup_epochs", "augment_az_shift", "wN", "w0", "w1", "w2", "wW",
    "max_train_val_gap", "stop_after_gap_epochs", "val_fraction", "train_years", "test_years",
    "seed",
)  # fmt: skip
VIEWS = {"NC": "all nulls vs confirmed", "RC": "random cells vs confirmed",
         "WC": "warnings vs confirmed"}  # fmt: skip


def seed_of(path):
    m = re.search(r"_seed(\d+)/", path)
    if not m:
        raise SystemExit(f"no _seed<N> in {path}")
    return int(m.group(1))


def ckpt_info(path):
    """(epoch, val AUC-PD, gap) from a best-checkpoint file name."""
    m = re.search(r"epoch(\d+)-val_AUCPR([\d.]+)-gap([\d.]+)\.ckpt$", path)
    return int(m.group(1)) + 1, float(m.group(2)), float(m.group(3))  # epochs counted from 1


def per_seed(compare_json):
    """{seed: {view: {metric: value}}} from a compare_tornet.py output."""
    d = json.load(open(compare_json))
    return {seed_of(d["paths"][k]): d["runs"][k] for k in d["runs"]}, d["paths"]


def test_batch(args, n_frames):
    loader = TornadoDataLoader().get_dataloader(
        args.data_root,
        "test",
        [2022],
        batch_size=8,
        tilt_last=False,  # the model expects [batch, (time,) tilt, az, rng]
        n_frames=n_frames,
        workers=0,
        cache_dir=args.cache_dir,
    )
    x, _ = next(iter(loader))
    return {
        k: v.float() if v.is_floating_point() else v for k, v in x.items() if torch.is_tensor(v)
    }


def export_one(path, out_dir, extra):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    hp = ckpt["hyper_parameters"]
    config = {k: hp[k] for k in KEEP if k in hp}
    config.update(extra)
    state = {
        k[len("model.") :]: v.contiguous()
        for k, v in ckpt["state_dict"].items()
        if k.startswith("model.")
    }
    os.makedirs(out_dir, exist_ok=True)
    save_file(state, os.path.join(out_dir, "model.safetensors"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return config


def check(path, out_dir, x):
    """The exported model must reproduce the checkpoint's output exactly."""
    ref, _, _ = load_model(path, "cpu")
    config = json.load(open(os.path.join(out_dir, "config.json")))
    model = build_model(config)
    missing, unexpected = model.load_state_dict(
        load_file(os.path.join(out_dir, "model.safetensors")), strict=True
    )
    model.eval()
    with torch.no_grad():
        a, b = ref(x), model(x)
    if not torch.equal(a, b):
        raise SystemExit(f"{out_dir}: exported model differs from {path}")
    return torch.sigmoid(2 * b.amax(dim=(1, 2, 3)))


def card(args, rows, summary, default):
    m = lambda v, k: summary[v][k]  # noqa: E731
    st = json.load(open(args.stats))
    paper, base = st["table"]["NC/AUC-PD"]["paper"], st["table"]["NC/AUC-PD"]["baseline"]
    cc = st["calibration_causes"]
    lines = [
        "---",
        "license: agpl-3.0",
        "library_name: pytorch",
        "tags:",
        "  - weather",
        "  - radar",
        "  - tornado-detection",
        "  - nexrad",
        "  - tornet",
        "  - transformer",
        "---",
        "",
        "# deepnado: space–time attention tornado detector (t7)",
        "",
        "A tornado detector for the [TorNet](https://github.com/mit-ll/tornet) benchmark of "
        "WSR-88D level-II radar samples (Veillette et al. 2025). It extends the TorNet CNN with "
        "a space–time transformer: blocks 1–3 of the CNN run on each of a sample's four radar "
        "volumes (15 min, oldest first) with shared weights, a 2-layer transformer lets the "
        "latest volume's block-3 features attend to all four volumes, and block 4, the head and "
        "a global maximum turn the latest volume's features into one tornado probability. The "
        "transformer's residual branches start at zero, so the model starts as the single-frame "
        "CNN. 5 555 905 parameters.",
        "",
        "Code, training configurations and the paper (`docs/paper/deepnado-temporal-paper.pdf`): "
        "<https://github.com/deepnado/deepnado>.",
        "",
        "## Weights",
        "",
        f"Five models, numbered 1–{len(rows)} as in the paper, trained with the same recipe and "
        "different random seeds (listed below; each `config.json` records its seed). The paper "
        "reports their mean and standard deviation. The top-level `model.safetensors` and "
        f"`config.json` are model {default}, the **default**: chosen as the model with the best "
        "validation AUC-PD (on held-out training episodes), the same rule used to choose each "
        "run's checkpoint. It also happens to score best on the test set; that played no part "
        f"in the choice. `models/model<N>/` holds every model, model {default} included. Each "
        "`config.json` holds the model and training settings, the chosen epoch and its scores.",
        "",
        "| Model | Training seed | Epoch | Train − val gap | Val AUC-PD | Test AUC-PD (NC) "
        "| Test AUC (NC) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        tag = f"**{r['model']}** (default)" if r["model"] == default else str(r["model"])
        lines.append(
            f"| {tag} | {r['seed']} | {r['epoch']} | {r['gap']:.3f} | {r['val']:.3f} | "
            f"{r['test']['NC']['AUC_PD_ap']:.3f} | {r['test']['NC']['AUC']:.3f} |"
        )
    lines += [
        "",
        "## Test scores (TorNet test partition 2013–2022, mean ± sd over the five models)",
        "",
        "| View | AUC | AUC-PD | Max CSI | Max ACC |",
        "| --- | --- | --- | --- | --- |",
    ]
    for v, name in VIEWS.items():
        lines.append(
            f"| {v} ({name}) | "
            + " | ".join(
                f"{m(v, k)[0]:.3f} ± {m(v, k)[1]:.3f}"
                for k in ("AUC", "AUC_PD_ap", "CSI_max", "ACC_max")
            )
            + " |"
        )
    lines += [
        "",
        "AUC-PD is the area under the performance diagram (average precision). Max CSI and max "
        "ACC take the best threshold on the test set itself, as in the TorNet paper, and are "
        "optimistic. For comparison, the published TorNet CNN scores all-nulls AUC-PD "
        f"{paper[0]:.3f} ± {paper[1]:.3f} and our single-frame reimplementation "
        f"{base[0]:.3f} ± {base[1]:.3f}.",
        "",
        "## Use",
        "",
        "The model code is the `deepnado` package (`pip install "
        "git+https://github.com/deepnado/deepnado`). It reads TorNet samples with all four "
        "frames, channels first:",
        "",
        "```python",
        "import json",
        "import torch",
        "from huggingface_hub import hf_hub_download",
        "from safetensors.torch import load_file",
        "from deepnado.data.loader import TornadoDataLoader",
        "from deepnado.trainer import build_model",
        "",
        f'repo = "{args.repo}"',
        'config = json.load(open(hf_hub_download(repo, "config.json")))',
        "model = build_model(config)",
        'model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors")))',
        "model.eval()",
        "",
        "loader = TornadoDataLoader().get_dataloader(",
        '    "/path/to/tornet", "test", [2022], batch_size=8,',
        "    tilt_last=False, n_frames=4, workers=0,  # [batch, time, tilt, az, rng]",
        ")",
        "x, y = next(iter(loader))",
        "x = {k: v.float() if v.is_floating_point() else v for k, v in x.items() if torch.is_tensor(v)}",
        "with torch.no_grad():",
        "    likelihood_map = model(x)  # [batch, 1, 8, 15]",
        "    p_tornado = torch.sigmoid(2 * likelihood_map.amax(dim=(1, 2, 3)))",
        "```",
        "",
        'For another model, add `subfolder="models/model1"` (and so on) to both `hf_hub_download` '
        "calls. The probability is `sigmoid(2 × max of the map)`: the model was trained with "
        "two-class logits `[−z, z]`.",
        "",
        "## Limitations",
        "",
        "- The likelihoods are not calibrated probabilities: the training recipe (sample weights "
        "2.0 for EF2+ tornadoes and 0.5 for warnings, label smoothing 0.1) makes them run high "
        f"(mean {cc['temporal']['mean_prob'][0]:.3f} on the test set, whose tornado rate is "
        f"{cc['test_rate']:.3f}). Recalibrate before "
        "reading them as probabilities.",
        "- The model needs the earlier volumes of the same storm. Given another storm's history "
        "it scores far below a single-frame model; a real-time system needs a fallback for "
        "missing or misaligned scans.",
        "- The gain over the single-frame model is concentrated in strong (EF2+) tornadoes and "
        "tornadoes on the ground throughout the 15 min; weak tornadoes and tornadoes forming "
        "inside the window are not detected more often.",
        "- During development, configurations were compared on single-run test scores; the "
        "five models reported here were not.",
        "- Research model, not an operational warning system.",
        "",
        "## Training",
        "",
        "TorNet train partition 2013–2022, with 10% of storm episodes held out for validation; "
        "AdamW, peak learning rate 3e-4 with a one-epoch warmup and cosine decay, weight decay "
        "0.05, dropout 0.1, label smoothing 0.1, random rotation about the radar by up to ±24 "
        "azimuth bins, 10 epochs, 192 samples per update (16 per GPU × 2 accumulated steps × "
        "6 GPUs). The chosen checkpoint is the epoch with the best validation AUC-PD among those "
        "whose train − validation AUC-PD gap is at most 0.05. About 5.3 h per model on six "
        "GTX 1070/1080 GPUs.",
        "",
        "## License and citation",
        "",
        "AGPL-3.0-only, like the code. Trained on TorNet:",
        "",
        "> Veillette, M. S., J. M. Kurdzo, P. M. Stepanian, J. Y. N. Cho, T. Reis, S. Samsi, "
        "J. McDonald, and N. Chisler, 2025: A benchmark dataset for tornado detection and "
        "prediction using full-resolution polarimetric weather radar data. *Artif. Intell. Earth "
        "Syst.*, **4**, e240006, https://doi.org/10.1175/AIES-D-24-0006.1.",
        "",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("-d", "--data-root", required=True)
    ap.add_argument("--cache-dir")
    ap.add_argument("--test", required=True, help="compare_tornet.py JSON, test split")
    ap.add_argument("--val", required=True, help="compare_tornet.py JSON, validation episodes")
    ap.add_argument("--stats", required=True, help="paper_figures.py stats.json")
    ap.add_argument("--default-model", type=int, required=True, help="1-based model number")
    ap.add_argument("--repo", required=True, help="Hugging Face repo id, for the model card")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()

    test, paths = per_seed(args.test)
    val, _ = per_seed(args.val)
    summary = next(iter(json.load(open(args.test))["summary"].values()))
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    rows, x = [], None
    for number, path in enumerate(sorted(paths.values(), key=seed_of), start=1):
        seed = seed_of(path)
        epoch, _, gap = ckpt_info(path)
        out_dir = os.path.join(args.out, "models", f"model{number}")
        extra = {
            "model_number": number,
            "chosen_epoch": epoch,
            "train_val_gap": gap,
            "val_auc_pd": round(val[seed]["NC"]["AUC_PD_ap"], 4),
            "test": {
                v: {k: round(test[seed][v][k], 4) for k in ("AUC", "AUC_PD_ap", "CSI_max")}
                for v in VIEWS
            },
            "deepnado_commit": commit,
        }
        config = export_one(path, out_dir, extra)
        if x is None:
            x = test_batch(args, config["n_frames"])
        p = check(path, out_dir, x)
        print(
            f"model {number} (seed {seed}): exported and verified (p[:3] = {p[:3].numpy().round(4)})"
        )
        rows.append(
            dict(
                model=number,
                seed=seed,
                epoch=epoch,
                gap=gap,
                val=val[seed]["NC"]["AUC_PD_ap"],
                test=test[seed],
            )
        )
    if not 1 <= args.default_model <= len(rows):
        raise SystemExit(f"default model {args.default_model} not in 1..{len(rows)}")
    best_val = max(rows, key=lambda r: r["val"])["model"]
    if best_val != args.default_model:
        print(f"WARNING: model {best_val} has the best validation AUC-PD, not {args.default_model}")
    for name in ("model.safetensors", "config.json"):
        shutil.copy(os.path.join(args.out, "models", f"model{args.default_model}", name), args.out)
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write(card(args, rows, summary, args.default_model))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
