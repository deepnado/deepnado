# deepnado

A PyTorch / PyTorch Lightning tornado-detection model built on the
[TorNet](https://github.com/mit-ll/tornet) dataset and modeled on the TorNet CNN baseline. It
classifies NEXRAD radar samples (stored as netCDF) as tornadic or non-tornadic.

For how the system works (data pipeline, model, training and evaluation, design decisions), see the
[system design docs](docs/README.md).

## Quickstart

```bash
# 1. Clone and create a virtual environment (Python >= 3.10)
git clone <this-repo> deepnado && cd deepnado
python -m venv venv
. ./venv/bin/activate

# 2. Install the package along with the test and code-quality tools
pip install -e .[test]

# 3. Check that the install works (uses the small sample data in tests/unit/resources)
pytest

# 4. Point deepnado at your TorNet data (the folder that contains catalog.csv)
cat > .dnrc <<'EOF'
[DEEPNADO]
dataroot=/path/to/tornet_data
EOF

# 5. Copy the example training config and edit it as needed
cp src/deepnado/config/example_train_config.json my_config.json

# 6. Train
deepnado -v -c my_config.json
```

> **GPUs:** `torch` is pinned to 2.7.1 because it is the newest build that still supports Pascal
> GPUs (GTX 10-series, sm_61). Training uses DDP across every visible GPU when `devices` is `-1`.

> **MLflow:** runs are sent to the server named by `mlflow_tracking_uri` in the training config.
> The example config writes runs to a local SQLite file, `./mlflow.db` (recent MLflow versions
> reject the old `file:./mlruns` store). To use a server, set it to something
> like `http://my-mlflow-host:5000/`. If the server keeps artifacts in S3 or MinIO, also set
> `mlflow_s3_endpoint_url` and put the store's access key in `~/.aws/credentials` (never in the
> config); MLflow needs them to upload the charts, images and checkpoints.

### Getting the data

Download TorNet using the instructions in the
[mit-ll/tornet](https://github.com/mit-ll/tornet) repository. Your data root should look like this:

```
tornet_data/
├── catalog.csv
├── train/2013/*.nc ... train/2022/*.nc
└── test/2013/*.nc  ... test/2022/*.nc
```

`catalog.csv` is used to pick out files by split (`type` = `train`/`test`) and by year. The sample
in `tests/unit/resources` contains only four `test`-split files from 2020. That is enough for the
unit tests, but not for a real training run.

## Usage

```
deepnado [-h] [-v] [-d [DATAROOT]] [-l {critical,error,warn,warning,info,debug}] [-c CONFIG]
         [-s SEED]
```

| Flag | Description |
| --- | --- |
| `-c, --config` | Path to a JSON training config. Training runs only when this flag is given. |
| `-d, --dataroot` | Path to the TorNet data root. Overrides the value in `.dnrc`. |
| `-l, --loglevel` | Log level (default `critical`, which hides almost all output). |
| `-s, --seed` | Overrides the config's `seed` and appends `_seed<N>` to its `job_name`, so one config can be repeated with several seeds, each with its own MLflow run and checkpoint directory. |
| `-v, --verbose` | Sets the log level to DEBUG. |

### Data root config (`.dnrc`)

deepnado looks for a `.dnrc` INI file in the current directory first, then in your home directory.
Passing `-d` on the command line overrides whatever the file says.

```ini
[DEEPNADO]
dataroot=/opt/tornet_data
```

### Training config

See [`example_train_config.json`](src/deepnado/config/example_train_config.json). The main keys:

| Key | Meaning |
| --- | --- |
| `model` | `baseline` (the only option so far) |
| `epochs` | Optional, default 12. Passes over the training data. The full runs hold it at 12 (and `batch_size` at 32) while other settings vary. |
| `batch_size`, `nworkers` | Training-loop settings. Training samples are reshuffled every epoch. |
| `train_years`, `val_years` | Lists of years (2013–2022). The train data is read from the `train` split and the validation data from the `test` split. `val_years` isn't needed when `val_fraction` is set. |
| `val_fraction` | Optional, default 0. When set (e.g. `0.1`), validation uses that fraction of storm episodes held out from the `train` split of `train_years` instead of the `test` split. |
| `test_years` | Optional. After training, the best checkpoint is scored on the `test` split of these years and logged as `test_*` metrics. |
| `learning_rate`, `weight_decay` | AdamW settings (decoupled weight decay) |
| `lr_schedule` | Optional, default `exponential`: a per-step decay, `lr * lr_decay_rate ** (step / lr_decay_steps)` (the same as Keras `ExponentialDecay`), which needs `lr_decay_steps` and `lr_decay_rate`. `cosine` ramps the LR up linearly over `warmup_epochs` (optional, default 0), then lowers it along a half cosine to 0 at the last step. |
| `dropout` | Optional, default 0.1. Dropout rate after each block of the model. |
| `augment_az_shift` | Optional, default 0 (off). Training augmentation: shift each training sample by a random number of azimuth bins in [−N, N], as if rotating it about the radar. Validation and test are never shifted. |
| `max_train_val_gap` | Optional, default 0.05. Overfitting limit: an epoch can only be kept as the best checkpoint if its `train_AUCPR` is at most this much above `val_AUCPR`. |
| `stop_after_gap_epochs` | Optional, default 2. Stop training once the gap has been over `max_train_val_gap` this many epochs in a row; 0 never stops early. |
| `start_filters` | Optional, default 48 (the TorNet paper's width, ~4.6 M parameters). Filters in the first block of the model; each later block doubles it. |
| `seed` | Optional. Seeds Python, NumPy, torch, the data loader workers and the per-epoch shuffle, so a run can be repeated. cuDNN is still nondeterministic, so repeats are close, not identical. |
| `loss` | `cce`, `hinge`, or `mae` |
| `label_smooth` | Label smoothing for `cce` |
| `head` | `maxpool` |
| `wN`, `w0`, `w1`, `w2`, `wW` | Sample weights for null, EF0, EF1, EF2+ and warning samples. They scale the training loss (`mean(w * loss)`, `cce` only); validation is unweighted. |
| `cache_dir` | Optional. Read samples from a cache built by `deepnado-cache` instead of the `.nc` files (see below). |
| `mlflow_name`, `job_name`, `log_dir` | Experiment tracking: MLflow experiment, run name, and the local directory for checkpoints |
| `mlflow_tracking_uri` | Optional. Where MLflow sends runs, e.g. `http://host:5000/` or `sqlite:///mlflow.db`. If you leave it out, MLflow uses `$MLFLOW_TRACKING_URI`, or `./mlruns` when that isn't set. |
| `mlflow_s3_endpoint_url` | Optional. S3/MinIO endpoint for MLflow artifact uploads, e.g. `http://host:9000`. Sets `$MLFLOW_S3_ENDPOINT_URL` unless it's already set. |
| `log_visuals` | Optional, default `true`. Log charts and radar images to MLflow (see below). |
| `mlflow_log_checkpoints` | Optional, default `true`. Upload the best and last checkpoints to MLflow when training ends. |
| `save_every_epoch` | Optional, default `false`. Also keep a checkpoint of every epoch (`epochNN.ckpt`, ~67 MB each, uploaded to MLflow as saved), for `scripts/epoch_curve.py`. |
| `devices` | `-1` uses every available device; a list such as `[0, 1]` picks specific GPUs |

Everything is logged to MLflow. Each epoch logs loss, AUC, AUCPR, accuracy, precision, recall,
F1, positive rate and mean predicted probability for `train_` and `val_`, plus the learning rate.

With `log_visuals` on (the default), each validation epoch also logs images, with the epoch as the
step so the MLflow UI can scrub through them: precision-recall and ROC curves, score histograms
by sample type (TOR/WRN/NUL), recall by EF rating, a calibration plot, a confusion matrix, the
worst false alarms and misses, and a fixed gallery of validation samples showing reflectivity,
velocity and the model's per-cell tornado probability. The final test pass logs the same charts
and worst cases with a `test_` prefix.

### Checkpoints and honest test scores

Each run keeps two checkpoints under `<log_dir>/<job_name>/<mlflow run id>/checkpoints/`: the best
epoch (`best-epochNN-val_AUCPR0.xxxx-gap0.xxx.ckpt`) and the final epoch (`last.ckpt`, for
resuming). The best epoch is the one with the highest `val_AUCPR` among the epochs where the model
isn't overfitting, that is, where `train_AUCPR` is at most `max_train_val_gap` (default 0.05) above
`val_AUCPR`. If no epoch qualifies, the best over-limit epoch is kept and the run warns. AUCPR is
used rather than AUC because tornadoes are only ~6% of samples. The gap is logged every epoch
(`train_val_gap`), and MLflow records the chosen checkpoint (`best_checkpoint`, `best_epoch` and
`gap_limit_met` tags, `best_val_AUCPR` and `best_train_val_gap` metrics). Both checkpoints are
uploaded to the run's artifacts when training ends (`mlflow_log_checkpoints`). With
`save_every_epoch`, every epoch's checkpoint is kept too, and `scripts/epoch_curve.py` scores each
one on the test and validation sets and plots score against epoch.

To save time, training stops early once the gap has been over the limit for
`stop_after_gap_epochs` epochs in a row (default 2; 0 turns it off). The best within-limit
checkpoint is still tested, and the stopping epoch is recorded in the `stopped_on_gap_epoch` tag.
An early stop means the config needs more regularization.

Picking the best epoch by a validation score makes that score optimistic, so it shouldn't be the
number you report. For an unbiased estimate, validate on held-out training data and test on the
`test` split:

```json
"train_years": [2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020],
"val_fraction": 0.1,
"test_years": [2021, 2022]
```

The holdout is made of whole storm episodes (`episode_id`), not individual samples, because samples
from one episode are minutes apart and nearly identical. Each episode's side is fixed by a hash of
its id, so it doesn't change between runs or when you change `train_years`. The `test_*` metrics
from the final pass are the ones to report. Without `val_fraction`, validation uses the `test` split
as before, and `test_*` on the same years is just as optimistic as `val_*`.

### Faster data loading: the sample cache

TorNet `.nc` files are zlib-compressed, and decompressing them takes ~35–50 ms of CPU per sample.
On a 4-core CPU feeding several GPUs, that leaves the GPUs waiting. `deepnado-cache` converts the
samples once into uncompressed, memory-mapped float16 arrays (lossless for TorNet values), which
roughly doubled training throughput on a 6-GPU machine.

```bash
# Cache the years you train and validate on (train split for train_years, test split for val_years)
deepnado-cache -d /path/to/tornet_data -o /path/to/tornet_cache --split train --years 2016 2017 2018 2019 2020
deepnado-cache -d /path/to/tornet_data -o /path/to/tornet_cache --split test --years 2021 2022
```

Then add `"cache_dir": "/path/to/tornet_cache"` to the training config. The cache takes about
0.75 MB per sample (68 GB for train 2016–2020 plus test 2021–2022), and years that are already
complete are skipped. Use `-j` to set the number
of worker processes (the default is the CPU count). If a requested year isn't cached, training stops
with an error that gives the command to build it.

`--frames 4` also stores the three earlier frames of each sample beside the last one
(`radar_prev.npy`, `mask_prev.npy`, `meta_prev.npz`, `PREV_COMPLETE`), for the temporal model
(`n_frames` > 1). That takes 3× the space of the last frame (~426 GB more for all years); the
last-frame files are left as they are, and 1-frame training reads only them.

## Temporal models

Setting `"n_frames": 2`–`4` in a training config feeds the model the last N radar frames of each
sample (5 minutes apart) instead of only the latest. The label is still the latest frame's. Three
architectures are implemented, chosen by `temporal.fusion`:

- `"attention"` (CNN + transformer): the baseline's blocks 1–3 run on every frame with shared
  weights, a 2-layer transformer attends across all frames and positions of the block-3 feature
  maps, and the latest frame's features go on through block 4 and the head.
  `attention_identity_init` (default false, as in t1–t6) starts the transformer as the identity,
  so the model starts as the baseline on the latest frame; use it for new runs.
- `"conv3d"` ((2+1)D convolution): in blocks 1–2, every 3×3 layer runs on each frame and is followed
  by a convolution across the frames (starting as a pass-through); a 1×1 convolution then merges
  the frames, and blocks 3–4 and the head run as in the baseline. It takes no other keys.
- `"early"` (early fusion): the frames are stacked as input channels (14 per frame), so block 1's
  first convolution reads all of them; the rest is the baseline. It takes no other keys. (Run as
  the t9 control, then dropped; not used in the paper.)

`"attention"` also runs with `"n_frames": 1`: the transformer then attends over the latest frame's
tokens only. That is the control with the transformer but no history (t8); every other fusion needs
`n_frames` > 1, and with no `temporal` block `n_frames` 1 is the baseline.

```json
"n_frames": 4,
"temporal": {"fusion": "attention", "attention_layers": 2, "attention_heads": 4,
             "attention_dropout": 0.1, "attention_identity_init": true},
"batch_size": 16,
"accumulate_grad_batches": 2
```

It needs the earlier frames cached (`deepnado-cache --frames 4`), and at 4 frames it fits an 8 GB
GPU at batch 16, so use `accumulate_grad_batches: 2` to keep 32 samples per weight update.
Both arms need batch 16 × 2. `config/attention_e2e_config.json` is a quick check on 2020. The
design, and the other architectures planned beside them, are in `docs/temporal_model/`.

## Repository layout

```
deepnado/
├── config/                       # dev and smoke-test training configs
│   ├── baseline/                 # baseline full-run configs, one vN_<description>.json per run, and an index
│   └── temporal/                 # temporal full-run configs, one tN_<description>.json per run, and an index
├── docs/                         # system design docs, latest results (start at docs/README.md)
│   ├── baseline/                 # PDF report: the single-frame baseline vs. the TorNet paper
│   ├── hardware/                 # training machines: test rig inventory, power caps
│   ├── paper/                    # the academic paper: TorNet CNN, our baseline, the temporal model
│   ├── temporal_model/           # design of the multi-frame (temporal) model
│   └── references/               # papers the results are compared against (TorNet, AIES 2025)
├── logs/                         # local checkpoints (log_dir "./logs"); gitignored
├── src/deepnado/
│   ├── deepnado.py               # CLI entry point (deepnado)
│   ├── trainer.py                # LightningWrapper, config validation, train()
│   ├── visuals.py                # charts and radar images logged to MLflow (MlflowVisuals)
│   ├── common/constants.py       # radar variables, normalization ranges, log levels
│   ├── config/                   # CLI parser, .dnrc reader, example_train_config.json
│   ├── data/
│   │   ├── dataset.py            # TornadoDataset: reads one TorNet .nc file (netCDF4)
│   │   ├── cache.py              # deepnado-cache: build/read the uncompressed sample cache
│   │   ├── loader.py             # TornadoDataLoader: transform pipeline + torch DataLoader
│   │   ├── preprocess.py         # coordinates, sample weights and other preprocessing helpers
│   │   └── utils.py              # catalog queries and the held-out episode split
│   ├── models/
│   │   ├── baseline.py           # TornadoLikelihood (VGG-style CoordConv CNN)
│   │   ├── temporal.py           # multi-frame models: AttentionFusion, Conv3dFusion
│   │   └── coordconv.py          # vendored from mit-ll/tornet
│   └── plotting/                 # polar radar plots and colormaps
├── tests/unit/                   # pytest suite; sample data in tests/unit/resources
├── scripts/                      # developer scratch scripts (not packaged)
│   ├── run_detached.sh           # run a long job detached, log to logs/runs/
│   ├── compare_tornet.py         # score checkpoints with the TorNet paper's metrics and views
│   ├── epoch_curve.py            # score every epoch of a run on test and validation; plot it
│   ├── seed_curves.py            # several seeds by epoch: the gap of each, and their AUCPR
│   ├── baseline_report.py        # multi-seed baseline vs. the paper, as a PDF
│   ├── paper_plots.py            # a seed group vs. the paper: metric grid, PR curves, by epoch
│   ├── temporal_report.py        # multi-seed temporal run vs. the paper, as a PDF
│   ├── frame_ablation.py         # temporal checkpoints scored with real, frozen, reversed, other storms' history
│   ├── paper_figures.py          # figures and statistics for the paper (no GPU)
│   ├── score_reference.py        # the TorNet authors' released CNN, scored with our pipeline
│   ├── init_scale.py             # how much the transformer changes the CNN features at init
│   ├── temporal_paper.py         # the academic paper as a two-column PDF
│   ├── export_weights.py         # trained seeds as a Hugging Face repo (safetensors + model card)
│   └── gpu_telemetry.sh          # log GPU power/temp and system health to logs/telemetry/
├── pyproject.toml, setup.py, requirements.txt, VERSION.txt
├── CLAUDE.md                     # guidance for Claude Code
└── README.md
```

## Development

```bash
pip install -e .[test]        # pytest, black, flake8, coverage, pre-commit
pip install -e .[plotting]    # PyQt5 for interactive plots
pip install -e .[report]      # reportlab, scipy for scripts/baseline_report.py, temporal_report.py, temporal_paper.py
pip install -e .[reference]   # h5py for scripts/score_reference.py (the released TorNet CNN)
pip install -e .[publish]     # huggingface_hub, safetensors for scripts/export_weights.py
pre-commit install            # run black + flake8 on every commit

pytest                        # run the tests
pytest --cov=deepnado         # run the tests with coverage
black . --config=pyproject.toml
flake8 . --config=.flake8
```

### Scripts

The `scripts/` folder is not part of the installed package. Developers use it to try out ideas
before they move into the CLI. For example, `python scripts/plot_example.py` plots a sample radar
image (it needs the `plotting` extra and `matplotlib`). See the [scripts README](scripts/README.md).

For long training runs, start the job with `scripts/run_detached.sh <name> deepnado -v -c <config>`.
It keeps running if the SSH or Claude Code session ends, and logs to `logs/runs/` instead of `/tmp`.
`scripts/gpu_telemetry.sh` records GPU temperature and power draw, plus CPU temperature, memory and
swap, every 10 s to `logs/telemetry/`, so the readings before a crash survive it
(`scripts/gpu_telemetry.sh stop` ends it). On the test rig, cap the GPUs' power before a multi-GPU
run; see [Hardware](docs/hardware/test-rig.md#power).

## Reference

1. TorNet: https://github.com/mit-ll/tornet

## License

AGPL-3.0-only. See [LICENSE](LICENSE); the package metadata declares it too. `src/deepnado/models/coordconv.py` is vendored from mit-ll/tornet
and keeps its original notice.
