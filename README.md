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
```

| Flag | Description |
| --- | --- |
| `-c, --config` | Path to a JSON training config. Training runs only when this flag is given. |
| `-d, --dataroot` | Path to the TorNet data root. Overrides the value in `.dnrc`. |
| `-l, --loglevel` | Log level (default `critical`, which hides almost all output). |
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
| `epochs`, `batch_size`, `nworkers` | Training-loop settings. Training samples are reshuffled every epoch. |
| `train_years`, `val_years` | Lists of years (2013–2022). The train data is read from the `train` split and the validation data from the `test` split. `val_years` isn't needed when `val_fraction` is set. |
| `val_fraction` | Optional, default 0. When set (e.g. `0.1`), validation uses that fraction of storm episodes held out from the `train` split of `train_years` instead of the `test` split. |
| `test_years` | Optional. After training, the best checkpoint is scored on the `test` split of these years and logged as `test_*` metrics. |
| `learning_rate`, `weight_decay` | AdamW settings (decoupled weight decay) |
| `lr_schedule` | Optional, default `exponential`: a per-step decay, `lr * lr_decay_rate ** (step / lr_decay_steps)` (the same as Keras `ExponentialDecay`), which needs `lr_decay_steps` and `lr_decay_rate`. `cosine` ramps the LR up linearly over `warmup_epochs` (optional, default 0), then lowers it along a half cosine to 0 at the last step. |
| `dropout` | Optional, default 0.1. Dropout rate after each block of the model. |
| `augment_az_shift` | Optional, default 0 (off). Training augmentation: shift each training sample by a random number of azimuth bins in [−N, N], as if rotating it about the radar. Validation and test are never shifted. |
| `start_filters` | Optional, default 64. Filters in the first block of the model; each later block doubles it. |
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

Each run keeps two checkpoints under `<log_dir>/<job_name>/<mlflow run id>/checkpoints/`: the epoch with
the best `val_AUCPR` (`best-epochNN-val_AUCPR0.xxxx.ckpt`) and the final epoch (`last.ckpt`, for
resuming). AUCPR is used rather than AUC because tornadoes are only ~6% of samples. The best
checkpoint's path and score are recorded in MLflow (`best_checkpoint` tag, `best_val_AUCPR`), and
both checkpoints are uploaded to the run's artifacts when training ends (`mlflow_log_checkpoints`).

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

## Repository layout

```
deepnado/
├── config/                       # training configs used for test runs; new configs go here
├── docs/                         # system design docs, latest results (start at docs/README.md)
│   └── hardware/                 # training machines: test rig inventory, power caps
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
│   │   └── coordconv.py          # vendored from mit-ll/tornet
│   └── plotting/                 # polar radar plots and colormaps
├── tests/unit/                   # pytest suite; sample data in tests/unit/resources
├── scripts/                      # developer scratch scripts (not packaged)
│   ├── run_detached.sh           # run a long job detached, log to logs/runs/
│   └── gpu_telemetry.sh          # log GPU power/temp and system health to logs/telemetry/
├── pyproject.toml, setup.py, requirements.txt, VERSION.txt
├── CLAUDE.md                     # guidance for Claude Code
└── README.md
```

## Development

```bash
pip install -e .[test]        # pytest, black, flake8, coverage, pre-commit
pip install -e .[plotting]    # PyQt5 for interactive plots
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

AGPL-3.0. See [LICENSE](LICENSE). `src/deepnado/models/coordconv.py` is vendored from mit-ll/tornet
and keeps its original notice.
