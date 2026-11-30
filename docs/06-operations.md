# 6. Operations

How to set up, run, and troubleshoot deepnado. The [README](../README.md) has the quickstart; this
page is the operational reference.

## Setup

```bash
python -m venv venv && . ./venv/bin/activate
pip install -e .[test]          # add [plotting] for PyQt5
pytest                          # runs against the 4 sample files in tests/unit/resources
```

Point deepnado at the TorNet data root (the directory containing `catalog.csv`) with a `.dnrc` in
the directory you run from, or in `~`:

```ini
[DEEPNADO]
dataroot=/opt/tornet_data
```

`-d /path` on the command line overrides it.

## Typical workflow

```mermaid
flowchart TB
    A["Download TorNet<br/>(mit-ll/tornet instructions)"] --> B["Write .dnrc"]
    B --> C{"Years already cached?"}
    C -- no --> D["deepnado-cache -d DATA -o CACHE<br/>--split train --years …<br/>--split test --years …"]
    C -- yes --> E
    D --> E["Write or copy a config in config/"]
    E --> F["deepnado -v -c config/my.json"]
    F --> G["Watch: tensorboard --logdir logs<br/>or the MLflow UI"]
    G --> H["Read test_* from the best checkpoint"]
```

## Commands

```bash
# Build the cache (skips years that are already complete; -j sets worker count)
deepnado-cache -d /opt/tornet_data -o ~/tornet_cache --split train --years 2016 2017 2018 2019 2020
deepnado-cache -d /opt/tornet_data -o ~/tornet_cache --split test  --years 2021 2022

# Train (run from the repo root so .dnrc and the relative log_dir resolve)
deepnado -v -c config/e2e_config.json

# Watch training
tensorboard --logdir logs
```

`-v` matters: the default log level is `critical`, which hides nearly everything.

## Configs in this repo

Configs for this machine live in `config/` at the repo root (version-controlled). Put new ones there.

| File | Purpose |
| --- | --- |
| `config/config.json` | Dev run: 15 epochs on 2020, batch size 2, MLflow experiment `dev` |
| `config/e2e_config.json` | Quick end-to-end check: 2 epochs on 2020 |
| `config/large_e2e_config.json` | 8 epochs on train 2016–2020, validated on test 2021–2022 (~4 min/epoch on 6 GPUs) |
| `src/deepnado/config/example_train_config.json` | Packaged example to copy from |

## Training config reference

| Key | Required | Type / allowed | Meaning |
| --- | --- | --- | --- |
| `model` | yes | `"baseline"` | Model architecture |
| `epochs` | yes | int | Passes over the training data |
| `batch_size` | yes | 1–2048 | Samples per step **per GPU** |
| `nworkers` | yes | int | DataLoader worker processes per GPU process |
| `train_years` | yes | list of int | Years from the `train` split to train on |
| `val_years` | if `val_fraction` is 0 | list of int | Years from the `test` split to validate on |
| `val_fraction` | no (default 0) | 0 ≤ x < 1 | Fraction of train-split storm episodes held out for validation |
| `test_years` | no | non-empty list of int | Test-split years to score the best checkpoint on |
| `learning_rate` | yes | 1e-10 – 5.0 | Base Adam learning rate |
| `weight_decay` | yes | float | Adam weight decay |
| `lr_decay_steps`, `lr_decay_rate` | yes | > 0; (0, 1] | Per-step exponential LR decay |
| `loss` | yes | `cce` / `hinge` / `mae` | Loss function (use `cce`) |
| `label_smooth` | yes | float | Label smoothing for `cce` |
| `head` | yes | `"maxpool"` | Validated only; see known issues |
| `wN`, `w0`, `w1`, `w2`, `wW` | yes | float | Sample weights for null, EF0, EF1, EF2+, warning |
| `cache_dir` | no | path | Read from the `deepnado-cache` cache |
| `mlflow_name` | yes | str | MLflow experiment name |
| `job_name` | yes | non-empty str | MLflow run name and TensorBoard subdirectory |
| `log_dir` | yes | path | TensorBoard/checkpoint root |
| `mlflow_tracking_uri` | no | str | e.g. `http://host:5000`, `sqlite:///mlflow.db`. Falls back to `$MLFLOW_TRACKING_URI`, then `./mlruns`. |
| `devices` | yes | `-1` or list of GPU ids | `-1` uses all GPUs |
| `start_filters`, `l2_reg` | no | | Present in configs but **currently ignored** |

## Outputs

```
logs/<job_name>/version_N/
├── events.out.tfevents.*         TensorBoard
├── hparams.yaml
└── checkpoints/
    ├── best-epochNN-val_AUCPR0.xxxx.ckpt
    └── last.ckpt
```

Plus an MLflow run under experiment `mlflow_name` holding all config values as parameters, every
logged metric, the `best_checkpoint` tag and `best_val_AUCPR`. `logs/` and `mlflow.db` are
gitignored.

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| No output at all | Default log level is `critical` | Pass `-v` |
| `AttributeError: … _training_config_path` | Ran `deepnado` without `-c` | Always pass `-c` |
| `ValueError: No train samples for years=…` | Wrong data root, or the bundled sample data (test 2020 only) | Check `.dnrc` / `-d` |
| `FileNotFoundError: No complete cache for …` | Year not cached, or build interrupted | Run the `deepnado-cache` command in the message |
| `KeyError: … is not in the cache` | Catalog changed since the cache was built | Delete that year's cache directory and rebuild |
| AUC stuck at 0.5 | Tilt-last layout fed to the model | Use `tilt_last=False` wherever data reaches the model |
| GPUs underused, CPU at 100% | zlib decompression | Set `cache_dir` |
| MLflow rejects `file:` store | MLflow 3.x | Use `sqlite:///…` or a server URI |
| CUDA "no kernel image" on GTX 10xx | torch upgraded past 2.7.1 | Reinstall `torch==2.7.1` |

## Development

```bash
pytest                                  # all tests
pytest tests/unit/test_dataloader.py -k data_loader
black . --config=pyproject.toml         # line length 100
flake8 . --config=.flake8
pre-commit install                      # runs both on commit
```

| Test file | Guards |
| --- | --- |
| `test_dataset.py` | netCDF4 reader output matches the reference xarray reader |
| `test_cache.py` | Cached samples equal directly read samples; loader uses the cache; missing-cache error |
| `test_dataloader.py` | The loader builds and yields batches |
| `test_holdout.py` | Episode-level holdout is whole-episode and stable; `train()` keeps and tests the best checkpoint |
| `test_baseline.py` | Same-padding max pool downsamples; model uses channels-first layout |
| `test_trainer.py` | Final batch of size 1, sample-weighted loss, per-step LR decay |
| `test_version.py` | Package version string |

### Extending

- **New model:** add a module under `models/`, add its name to `model_options` in
  `validate_log_config`, and construct it in `LightningWrapper.__init__`. It must accept the batch
  dictionary and return a `[B, 1, H, W]` map, or the wrapper's pooling must change too.
- **New input transform:** add a function to `preprocess.py` and, if it takes arguments, a picklable
  wrapper class in `loader.py`. If it changes what a sample contains, check `CachedTornadoDataset`
  still matches.
- **Changing the reader:** rebuild any cache built with the old reader.
