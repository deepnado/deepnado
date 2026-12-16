# 6. Operations

How to set up, run, and troubleshoot deepnado. The [README](../README.md) has the quickstart; this
page is the operational reference.

## Setup

```bash
python -m venv venv && . ./venv/bin/activate
pip install -e .[test]          # add [plotting] for PyQt5
pytest                          # runs against the 4 sample files in tests/unit/resources
```

To upload images and checkpoints to an MLflow server whose artifact store is MinIO/S3, put the
store's access key on the training machine (never in a config or in git):

```ini
# ~/.aws/credentials  (chmod 600)
[default]
aws_access_key_id = <key>
aws_secret_access_key = <secret>
```

and set `mlflow_s3_endpoint_url` in the training config (e.g. `http://mnemosyne.local:9000`).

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
    F --> G["Watch in the MLflow UI<br/>metrics, charts, radar images"]
    G --> H["Read test_* from the best checkpoint"]
```

## Commands

```bash
# Build the cache (skips years that are already complete; -j sets worker count)
deepnado-cache -d /opt/tornet_data -o /opt/tornet_cache --split train --years 2016 2017 2018 2019 2020
deepnado-cache -d /opt/tornet_data -o /opt/tornet_cache --split test  --years 2021 2022
# Also add frames 1-3 for the temporal model (builds the last frame first if missing)
deepnado-cache -d /opt/tornet_data -o /opt/tornet_cache --frames 4

# Train (run from the repo root so .dnrc and the relative log_dir resolve)
deepnado -v -c config/e2e_config.json

# Watch training: open the MLflow UI, e.g. http://mnemosyne.local:5555
```

### Long runs

A full 30-epoch run takes about 3.75 hours (~7.5 min/epoch) with all 6 GPUs at full load. On the test rig, apply the GPU power
caps first ([Hardware](hardware/test-rig.md#applying-the-caps)). Start it detached so it survives the
SSH (or Claude Code) session that launched it, and record GPU telemetry alongside it:

```bash
scripts/gpu_telemetry.sh                                     # GPU and system health every 10 s → logs/telemetry/
scripts/run_detached.sh v1 deepnado -v -c config/baseline/v1_48filters_lr3e-4_12ep.json
tail -f logs/runs/full-*.log                                 # last line is exit=N when done
scripts/gpu_telemetry.sh stop
```

### Repeating a config with several seeds

One run's score includes some luck from its random seed. To measure that, repeat the config with
several seeds, one after another (each run uses all 6 GPUs), and summarize them. `-s N` overrides
the config's `seed` and appends `_seed<N>` to `job_name`, so each repeat gets its own MLflow run and
checkpoint directory:

```bash
scripts/run_detached.sh seeds bash -c 'for s in 1 2 3 4 5; do deepnado -v -c config/baseline/vN_<description>.json -s $s; done'
python scripts/compare_tornet.py -d /opt/tornet_data --cache-dir /opt/tornet_cache \
    --out logs/compare/seeds base='logs/<job_name>_seed*/*/checkpoints/best-*.ckpt'
```

`compare_tornet.py` scores each seed's best checkpoint, then prints the group's mean ± sample
standard deviation for each TorNet view next to the paper's 5-seed CNN result (its Table 2); a
single checkpoint gets its own row there too. It splits the test set across every GPU (`--devices`,
default all; `--workers` loader workers per device). Temporal runs are scored on their own against
the paper; the v4 seeds' scores are already in `logs/compare/v4_seeds.*`.

For a run trained with `save_every_epoch`, score every epoch on the test and validation sets and
plot it (figures and tables in `logs/epoch_curve/`):

```bash
python scripts/epoch_curve.py -d /opt/tornet_data --cache-dir /opt/tornet_cache \
    --run-dir logs/<job_name>/<run id> --out logs/epoch_curve/<name>
```

For several seeds of one config, plot every seed's gap by epoch on one chart, and each seed's
AUCPR curves (test too, from the seeds' `epoch_curve.py` output):

```bash
python scripts/seed_curves.py --runs 'logs/<job_name>_seed*/*/' \
    --epoch-curves 'logs/epoch_curve/<name>_seed*.json' --out logs/seed_curves/<name>
```

To write that up as a PDF (setup, differences from the paper, how the config was chosen, each
seed's training curves, and the comparison with significance tests), install the `report` extra
and run:

```bash
python scripts/baseline_report.py -c config/baseline/vN_<description>.json \
    --compare logs/compare/seeds --group base -o docs/baseline/baseline-report.pdf
```

It reads each seed's training history from MLflow but copies the numbers into the PDF, so the
report stands on its own and contains no MLflow links.

Both write under `logs/` rather than `/tmp`, which is cleared on reboot. Neither helps if the whole
machine goes down: if that happens, the newest `best-*.ckpt` is still on disk and can be tested on
its own, logging into the same MLflow run (`MLFlowLogger(run_id=…)` then `trainer.test`).

`-v` matters: the default log level is `critical`, which hides nearly everything.

## Configs in this repo

Configs for this machine live in `config/` at the repo root (version-controlled). Full training
runs are versioned in `config/baseline/` as `vN_<description>.json`, one file per run, with an index
and results table in [`config/baseline/README.md`](../config/baseline/README.md). A version is never
edited after it has run: a change is a new file with the next number, its `job_name` set to the file
name.

| File | Purpose |
| --- | --- |
| `config/config.json` | Dev run: 15 epochs on 2020, batch size 2, MLflow experiment `dev` |
| `config/e2e_config.json` | Quick end-to-end check: 2 epochs on 2020 |
| `config/attention_e2e_config.json` | Quick temporal check: CNN + transformer, 4 frames, 2 epochs on train 2020 with 10% held out, GPU 0 only, MLflow experiment `e2e` (real temporal runs use `temporal`) |
| `config/attention_e2e_control_1f.json` | The same check with `n_frames` 1 (the baseline model, batch 32), GPU 1, MLflow experiment `e2e`: a control for the attention check |
| `config/large_e2e_config.json` | 8 epochs on train 2016–2020, validated on test 2021–2022 (~4 min/epoch on 6 GPUs) |
| `config/baseline/vN_<description>.json` | Full runs: train 2013–2022 with 10% of episodes held out for validation, best checkpoint tested on test 2013–2022. One file per version; see its README |
| `config/temporal/tN_<description>.json` | Temporal full runs (t1–t7 attention and (2+1)D runs; t8, t7 on 1 frame, is the paper's control; t9, early fusion, was dropped): as the baseline's, with `n_frames` and a `temporal` block, MLflow experiment `temporal`. Same never-edit rule; index in its README |
| `src/deepnado/config/example_train_config.json` | Packaged example to copy from |

## Training config reference

| Key | Required | Type / allowed | Meaning |
| --- | --- | --- | --- |
| `model` | yes | `"baseline"` | Model architecture |
| `epochs` | no (default 12) | int ≥ 1 | Passes over the training data |
| `batch_size` | yes | 1–2048 | Samples per step **per GPU** |
| `nworkers` | yes | int | DataLoader worker processes per GPU process |
| `train_years` | yes | list of int | Years from the `train` split to train on |
| `val_years` | if `val_fraction` is 0 | list of int | Years from the `test` split to validate on |
| `val_fraction` | no (default 0) | 0 ≤ x < 1 | Fraction of train-split storm episodes held out for validation |
| `test_years` | no | non-empty list of int | Test-split years to score the best checkpoint on |
| `learning_rate` | yes | 1e-10 – 5.0 | Base AdamW learning rate |
| `weight_decay` | yes | float | AdamW (decoupled) weight decay |
| `lr_schedule` | no (default `exponential`) | `exponential` / `cosine` | Per-step LR schedule |
| `lr_decay_steps`, `lr_decay_rate` | with `exponential` | > 0; (0, 1] | Per-step exponential LR decay |
| `warmup_epochs` | no (default 0) | 0 ≤ x < `epochs`; `cosine` only | Linear LR warmup before the cosine decay |
| `seed` | no | int | Seeds the run (`pl.seed_everything`); omit for an unseeded run |
| `dropout` | no (default 0.1) | 0 ≤ x < 1 | Dropout rate after each model block |
| `augment_az_shift` | no (default 0) | int, 0–59 | Training-only augmentation: random azimuth shift of up to ±N bins (0.5° each) |
| `max_train_val_gap` | no (default 0.05) | 0 < x ≤ 1 | Overfitting limit on `train_AUCPR − val_AUCPR` for checkpoint selection |
| `stop_after_gap_epochs` | no (default 2) | int ≥ 0 | Stop after this many over-limit epochs in a row; 0 never stops early |
| `start_filters` | no (default 48) | int ≥ 1 | Filters in the model's first block; later blocks double it |
| `loss` | yes | `cce` / `hinge` / `mae` | Loss function (use `cce`) |
| `label_smooth` | yes | float | Label smoothing for `cce` |
| `head` | yes | `"maxpool"` | Validated only; see known issues |
| `wN`, `w0`, `w1`, `w2`, `wW` | yes | float | Sample weights for null, EF0, EF1, EF2+, warning |
| `cache_dir` | no | path | Read from the `deepnado-cache` cache |
| `n_frames` | no (default 1) | int, 1–4 | Radar frames per sample, ending with the latest. 1 is the baseline; more need a `temporal` block and, with `cache_dir`, the earlier frames cached (`--frames 4`) |
| `temporal` | with `n_frames` > 1; optional with 1 | object | Temporal model settings, below. With `n_frames` 1 only `fusion: "attention"` is allowed (the transformer without history, the t8 control). Logged to MLflow as `temporal.<key>` |
| `temporal.fusion` | yes, in `temporal` | `"attention"` / `"conv3d"` / `"early"` | How frames are combined: the CNN + transformer, the (2+1)D convolution, or early fusion (frames stacked as input channels) (`late`, `convlstm` are designed, not built). Keys for another fusion are an error |
| `temporal.attention_layers` | `attention` only, no (default 2) | int ≥ 1 | Transformer encoder layers |
| `temporal.attention_heads` | no (default 4) | int dividing 4 × `start_filters` | Attention heads |
| `temporal.attention_dropout` | no (default 0.1) | 0 ≤ x < 1 | Dropout inside the transformer |
| `temporal.attention_identity_init` | no (default false) | bool | Start the transformer as the identity: zero each layer's output projections and drop the final LayerNorm, so the model starts as the baseline on the latest frame. False rebuilds t1–t6 and their checkpoints unchanged |
| `accumulate_grad_batches` | no (default 1) | int ≥ 1 | Batches per weight update; with a halved `batch_size`, keeps the samples per update when memory is short |
| `mlflow_name` | yes | str | MLflow experiment name |
| `job_name` | yes | non-empty str | MLflow run name and checkpoint subdirectory |
| `log_dir` | yes | path | Local checkpoint root |
| `mlflow_tracking_uri` | no | str | e.g. `http://host:5000`, `sqlite:///mlflow.db`. Falls back to `$MLFLOW_TRACKING_URI`, then `./mlruns`. |
| `mlflow_s3_endpoint_url` | no | str | S3/MinIO endpoint for artifact uploads; sets `$MLFLOW_S3_ENDPOINT_URL` unless already set |
| `log_visuals` | no (default `true`) | bool | Log charts and radar images each validation epoch |
| `mlflow_log_checkpoints` | no (default `true`) | bool | Upload best and last checkpoints when training ends |
| `save_every_epoch` | no (default `false`) | bool | Also keep every epoch's checkpoint (`epochNN.ckpt`, ~67 MB each; uploaded to MLflow as saved), for `scripts/epoch_curve.py` |
| `devices` | yes | `-1` or list of GPU ids | `-1` uses all GPUs |

## Outputs

```
logs/<job_name>/<mlflow run id>/checkpoints/
├── best-epochNN-val_AUCPR0.xxxx-gap0.xxx.ckpt
└── last.ckpt
```

Plus an MLflow run under experiment `mlflow_name` holding all config values as parameters, every
logged metric, the best-checkpoint tags and metrics (`best_checkpoint`, `best_epoch`,
`gap_limit_met`, `stopped_on_gap_epoch`, `best_val_AUCPR`, `best_train_val_gap`), the charts and radar images, and
copies of both checkpoints. `logs/`, `mlflow.db` and `mlruns/` are gitignored.

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| No output at all | Default log level is `critical` | Pass `-v` |
| `AttributeError: … _training_config_path` | Ran `deepnado` without `-c` | Always pass `-c` |
| `ValueError: No train samples for years=…` | Wrong data root, or the bundled sample data (test 2020 only) | Check `.dnrc` / `-d` |
| `FileNotFoundError: No complete cache for …` | Year not cached, or build interrupted | Run the `deepnado-cache` command in the message |
| `FileNotFoundError: No earlier frames cached for …` | `n_frames` > 1, but the year has no frames 1–3 | Run the `deepnado-cache … --frames 4` command in the message |
| `RESOURCE_ALREADY_EXISTS: Experiment(name=…)` | The config's `mlflow_name` names an experiment deleted on the server | Restore it in the MLflow UI, or use another `mlflow_name` |
| `KeyError: … is not in the cache` | Catalog changed since the cache was built | Delete that year's cache directory and rebuild |
| AUC stuck at 0.5 | Tilt-last layout fed to the model | Use `tilt_last=False` wherever data reaches the model |
| GPUs underused, CPU at 100% | zlib decompression | Set `cache_dir` |
| MLflow rejects `file:` store | MLflow 3.x | Use `sqlite:///…` or a server URI |
| Upload fails with `NoCredentialsError` or `Could not connect to the endpoint URL` | No MinIO key on this machine, or no endpoint | Fill in `~/.aws/credentials`; set `mlflow_s3_endpoint_url` |
| `ModuleNotFoundError: boto3` during upload | Old environment | `pip install -e .` |
| MLflow UI loads but spins forever; browser requests get `403 Cross-origin request blocked` | MLflow 3 server only trusts `localhost` by default | On the server set `MLFLOW_SERVER_ALLOWED_HOSTS` and `MLFLOW_SERVER_CORS_ALLOWED_ORIGINS` to every address the UI is opened at (e.g. `mnemosyne.local:5555` / `http://mnemosyne.local:5555`), then restart it |
| MLflow API calls fail with 404 on an endpoint | Client `mlflow` newer than the server | Keep them on the same version (`requirements.txt` pins it); upgrade both together |
| Machine freezes or reboots under full GPU load; the system log just stops, with no error | Power supply or heat. The 6 GPUs draw about 1 kW at their default limits (4 × 180 W, 2 × 151 W) | Check `logs/telemetry/` for the last readings. Lower the limit with `sudo nvidia-smi -pl <watts>` (per GPU: `-i N`); it resets on reboot. The test rig's caps are in [Hardware](hardware/test-rig.md#power) |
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
| `test_holdout.py` | Episode-level holdout is whole-episode and stable; `train()` keeps and tests the best checkpoint and uploads checkpoints and images |
| `test_visuals.py` | Charts and radar images render (including edge cases); worst-case selection and DDP padding |
| `test_baseline.py` | Same-padding max pool downsamples; model uses channels-first layout |
| `test_trainer.py` | Final batch of size 1, sample-weighted loss, per-step LR decay; every-epoch checkpoints beside the best |
| `test_epoch_curve.py` | `scripts/epoch_curve.py`: every epoch scored on the sample data, per year; the figures drawn |
| `test_seed_curves.py` | `scripts/seed_curves.py`: seed labels, the per-seed table with test scores from `epoch_curve.py` JSON, the figures |
| `test_frame_ablation.py` | `scripts/frame_ablation.py`: static and reversed histories keep the latest frame last; other-storm donors never share the episode and form a permutation, matching the category only when asked; each mode reads its own donor |
| `test_temporal.py` | CNN + transformer, (2+1)D and early-fusion shapes and frame use; the 1-frame attention control; the (2+1)D arm starts by reading each frame like the baseline; keys for another fusion rejected; 1 frame still builds the baseline; temporal config rules; multi-frame loader and cache match the `.nc` files; the azimuth shift moves all frames alike; a fit with gradient accumulation; `compare_tornet.py` rebuilds temporal checkpoints |
| `test_version.py` | Package version string |

### Extending

- **New model:** add a module under `models/`, add its name to `model_options` in
  `validate_log_config`, and construct it in `LightningWrapper.__init__`. It must accept the batch
  dictionary and return a `[B, 1, H, W]` map, or the wrapper's pooling must change too.
- **New input transform:** add a function to `preprocess.py` and, if it takes arguments, a picklable
  wrapper class in `loader.py`. If it changes what a sample contains, check `CachedTornadoDataset`
  still matches.
- **Changing the reader:** rebuild any cache built with the old reader.
