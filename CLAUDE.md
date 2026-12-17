# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

`deepnado` is a PyTorch Lightning reimplementation of, and planned improvement on, the MIT-LL TorNet
CNN baseline for detecting tornadoes in NEXRAD radar data (netCDF files). The installed CLI is
`deepnado` (entry point `deepnado.deepnado:main`).

## Commands

```bash
python -m venv venv && . ./venv/bin/activate
pip install -e .[test]                      # dev install (add [plotting] for PyQt5, [report] for PDFs, [reference] for h5py, [publish] for Hugging Face)
pytest                                      # all tests (tests/unit, sample data in tests/unit/resources)
pytest tests/unit/test_dataloader.py -k data_loader   # a single test
black . --config=pyproject.toml             # format (line length 100)
flake8 . --config=.flake8                   # lint (max line 110; tests/ and venv/ excluded)
deepnado -v -c src/deepnado/config/example_train_config.json -d /path/to/tornet_data
deepnado-cache -d /path/to/tornet_data -o /path/to/cache --split train --years 2020   # build sample cache
deepnado-cache -d /path/to/tornet_data -o /path/to/cache --frames 4   # also frames 1-3 (temporal)
```

## Training configs (`config/`)

`config/` at the repo root (not the `src/deepnado/config/` package) holds the training configs for
this machine. Use them for test runs, and put every new config there too (not in the repo root). The existing ones:

- `config/config.json`: 15 epochs on 2020 (validated on test 2020), batch size 2. Dev run, MLflow
  experiment `dev`.
- `config/e2e_config.json`: quick end-to-end check, 2 epochs on 2020 (validated on test 2020).
- `config/attention_e2e_config.json`: quick check of the temporal CNN + transformer (4 frames,
  batch 16 × `accumulate_grad_batches` 2, v4's hyperparameters), 2 epochs on train 2020 with 10%
  held out, GPU 0 only, MLflow experiment `e2e`. Test runs of the temporal code go to `e2e`; real
  temporal runs (the `config/temporal/` series) go to the `temporal` experiment. On 2026-12-04
  every other run was purged (`mlflow gc` on mnemosyne, after a database backup in
  `~/backups/` there); only `baseline` (v4 and its seeds) holds runs, and `e2e` is empty. An
  experiment that is deleted but not purged makes training fail with `RESOURCE_ALREADY_EXISTS`.
- `config/attention_e2e_control_1f.json`: the same check with `n_frames` 1 (baseline model, batch
  32) on GPU 1, as a control.
- `config/temporal/tN_<description>.json`: the temporal full runs, same rules as `config/baseline/`
  (never edit after a run, `job_name` = file name, index and results in its README), MLflow
  experiment `temporal`. Numbered in run order, not by the experiment plan's draft names: the first
  is `t1_attention_4f_10ep.json` (v4 + 4 frames + the CNN + transformer, batch 16 × accumulate 2, 10 epochs instead of 12 by the
  user's choice for a first run). `t2_conv3d_4f_10ep.json` is t1 with `temporal.fusion: "conv3d"` (test AUCPR 0.520, below t1). t1's
  5 seeds overfit late (two over the gap by up to 0.020) and were purged on 2026-12-06;
  `t3_attention_4f_10ep_lr2e-4.json` is t1 with learning rate 2e-4 instead of 3e-4 (overfit more:
  AdamW's effective weight decay scales with the rate); `t4_attention_4f_10ep_lr4e-4.json` uses 4e-4 (test AUCPR
  0.568, best so far, late gap unchanged). `t5_attention_4f_15ep_every_epoch.json` is an overfitting
  study, not a candidate: t1 with 15 epochs, `stop_after_gap_epochs` 0 and `save_every_epoch`, to
  plot test score by epoch with `scripts/epoch_curve.py --no-paper`; by the user's choice it is not
  compared with the paper or the other runs (no `compare_tornet.py` pass).
  `t6_attention_4f_10ep_nostop.json` is t1 with the early stop off and every epoch kept, run over
  seeds 1–5 to see how the late gap varies by seed (`seed_curves.py`): ±0.040 test AUCPR over
  seeds against v4's ±0.008. The cause found: the transformer's default start swamps the CNN
  features (`scripts/init_scale.py`: updates 11–13× their size, 16–19× after the final
  LayerNorm, cosine ≈ 0 to them). `temporal.attention_identity_init`
  (default false, so t1–t6 rebuild) zeroes each layer's output projections and drops the final
  norm, so the model starts as the baseline on the latest frame;
  `t7_attention_4f_10ep_identity_init.json` is t6 with it on. The (2+1)D conv arm is no longer
  being evaluated (user's choice). Two controls added for the paper review (2026-12-15), both
  t7's recipe over t7's seeds 6–10: `t8_attention_1f_10ep_identity_init.json` (t7 on `n_frames` 1:
  the transformer without the history; test AUCPR 0.530 ± 0.003, like v4) and
  `t9_early_4f_10ep.json` (early fusion, frames stacked as input channels; underfit at ~0.33 in
  10 epochs, untuned; dropped by the user's choice on 2026-12-16 after seeds 6–8, not in the paper).
- `config/large_e2e_config.json`: larger run, 8 epochs on train 2016–2020, validated on test
  2021–2022 (~4 min/epoch on the 6 GPUs).
- `config/baseline/vN_<description>.json`: the single-frame baseline's full runs (the folder was
  `config/versions/` until 2026-12-04, so older notes, MLflow runs and the baseline PDF use that
  path), one file per version (v1, v2, ...), with
  an index and results table in `config/baseline/README.md`. Each trains on the train split for
  2013–2022 with 10% of storm episodes held out for validation (`val_fraction`), then scores the
  best checkpoint on the whole test split, 2013–2022; their `test_*` metrics are the unbiased ones
  to report. **Never edit a version after it has run**: any change, however small, is a new file
  with the next number, its `job_name` set to the file name, and a new row in the index. The newest
  is `v4_dropout0.1.json` (48 filters, 12 epochs, batch size 32, AdamW 3e-4 with warmup and cosine decay,
  dropout 0.1, `augment_az_shift` 24, `label_smooth` 0.1, weight decay 0.05, seed 1234, the
  default gap limit; ~1 h 25). Versions hold `epochs` (12, also the code default) and
  `batch_size` (32) fixed and vary the rest, unless a config overfits.

All of them use the MLflow server in their `mlflow_tracking_uri` (with artifacts in the MinIO store
at `mlflow_s3_endpoint_url`) and the sample cache at
`/opt/tornet_cache` (train and test, all years 2013–2022, are built; owner `reedjo`, group
`homegroup`, like `/opt/tornet_data`). It moved there from the home directory on 2026-12-03, and
every config (including `config/baseline/`, a recorded path-only exception) now names
`/opt/tornet_cache`. A symlink at the old location remains for old commands and MLflow params
that still show that path. A config that uses other
years needs those years cached first (`deepnado-cache`, see Commands). Run from the repo root so
`.dnrc` supplies the data root, or pass `-d /opt/tornet_data`:
`deepnado -v -c config/e2e_config.json`. They all set `log_dir` to `./logs`, so checkpoints land
in `logs/<job_name>/<mlflow run id>/checkpoints/` under the directory you run from (and are also
uploaded to MLflow). `config/` is version controlled; `logs/` is gitignored.

## Layout and data flow

- `src/deepnado/deepnado.py`: `main()` parses the CLI, sets up logging, and builds `DeepNadoEntry`,
  which calls `trainer.train()` when `-c` is passed.
- `config/`: `cli_parser.py` (argparse; flags `-v -d -l -c -s`, where `-s/--seed` overrides
  the config's `seed` and appends `_seed<N>` to `job_name` via `trainer.apply_seed_override`; the subcommand scaffolding is a stub),
  `config.py` (`ApplicationConfig`, which finds `.dnrc` in the current directory and then `~`),
  `file_parser.py` (reads the `[DEEPNADO] dataroot=` INI file).
- `data/`: `utils.query_catalog` filters `<data_root>/catalog.csv` by `type` (train/test) and by
  year, optionally keeps only the `fit` or `holdout` subset (whole `episode_id`s, assigned by a
  crc32 hash in `in_holdout`), then shuffles the result. `dataset.TornadoDataset` reads one `.nc` file with netCDF4
  (not xarray, which was ~2.6x slower) and returns a dict of numpy arrays; `tests/unit/test_dataset.py`
  checks it against the old xarray reader (`tests/unit/xarray_reference.py`). `cache.py` builds
  (`deepnado-cache`, entry point `deepnado.data.cache:main`) and reads (`CachedTornadoDataset`) an
  uncompressed float16 memmap cache of the last frame of each sample, one
  `<cache_dir>/<split>/<year>/` directory each (`--frames 4` / `build_prev_year` also writes frames
  1–3 beside it as `radar_prev.npy`, `mask_prev.npy`, `meta_prev.npz` and `PREV_COMPLETE`, without
  touching the last-frame files; `CachedTornadoDataset(n_frames=...)` reads them, and needs
  `PREV_COMPLETE`); it returns the same dict as `TornadoDataset`. `loader.TornadoDataLoader.get_dataloader` chains the transforms
  numpy→torch → drop the time dimension (`n_frames` 1) or `keep_frames` (more: radar and mask stay
  `[time, tilt, az, rng]`, label and metadata take the last frame's) → add coordinates (r, 1/r; one set for all frames) → optional azimuth-shift augmentation → split into (x, y) → optional
  sample weights, then wraps everything in a torch `DataLoader` (persistent workers, pinned memory).
  Passing `cache_dir` swaps in `CachedTornadoDataset`. Transforms that take arguments are
  classes rather than closures so they can be pickled for worker processes.
- `models/baseline.py`: `TornadoLikelihood` is a stack of VGG-style blocks built from `CoordConv2D`
  layers, and it outputs a 1-channel likelihood map. `forward` = `stack_inputs` → `encode(x, c,
  upto_block)` → `decode(x, c, from_block)`, so temporal models reuse the blocks.
  `models/temporal.py`: `AttentionFusion(TornadoLikelihood)`, the CNN + transformer
  (`temporal.fusion: "attention"`; `n_frames` 1 is allowed, as the no-history control t8, and takes
  4D input too): blocks 1–3 per frame with shared
  weights, a pre-norm `TransformerEncoder` over all frames' block-3 tokens plus a learned time
  embedding, then the latest frame's tokens through block 4 and the head (`[B, 1, 8, 15]`).
  `attention_identity_init` zeroes each encoder layer's `self_attn.out_proj` and `linear2` and
  drops the final LayerNorm (`transformer.norm` is None), so the transformer starts as the identity.
  `Conv3dFusion(TornadoLikelihood)`, the (2+1)D convolution (`temporal.fusion: "conv3d"`, no other
  keys): in blocks 1–2 each CoordConv layer runs per frame and is followed by a `Conv3d` (3, 1, 1)
  across frames + ReLU, initialized to the identity; after block 2 a 1×1 conv merges the T maps;
  blocks 3–4 and the head as the baseline. `EarlyFusion(TornadoLikelihood)` (`temporal.fusion:
  "early"`, no other keys, `n_frames` > 1): block 1 rebuilt to read `n_frames` × 14 channels (the
  frames stacked oldest first), the rest the baseline. `trainer.FUSIONS` maps each fusion to the temporal keys
  it accepts (others are an error). `models/coordconv.py` is copied verbatim from
  mit-ll/tornet (it keeps the MIT notice and has per-file flake8 ignores), so don't restyle it.
- `trainer.py`: `build_model(config)` picks `TornadoLikelihood` (1 frame) or the temporal arm;
  `LightningWrapper` saves the config as `hyper_parameters` in checkpoints (not to the loggers) and max-pools the likelihood map into logits, turns them into
  2-class logits `[-z, z]`, and applies the configured loss. The `w*` sample weights scale the
  training loss as `mean(w * loss)` (cce only; validation is unweighted). The optimizer is AdamW. The
  LR schedule is a per-step `LambdaLR`: `exponential` (default), `lr * lr_decay_rate ** (step /
  lr_decay_steps)` (Keras `ExponentialDecay`), or `cosine`, a linear warmup over `warmup_epochs` then
  a half cosine to 0 (`cosine_with_warmup`). `start_filters` sets the model width, and `seed` calls
  `pl.seed_everything` at the start of `train()`. The train loader reshuffles every epoch
  (`shuffle=True`) and, with `augment_az_shift`, applies `preprocess.random_azimuth_shift` (a
  random rotation about the radar, never a mirror); validation and test keep a fixed order and are
  never augmented. `dropout` sets the model's dropout rate.
  Epoch-level torchmetrics (AUC, AUCPR, accuracy, precision, recall, F1, PosRate, MeanProb) are
  logged as `train_*`/`val_*`. `LightningWrapper.on_train_epoch_end` logs `train_val_gap`
  (`train_AUCPR - val_AUCPR`) and `checkpoint_score` (`val_AUCPR`, minus 1 if the gap is over
  `max_train_val_gap`), and sets `trainer.should_stop` once the gap has been over the limit for
  `stop_after_gap_epochs` epochs in a row. That logic lives in the module hook, not a callback,
  because plain callbacks' `on_train_epoch_end` runs before the module's, while metric-monitoring
  callbacks (`ModelCheckpoint`) run after it. `train()` keeps the best-`checkpoint_score` checkpoint
  plus `last.ckpt` (`best_checkpoint_callback`, `save_on_train_epoch_end=True`), records the chosen
  epoch, its gap and `gap_limit_met` in MLflow (`report_best_checkpoint`), and, if `test_years` is set,
  runs `trainer.test(ckpt_path="best")` on the test split (`test_*` metrics). With `val_fraction`
  set, validation comes from held-out train-split episodes instead of the test split. `validate_log_config` asserts that the
  JSON config is well formed, including `n_frames` (1–4) and the nested `temporal` block (required
  with `n_frames` > 1; with 1 allowed only for `fusion: "attention"`; no unknown keys; it fills in
  the `attention_*` defaults). `build_model` returns the plain baseline only for `n_frames` 1
  without a `temporal` block.
  MLflow params flatten it as `temporal.<key>` (`flatten_params`). `accumulate_grad_batches` goes
  to the Lightning `Trainer`. `train()` logs only to MLflow (TensorBoard was dropped): metrics,
  the config as params, and, with `mlflow_log_checkpoints` (default on), the best and last
  checkpoints as artifacts. `save_every_epoch` (default off) adds `every_epoch_checkpoint_callback`,
  which keeps `epochNN.ckpt` for every epoch (uploaded as saved); it must come after the best
  callback, since `trainer.test(ckpt_path="best")` uses the first. `validation_step`/`test_step` return `{"loss", "probs", "maps"}` for
  the visuals callback.
- `visuals.py`: `MlflowVisuals` (a Lightning callback, on unless `log_visuals` is false) collects
  per-sample probabilities during validation/test, gathers them across DDP ranks, and on rank 0
  logs charts (PR/ROC, score histograms by category, recall by EF, calibration, confusion) and
  polar radar images (worst false alarms/misses, a fixed validation gallery; the latest frame for
  multi-frame batches) with
  `MlflowClient.log_image(key=..., step=epoch)`. Figures use matplotlib's object API (no pyplot).
- `plotting/`: polar radar plots (`plot.py`), with colormaps in `legacy.py` and `cmaps.pkl`.
- `common/constants.py`: radar variable names, `CHANNEL_MIN_MAX` normalization ranges, and the log
  level map.
- `scripts/`: developer scratch scripts, not packaged. `compare_tornet.py` re-scores checkpoints on
  the test split with the TorNet paper's metrics and views (AUC, AUC-PD, best CSI and ACC, for all
  nulls / random / warnings vs. confirmed) to compare with the paper's Table 2. Checkpoints given
  one NAME (repeated, or `NAME='<glob>'`) form a group, summarized as mean ± sample std next to the
  paper's 5-seed CNN numbers (`PAPER_CNN`); `--out` also records each checkpoint's path. It rebuilds
  each model from the checkpoint's `hyper_parameters` (older checkpoints are baselines), loads the
  most frames any model needs, and gives each model its last `n_frames`. It splits the test set
  across every GPU (`--devices`, one spawned process each, `score_shard`/`merge_shards` restore the
  sample order), and lists single checkpoints next to the paper too. By the user's choice, temporal
  runs are scored on their own against the paper (no v4 group re-scored alongside).
  `--split train --subset holdout --holdout-fraction 0.1` scores a run's validation episodes
  instead (`logs/compare/{v4,t7}_val.*`, for the paper's recalibration).
  `epoch_curve.py` scores every `epochNN.ckpt` of one run on the test split and the validation
  set (`score_shard` takes `split`/`subset`/`holdout_fraction` in its options and returns each
  sample's year), overall, per view and per year, and plots score against epoch (with the MLflow
  training curve and the paper's CNN; `--no-paper` leaves the paper out). `seed_curves.py` plots
  several seeds' MLflow curves by epoch: every seed's gap on one chart, and per-seed AUCPR panels
  (test from `epoch_curve.py` JSON). `paper_plots.py` plots a seed group's compare output against
  the paper (metric grid with Welch p-values, PR curves, test score by epoch), and
  `temporal_report.py` (`report` extra) builds a temporal seed group's PDF from those figures;
  `t7`'s is built locally to `docs/temporal_model/t7-report.pdf` (gitignored, not committed; seeds 6–10 beat the paper on AUC-PD and AUC in
  all three views, seed spread ±0.010). `frame_ablation.py` scores temporal checkpoints as trained
  and with the earlier frames replaced (the latest frame kept): "static" (copies of the latest;
  t7: test AUC-PD 0.553 → 0.513, below v4's 0.524), "reversed" (the real frames in reverse order)
  "other" (a random test sample's earlier frames from a different episode) and "other_same" (the
  same from a sample of the same category, which leaks the label into the history: t7 scores
  *higher* with it, 0.605; `pick_donors`); `logs/compare/t7_frame_ablation.*`, the static-only first run kept as
  `t7_frame_ablation_static_only.*`. `score_reference.py` (`reference` extra, h5py) converts the
  TorNet authors' released Keras weights (`logs/reference/tornado_detector_baseline.keras`, from
  Hugging Face `tornet-ml/tornado_detector_baseline_v1`) into a `TornadoLikelihood` (with the
  reference's [−1, 1] input scaling and sigmoid output) and scores the test split on CPU
  (`logs/compare/reference.*`; NC AUC-PD 0.535, BSS 0.266). `init_scale.py` measures how much the
  untrained transformer changes the latest frame's block-3 features (`logs/paper/init_scale.json`). `paper_figures.py` makes the paper's
  figures and `stats.json` from saved outputs only (it rebuilds the compare files' sample order with
  `query_catalog(test, 2013–2022, 1234)` to join EF ratings and frame labels, and stops on a
  mismatch; Welch with Holm per family of 12, TOST against the paper, a paired bootstrap over test
  storm episodes and seeds incl. tornado subsets, the reference's Keras metric, the calibration
  causes (mean likelihood predicted from the sample weights and label smoothing of
  `RECIPE_CONFIG`, and both undone analytically), Platt recalibration
  on the validation episodes, and detection thresholds chosen on them (each seed's validation
  max-CSI threshold, applied to the test set); `v4_val`/`t7_val` are required, the t8, reference
  and ablation inputs are optional),
  and `temporal_paper.py` (`report` extra, Liberation Serif fonts) builds the paper,
  `docs/paper/deepnado-temporal-paper.pdf`, with the text in the script. `export_weights.py`
  (`publish` extra) turns a seed group's best checkpoints into a Hugging Face model repo in
  `logs/hf/<name>/`: the checkpoints numbered 1..n in seed order, each as
  `models/model<N>/model.safetensors` (weights only) and `config.json` (`hyper_parameters`
  without server URLs or paths, plus `model_number`, chosen epoch and scores), the default model
  (`--default-model`) copied to the top level, and a model card generated from the compare
  outputs and `stats.json`; it checks every export against its checkpoint on test samples
  (outputs must be identical). t7 is published at `jreed1701/deepnado` on Hugging Face as
  models 1–5 (training seeds 6–10, since seeds 1–5 are v4's), model 2 (seed 7, best validation
  AUC-PD) the default; the paper numbers t7 and t8 the same way (user's choice, 2026-12-16). `verify_cache.py` checks a 4-frame cache against its metadata and the `.nc`
  files (run it after `deepnado-cache --frames 4`; the full check on 2026-12-03 found no problems).
  `baseline_report.py` (needs the `report` extra) turns a seed group's compare output plus the
  seeds' MLflow histories into a self-contained PDF (no MLflow links or server settings in it):
  setup, differences from the paper, the version history from `config/baseline/README.md`, the
  seed runs, and the comparison table with Welch's t-test p-values. The baseline report lives in
  `docs/baseline/`. The paper's PDF is in `docs/references/`.

## Gotchas

- The MLflow tracking URI comes from the optional `mlflow_tracking_uri` key in the training JSON.
  If it's missing, MLflow falls back to `$MLFLOW_TRACKING_URI` and then to `./mlruns`. MLflow 3.x
  rejects the `file:` store (`MLFLOW_ALLOW_FILE_STORE=true` overrides), so use
  `sqlite:///...` for local runs and tests. With sqlite, artifacts go to `./mlruns` in the current
  directory, so tests that run `train()` `chdir` into `tmp_path`.
- Artifacts (images, checkpoints) are uploaded by the client straight to the server's artifact
  store, which on this machine's server is MinIO (`s3://mlflow/...`). That needs `boto3`,
  `MLFLOW_S3_ENDPOINT_URL` (set from `mlflow_s3_endpoint_url`), and credentials in
  `~/.aws/credentials`. Never put credentials in a config or commit them.
- `mlflow` is pinned to the MLflow server's version (3.18.0 on mnemosyne). Upgrade the client and
  the server together: a client newer than the server calls endpoints the server doesn't have (a
  3.x client against the old 2.18 server failed `list_artifacts` with a 404 on
  `logged-models/search`). Upgrading the server needs `mlflow db upgrade <backend uri>` against its
  MySQL database (back it up first).
- MLflow 3 servers only trust browser requests from `localhost` by default. Without
  `MLFLOW_SERVER_ALLOWED_HOSTS` / `MLFLOW_SERVER_CORS_ALLOWED_ORIGINS` (or `--allowed-hosts` /
  `--cors-allowed-origins`) listing every address the UI is opened at, the UI loads but spins:
  its POSTs get `403 Cross-origin request blocked`. Scripts and training are unaffected (no
  `Origin` header), so check with `curl -X POST -H "Origin: http://mnemosyne.local:5555" ...`.
- Don't let the model overfit. Treat it as overfitting if the gap (`train_AUCPR - val_AUCPR`) at
  the best epoch is more than 0.05, or if `val_AUCPR` falls (or `val_loss` rises) for several
  epochs while `train_AUCPR` keeps climbing. `train()` enforces the first rule: checkpoint
  selection skips epochs over `max_train_val_gap`, and training stops after
  `stop_after_gap_epochs` over-limit epochs in a row. After every run, check the `gap_limit_met`
  and `stopped_on_gap_epoch` tags. An early stop means the config needs more regularization,
  not a looser limit. A 30-epoch cosine run without regularization did exactly that (train 0.79 vs.
  validation 0.60). When you raise the learning rate,
  lengthen training, or enlarge the model, keep the regularization (`augment_az_shift`, `dropout`,
  `weight_decay`) in the config, and report the gap with the results. Don't trade it away for
  test score silently: the regularized run scored 0.023 lower on test than the overfit one, so
  if a change wins back score by reopening the gap, put the trade-off in front of the user. With
  augmentation and dropout on, train scores sit below validation early in a run. That is expected,
  not a bug.
- `train()` reads training data from the `train` split and, unless `val_fraction` is set,
  validation data from the `test` split. Checkpoint selection uses `val_AUCPR`, so `val_*` is
  optimistic; report `test_*` from a `val_fraction` run.
  The bundled sample data (`tests/unit/resources`, mirrored in `scripts/resources`) holds only 4
  `test` files from 2020, so a training run against it gets an empty training set.
- Running `deepnado` without `-c` raises `AttributeError`, because `_training_config_path` is only
  set when a config is provided.
- The default log level is `critical`, so pass `-v` to see any output.
- Tensor layout: the model expects channels-first `[batch, tilt, az, rng]` (default
  `shape=(2, 120, 240)`), so `train()` passes `tilt_last=False` to the loader. The loader's own
  default is still `tilt_last=True` (`[batch, az, rng, tilt]`), so pass `tilt_last=False` anywhere
  else you feed the model. The wrong layout still runs without error but cannot learn (AUC 0.5);
  `tests/unit/test_baseline.py` guards the shapes.
- The version comes from `VERSION.txt` (read by `setup.py`), and `src/deepnado/__init__.py` holds
  `__version__ = "0.0.0"`, which `tests/unit/test_version.py` checks. `version.py` is a release
  helper that bumps `VERSION.txt` and computes RC numbers from (Test)PyPI.
- Data loading, not the GPUs, is usually the bottleneck (zlib decompression of `.nc` files). Use
  `cache_dir` for real runs. Cache year directories are keyed by the catalog's `start_time` year
  (the same year `query_catalog` selects on), not the year in the file's path: 2 samples start on
  2021-12-31 but live in `train/2022/`, and `CachedTornadoDataset` looks them up in `train/2021`.
  Training reads only the last frame unless `n_frames` > 1; the cache indexes samples by
  their path relative to the data root, and doesn't track changes to the reader: rebuild it (delete
  the year directory) if `_read_file` changes what it returns. A year directory without its
  `COMPLETE` marker counts as missing.
- Clean up between runs: disk space is tight (the 4-frame temporal cache leaves ~85 GB free on the
  1 TB drive). After a run's MLflow upload and test pass finish, delete its local
  `logs/<job_name>/<run id>/checkpoints/` (the best and last checkpoints are on MLflow), unless
  `scripts/compare_tornet.py` still needs them locally. Keep the v4 seed group: on 2026-12-04 every
  other MLflow run and local log was wiped at the user's request, leaving only v4 and its seeds 1–5
  (MLflow experiment `baseline`, checkpoints in `logs/v4_dropout0.1*/`, scored test output in
  `logs/compare/v4_seeds.*`). They are the temporal model's comparison group; losing them means
  re-running the seeds (~7 h). Check `df -h /` before starting a run.
- Start long runs with `scripts/run_detached.sh <name> deepnado -v -c <config>` (log in
  `logs/runs/`, survives the session ending) and `scripts/gpu_telemetry.sh` (GPU and system health in
  `logs/telemetry/`). A Claude Code background shell dies with the session, and `/tmp` is cleared
  on reboot. On 2026-11-30 the machine hard-locked under full 6-GPU load (~1 kW) in epoch 14 of
  the full run, with nothing in the system log: GPU power spikes on the 1300 W supply. Cap the GPUs
  before multi-GPU runs (`sudo nvidia-smi -i 0,1,2,3 -pl 150 && sudo nvidia-smi -i 4,5 -pl 130`;
  resets on reboot). See `docs/hardware/test-rig.md`.
- `torch` is pinned to 2.7.1: newer builds drop sm_61, and the dev machine trains on mixed GTX
  1080/1070 (Pascal) GPUs with DDP. Don't bump it without checking Pascal support.
- `.dnrc` and `output.txt` are local files. `.dnrc` is gitignored, so never commit either one.
- `.mnemosyne` (gitignored, mode 600) holds the SSH login for mnemosyne, the MLflow/MinIO host, as
  `user: ...` / `pass: ...` lines. Never commit or print it. There is no `sshpass`: log in with
  `SSH_ASKPASS` pointing at a helper that prints the `pass:` value, plus `SSH_ASKPASS_REQUIRE=force`.
  MLflow runs there in Docker (containers `mlflow`, `mlflow_db` MySQL 8.4, `mlflow_s3` MinIO).
  Deleting a run in the UI or API only trashes it. To purge, back up the database first
  (`mysqldump` in `mlflow_db`, to `~/backups/`), then run `mlflow gc --backend-store-uri <uri>` inside
  `mlflow`, with `MLFLOW_TRACKING_URI=http://localhost:5555` set (3.18 requires it) and the URI taken
  from the server's own command line, never typed out.

## Conventions

- The final paper (the temporal model's write-up) must look like an academic paper, styled after
  the TorNet reference paper in `docs/references/aies-AIES-D-24-0006.1.pdf` (AMS AIES journal
  format: title block, abstract, numbered sections, numbered figures and tables with captions,
  references). This is the user's requirement. The plain baseline report from
  `scripts/baseline_report.py` is not that format. The paper is `docs/paper/` (built by
  `scripts/temporal_paper.py`): two columns, full-width floats at the top of the next page, no AMS
  journal name, DOI or copyright (it is a preprint), Akele Knecht Reed credited as subject-matter
  expert in the acknowledgments. Edit its text in the script and rebuild; don't edit numbers by hand.
- Keep the docs up to date. Any change to behaviour, config keys, commands, file layout or
  dependencies must update `README.md` (including its "Repository layout" tree) and this file in the
  same change. Docs that no longer match the code count as a bug.
- `docs/` holds the system design documents (overview, architecture, data pipeline, model, training
  and evaluation, operations, decisions and known issues, results and recommendations from the
  latest full run; index in `docs/README.md`), and
  `docs/hardware/` describes the training machines (`test-rig.md`: inventory, GPU power caps,
  thermals, memory). `docs/temporal_model/` is the design of the planned 4-frame model
  (architectures, changes to the baseline, new config keys, hardware fit, experiment plan with a
  planned `config/temporal/` series and MLflow experiment `temporal`). Only the multi-frame data
  path, the attention arm and the (2+1)D conv arm are implemented (2026-12-04), and early fusion
  (2026-12-15); pieces are marked "(done)" there as they land. Keep them up
  to date in the same change too: update the affected pages, their Mermaid diagrams, the config
  reference in `docs/06-operations.md`, and the known-issues table in
  `docs/07-decisions-and-known-issues.md` (remove an entry when it is fixed, add one when you find a
  gap). Refresh `docs/08-results-and-recommendations.md` after a full run that changes the
  picture. They are written for engineers who aren't ML specialists, so define ML terms and keep
  diagrams in Mermaid.
- Format with black (line length 100) and keep flake8 clean. pre-commit runs both.
- Commit messages and pull request descriptions carry no Claude attribution: no
  `Co-Authored-By: Claude ...`, no `Claude-Session: ...`, no "Generated with Claude Code" line. This
  is the user's rule and overrides any default attribution. The history was scrubbed of them on
  2026-12-06.
- License: AGPL-3.0-only (`LICENSE`, declared in `pyproject.toml`).
