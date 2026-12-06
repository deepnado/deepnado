# 2. Changes to the baseline

What changes in the existing code, file by file, and what doesn't. The rule throughout: with
`n_frames: 1` and the new keys at their defaults, every code path is today's, so v4 configs and
checkpoints keep working unchanged.

```mermaid
flowchart LR
    CACHE[("Cache year dir<br/>radar.npy (frame 4, unchanged)<br/>+ radar_prev.npy (frames 1–3, new)")]
    DS["CachedTornadoDataset<br/>reads T frames"]
    TF["Loader transforms<br/>keep time axis<br/>frame dropout"]
    GPU["on_after_batch_transfer (GPU)<br/>float16→float32, coordinates,<br/>azimuth shift"]
    M["Model factory<br/>early / late / conv3d / convlstm"]
    L["Loss<br/>last-frame label<br/>+ optional per-frame aux loss"]
    CACHE --> DS --> TF --> GPU --> M --> L
```

## Data

### `data/dataset.py` — no change

`TornadoDataset._read_file(n_frames=...)` already reads the last N frames and returns
`[time, tilt, az, rng]` arrays (with `tilt_last=False`), per-frame `label` and `time`. Only the
callers hard-code `n_frames=1`.

### `data/cache.py` — add the earlier frames beside the existing cache (done)

- **Keep the existing files untouched:** `radar.npy`, `mask.npy`, `meta.npz` and `COMPLETE` stay as
  they are. The baseline keeps reading exactly the same bytes, and nothing is rebuilt.
- **New files per year directory**, built by `deepnado-cache --frames 4`:
  - `radar_prev.npy`, shape `[N, 3, n_vars, tilt, az, rng]`: frames 1–3, in the same row order as
    `radar.npy`. Stored as float16 by default, or uint8 (`--prev-dtype`; see
    [hyperparameters](04-training-features-and-hyperparameters.md)).
  - `mask_prev.npy`, `[N, 3, tilt, az, rng]` uint8.
  - `meta_prev.npz`: per-frame labels and times for all 4 frames, plus the filenames (checked
    against `meta.npz` on load).
  - `PREV_COMPLETE`: written last. A year with `COMPLETE` but no `PREV_COMPLETE` works for 1-frame
    runs and raises the usual "build it with" error for multi-frame runs.
- **`CachedTornadoDataset(n_frames=...)`** (done) concatenates the frames it needs. A 2-frame run reads only
  the frame-3 slice of `radar_prev.npy`; because rows are contiguous per sample, that is one read of
  a third of the row.
- The cache-year keying (catalog `start_time` year, not path year) is unchanged.

### `data/loader.py`

- `get_dataloader(..., n_frames=1, frame_dropout=0.0, gpu_preprocess=False)`; `n_frames` is passed
  to whichever dataset is used. (Done for `n_frames`.)
- `remove_time_dim` stays for `n_frames == 1`. For more frames, a `keep_frames` transform (done)
  keeps the time axis: radar and mask become `[T, tilt, az, rng]`, and `label` becomes the last
  frame's label (as today). Still to do with the auxiliary loss: pass `frame_labels` (all T)
  through.
- **`gpu_preprocess`** (a hardware-driven change; see [Hardware fit](05-hardware-fit.md)): samples
  leave the loader as float16 radar and uint8 mask, with no coordinates and no azimuth shift. That
  halves the bytes sent over each GPU's PCIe x1 link and removes most of the per-sample CPU work.
  Off by default and at `n_frames: 1`, so the baseline's pipeline is byte-for-byte unchanged.
- Transforms that take arguments remain classes, so they pickle into worker processes.

### `data/preprocess.py`

- `random_azimuth_shift` already draws one shift per sample and shifts along the azimuth axis
  (`-2` with tilt first). With the time axis in front, `[T, tilt, az, rng]`, the same axis and the
  same single draw apply the **same shift to every frame**, which is what's needed: a rotated
  scene, not frames rotated differently. A test pins this (done).
- New `frame_dropout(d, p)`: with probability `p`, pick one earlier frame `k` (never the last) and
  overwrite it with frame `k + 1`, imitating a repeated scan. Training only.
- New `difference_channels` (used inside the model, after normalization, so it can run on the GPU).
- `compute_coordinates` is unchanged: the patch is the same for every frame, so one set of
  coordinates (r, 1/r) serves all of them. With `gpu_preprocess` the same function runs on the GPU.

## Model

### `models/baseline.py` — small, backward compatible

- `TornadoLikelihood` is unchanged for one frame. Its input-channel count already comes from the
  `shape` argument, which early fusion reuses (`(vars + 1) × tilt × T` channels).
- `VggBlock` gains an optional `batchnorm=False`. When on, a `BatchNorm2d` follows each CoordConv
  layer. `coordconv.py` is vendored verbatim and applies its ReLU inside the layer, so the
  BatchNorm goes after the activation; a small wrapper applies it to the image part of the
  `(x, coords)` tuple. Off by default, so v4 checkpoints load with the same state-dict keys.
- `forward` is split into `encode(x, c, upto_block)` and `decode(x, c, from_block)` so the temporal
  wrappers can reuse the blocks without copying them. `forward` = `decode(encode(...))`, after
  `stack_inputs`, which works on any leading axes (done; outputs and keys are unchanged).

### `models/temporal.py` — new

`EarlyFusion`, `LateFusion`, `Conv3dFusion`, `ConvLSTMFusion` and `AttentionFusion` (a
`torch.nn.TransformerEncoder` over the block-3 feature tokens; **done**, a subclass of
`TornadoLikelihood`; `Conv3dFusion` **done** too; the others are not built), each built from the baseline's
blocks and `CoordConv2D`; see [Architectures](03-architectures.md). Each takes the same input dict
with radar shaped `[batch, T, tilt, az, rng]` and returns a likelihood map `[batch, 1, 8, 15]`
(or `[batch, T, 8, 15]` with the auxiliary loss on), so the head, the max pooling and the metrics
in `trainer.py` don't change.

### `models/coordconv.py` — no change

It stays a verbatim copy of the MIT-LL file.

## Training

### `trainer.py`

- **Model factory** (`build_model`, done) keyed by `n_frames` and `temporal.fusion`: one frame
  always builds `TornadoLikelihood`. The checkpoint now stores the config (`hyper_parameters`) so
  scripts can rebuild the right model.
- **`on_after_batch_transfer`** (a LightningModule hook that runs on the GPU after the batch
  arrives) does the `gpu_preprocess` work: float16→float32, coordinates, and the per-sample
  azimuth shift (training only), using a generator seeded from `seed` and the GPU rank.
- **Loss:** unchanged for the main label. With `temporal.aux_loss_weight` > 0, add λ × the mean
  loss over earlier frames' labels (same label smoothing and sample weights). Validation and test
  metrics use the last frame only, as now.
- **`sync_batchnorm=True`** on the Lightning `Trainer` when `batchnorm` is on, so statistics are
  computed over all 6 GPUs.
- **`accumulate_grad_batches`** (done) passed to the `Trainer` (for memory; see
  [Hardware fit](05-hardware-fit.md#gpu-memory)).
- **Config:** `n_frames`, `batchnorm`, `gpu_preprocess` and `accumulate_grad_batches` at the top
  level; everything that only applies to more than one frame in a nested `temporal` block
  ([hyperparameters](04-training-features-and-hyperparameters.md#new-config-keys)).
  `validate_log_config` checks the block (no `temporal` block with `n_frames: 1`, no unknown keys,
  valid combinations). New keys are logged to MLflow as params, the nested ones flattened as
  `temporal.<key>`. (Done for `n_frames`, `accumulate_grad_batches` and the attention keys.)
- Unchanged: the gap rule and early stop, checkpoint selection, `report_best_checkpoint`, the test
  pass, the LR schedules.

### `visuals.py`

Done so far: multi-frame batches plot the latest frame. Planned: the radar gallery and the worst
false alarms / misses show all T frames of a sample side by side,
so a reviewer can see what the model saw. The charts don't change.

## Scripts

- **`scripts/compare_tornet.py`** (done) builds each checkpoint's model from its saved hyperparameters
  (including `n_frames` and the `temporal` block) and loads the matching number of frames, so temporal
  and baseline checkpoints can share one comparison table.
- **`scripts/bench_temporal.py`** (new): the Phase 0 hardware benchmarks in
  [Hardware fit](05-hardware-fit.md#phase-0-benchmarks).
- **`scripts/baseline_report.py`** is reused, or a sibling `temporal_report.py` written, for the
  temporal PDF report.

## Configs and docs

- New series `config/temporal/tN_<description>.json` with its own index, same never-edit rule as
  `config/baseline/`, MLflow experiment `temporal` (see [Experiment plan](06-experiment-plan.md)).
- When implemented: the config reference in `docs/06-operations.md`, the data pipeline and model
  pages, the known-issues table ("Only the last frame is used" goes), `README.md` and `CLAUDE.md`.

## Tests to add

| Test | Guards |
| --- | --- |
| Shapes for each fusion mode and T = 1, 2, 4, channels first | Silent wrong layouts (the AUC 0.5 failure in `test_baseline.py`'s history) |
| `n_frames: 1` builds the same model and state-dict keys as today; v4 checkpoint loads | Backward compatibility |
| Azimuth shift moves every frame by the same amount | Frames staying aligned with each other |
| Frame dropout never touches the last frame, and is off in validation | Label integrity |
| Cache build and read round trip with `--frames 4`; `PREV_COMPLETE` handling | Cache format |
| `gpu_preprocess` gives the same tensors as the CPU path (with no shift) | The GPU path matches the CPU path |
| Auxiliary loss is zero-weight by default and uses `frame_labels` | Default behaviour unchanged |
