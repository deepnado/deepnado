# 4. Training features and hyperparameters

## New config keys

All are optional, and their defaults reproduce the baseline exactly, so existing configs don't
change. The keys that only mean something with more than one frame live in a nested **`temporal`**
block, so they stay visibly separate from the original hyperparameters. `n_frames` stays at the top
level: at 1 the model *is* the baseline, and there is nothing temporal to configure.

```json
{
    "n_frames": 4,
    "temporal": {
        "fusion": "late",
        "fusion_block": 3,
        "difference_channels": false,
        "frame_dropout": 0.0,
        "aux_loss_weight": 0.0
    },
    "batchnorm": false,
    "gpu_preprocess": true,
    "batch_size": 16,
    "accumulate_grad_batches": 2
}
```

(Only the new keys are shown; a real config also has all of v4's keys.)

### Top level

| Key | Type | Default | Values to try | What it does |
| --- | --- | --- | --- | --- |
| `n_frames` | int | `1` | 1, 2, 4 | How many frames, ending at the last one. 1 = baseline. |
| `batchnorm` | bool | `false` | true | BatchNorm after each CoordConv layer; turns on `sync_batchnorm`. Top level because the 1-frame BatchNorm control uses it too. |
| `gpu_preprocess` | bool | `false` | true for every T > 1 run | Do the float32 cast, coordinates and azimuth shift on the GPU. Top level because the 1-frame parity check uses it, and it is about the pipeline, not the model. |
| `accumulate_grad_batches` | int | `1` | 2 | Update the weights every N batches. Used with a halved `batch_size` when memory requires it. A general trainer setting. |

### Inside `temporal`

| Key | Type | Default | Values to try | What it does |
| --- | --- | --- | --- | --- |
| `temporal.fusion` | str | required | `early`, `late`, `conv3d`, `convlstm`, `attention` | Where and how frames are combined ([Architectures](03-architectures.md)). `attention` and `conv3d` are implemented; until the others are, it has no default and must be given. |
| `temporal.fusion_block` | int | `3` | 2, 3, (4) | `late` only: combine after this block. |
| `temporal.attention_layers` | int | `2` | 2 (1, 4 only if attention wins) | `attention` only: transformer encoder layers. |
| `temporal.attention_heads` | int | `4` | 4 | `attention` only: attention heads (192 / 4 = 48 numbers per head). |
| `temporal.attention_dropout` | float | `0.1` | 0.1, 0.2 | `attention` only: dropout inside the transformer; raise it first if the arm overfits. |
| `temporal.attention_identity_init` | bool | `false` | true | `attention` only: start the transformer as the identity (zeroed output projections, no final LayerNorm). Implemented after t6 found the default start unstable across seeds. |
| `temporal.difference_channels` | bool | `false` | true | `early` only: add frame-to-frame differences as input channels. |
| `temporal.frame_dropout` | float | `0.0` | 0.1, 0.2 | Training only: chance per sample of replacing one earlier frame with the next one. |
| `temporal.aux_loss_weight` | float | `0.0` | 0.3, 0.5 | Weight λ of the auxiliary loss on earlier frames' labels. |

### Validation rules (`validate_log_config`)

- A `temporal` block with `n_frames: 1` is an **error** unless its fusion is `attention`: that is
  the deliberate control with the transformer but no history (t8). Any other fusion on one frame
  would be a confusing mistake to find later.
- `n_frames` > 1 needs a `temporal` block naming its `fusion` (implemented: `conv3d`, `attention`,
  `early`); the other keys take the defaults above.
- Unknown keys inside `temporal` are an error (catches typos such as `fusion_blocks`).
- `fusion_block` with a fusion other than `late`, `difference_channels` with one other than
  `early`, or an `attention_*` key with one other than `attention`, is an error.
- MLflow params are flattened with a dot: `temporal.fusion`, `temporal.frame_dropout`, ...
- None of these names collide with existing keys.

How frames 1–3 are stored in the cache (`float16` or `uint8`) is a build-time choice,
`deepnado-cache --frames 4 --prev-dtype uint8`, not a training key.

### Batch size and memory

The version rule holds `batch_size` at 32 per GPU per weight update (192 across the 6 GPUs). The
late, (2+1)D and ConvLSTM arms don't fit 32 in 8 GB, so they run `batch_size: 16` with
`accumulate_grad_batches: 2`: two half batches, one update, still 32 per GPU and 192 in total. Only
BatchNorm notices the difference (it sees 16 per GPU, 96 across GPUs with `sync_batchnorm`).

## Hyperparameters carried over from v4

| Key | Value | Why it stays |
| --- | --- | --- |
| `start_filters` | 48 | Fixed project-wide; the paper's width |
| `epochs` | 12 | Fixed unless a config overfits |
| `batch_size` | 32 per GPU per update | Fixed |
| `learning_rate` | 3e-4, `lr_schedule: "cosine"`, `warmup_epochs: 1` | v4 settings |
| `dropout` | 0.1 | v4 |
| `weight_decay` | 0.05 | v4 |
| `augment_az_shift` | 24 | v4; the same shift for all frames |
| `label_smooth` | 0.1 | v4 |
| `max_train_val_gap`, `stop_after_gap_epochs` | 0.05, 2 | The overfitting rule |
| `w*` sample weights | as v4 | Same weighting by tornado strength |
| `val_fraction`, years, `seed` | 0.1, 2013–2022, 1234 (screen) / 1–5 (final) | Same data and seeds |

**If a temporal arm overfits** (stops on the gap rule, or its chosen epoch sits at the limit), the
fix is more regularization: first `temporal.frame_dropout`, then `dropout` back up to 0.2, then weight
decay. Not a looser gap limit. More inputs and (for ConvLSTM) more parameters make overfitting more
likely than in v4, which already finished at a gap of 0.048. Any such change is a new config
version and is reported with its gap.

## Features, explained

### Frame dropout

During training only, with probability `temporal.frame_dropout` a sample has one of its earlier frames
(chosen at random, never the last) replaced by a copy of the frame after it. That is exactly what a
repeated radar scan looks like, which already happens in 0.8% of samples.

- **Why:** it stops the model from depending on one particular earlier frame, a mild regularizer,
  and makes it robust to real repeated scans and to jitter in scan times.
- **Why copy, not blank:** a blank frame would be all "no data" (NaN → −3), which never happens in
  real data. A repeated frame does.
- **With the azimuth shift:** the shift is drawn once per sample and applied to all frames after
  frame dropout, so the copied frame is shifted the same way as the rest.
- **It also neutralizes a small label link in the real repeats.** Measured on the full cache
  (2026-12-03), real repeated scans are slightly more common in tornado samples than in nulls in
  the train split (1.12% vs. 0.73%; most of it from train/2020, 4.9% vs. 0.9%), but not in the
  test split (0.80% vs. 0.91%). By sample type: tornadoes 1.08%, random nulls 0.81%, warnings
  0.66%. That is too weak and too rare to matter much (a repeat raises the training chance of
  "tornado" from ~6.9% to ~10.3%, in 0.75% of samples) and it doesn't carry over to test. Still,
  the model shouldn't learn "repeated frame → tornado" from radar scheduling. At
  `frame_dropout: 0.1`, ~10% of training samples get an artificial repeat in every class, which
  swamps the natural 0.75% and its tilt. Uneven rates across years don't matter: training pools
  all years.

### Difference channels (early fusion only)

Adds `f2−f1`, `f3−f2`, `f4−f3` for every radar channel as extra inputs, computed after each variable
is normalized and its NaNs set to −3. Where both frames have no data the difference is 0; where one
frame has data and the other doesn't, the difference is large. The range-folded mask channels show
where that happens.

- **Why:** a convolution can learn to subtract frames on its own, but handing it the differences
  directly can make change easier to learn early in training.
- **Limit:** the storm's motion means most of the difference is displacement, not development.
  Expect a small effect; the run measures it.

### Per-frame auxiliary loss

Each file labels every frame (1 = a tornado within 3 minutes of that frame). With
`temporal.aux_loss_weight` = λ > 0, the head outputs one likelihood map per frame, and the loss becomes

`loss = loss(frame 4) + λ × mean(loss(frame 1), loss(frame 2), loss(frame 3))`

with the same label smoothing and sample weights. Metrics, checkpoint selection and the test score
use frame 4 only, as now.

- **Why:** about 12,300 samples turn tornadic part-way through. Asking the model to say *when* the
  tornado started is extra supervision about the build-up, at no labelling cost.
- **How each arm produces per-frame outputs:** late fusion, (2+1)D and ConvLSTM keep a per-frame
  feature map and add a small per-frame head; early fusion's head simply outputs T maps.
- **Risk:** for early fusion, predicting frame 2's label from all four frames lets it "peek" at later
  frames. That's fine as a training signal; it is never scored.

### BatchNorm

Normalization layers after each convolution, a recommendation already in
[Results and recommendations](../08-results-and-recommendations.md#4-add-normalization-layers-to-the-model).
It can allow a higher learning rate and regularizes mildly. Bundled here at the project owner's
request, but tested as its own step, with a **1-frame + BatchNorm control**, so the paper can say how
much of a gain comes from time and how much from BatchNorm.

- BatchNorm goes after the ReLU because the vendored CoordConv applies its activation internally.
- `sync_batchnorm` computes the statistics over all 6 GPUs (192 samples, or 96 with accumulation),
  not per GPU (32 or 16), which matters for small per-GPU batches.
- The learning rate stays at 3e-4 for the first BatchNorm run; raising it would be a separate
  version.

### `gpu_preprocess`

Not a modelling change: it moves the float32 conversion, the coordinate channels and the azimuth
shift from the CPU loader workers to the GPU. It's needed because, at 4 frames, the CPU and the
PCIe x1 links become the bottleneck ([Hardware fit](05-hardware-fit.md)). The result is the same
tensors; only the random number stream for the shift differs, so a 1-frame run with it on should
land within seed noise of v4, which Phase 0 checks.
