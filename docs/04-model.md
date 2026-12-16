# 4. Model

The model, `TornadoLikelihood` in `src/deepnado/models/baseline.py`, is a **convolutional neural
network** adapted from the TorNet CNN baseline. It takes one radar sample and produces a small map
of tornado scores. `LightningWrapper` in `trainer.py` reduces that map to one probability.

## A CNN in brief

A convolution layer slides a small filter (here 3×3 cells) over an image. At each position it
computes a weighted sum of the cells under the filter, across all input channels, and writes one
number to the output. A layer has many filters, each producing its own output channel ("feature
map"). The filter weights are not designed by hand: training learns them.

Stacking layers builds up complexity. Early layers respond to simple local patterns (a sharp change
in velocity between adjacent cells); later layers combine those into larger structures (a rotation
couplet next to a debris signature). Between stages, **pooling** halves the resolution, so each
later cell "sees" a larger area of the original patch (its **receptive field**). After each
convolution a **ReLU** (`max(0, x)`) is applied; without some non-linearity, a stack of layers would
collapse into one linear operation.

## Overall structure

```mermaid
flowchart TB
    IN["Inputs<br/>6 variables × 2 tilts + 2 mask channels<br/>[B, 14, 120, 240]<br/>+ coordinates [B, 2, 120, 240]"]
    N["Normalize each variable to ~[0, 1]<br/>NaN → −3 (background flag)"]
    B1["VggBlock 1: 2× CoordConv 3×3, 48 filters<br/>maxpool ↓2, dropout 0.1<br/>→ [B, 48, 60, 120]"]
    B2["VggBlock 2: 2× CoordConv, 96 filters<br/>→ [B, 96, 30, 60]"]
    B3["VggBlock 3: 3× CoordConv, 192 filters<br/>→ [B, 192, 15, 30]"]
    B4["VggBlock 4: 3× CoordConv, 384 filters<br/>→ [B, 384, 8, 15]"]
    H["Head: 1×1 conv 384→512, ReLU, 1×1 conv 512→256, ReLU"]
    O["conv_out: 1×1 conv 256→1<br/>likelihood map [B, 1, 8, 15]"]
    MP["Global max pool → z  [B]"]
    P["Logits [−z, z] → softmax → P(tornado)"]

    IN --> N --> B1 --> B2 --> B3 --> B4 --> H --> O
    O -->|"in LightningWrapper"| MP --> P
```

The network has about 4.7 million trainable parameters at the default `start_filters=48`, the
TorNet paper's width, which the block widths above assume. The config's `start_filters` sets the
first block's width, and each later block doubles it. 64 (about 8.1 million parameters) was tried
in earlier runs; 48 is the project's standard.

## Input preparation

**Normalization.** Variables have very different ranges (velocity spans ±60 m/s, correlation
0.2–1.04). Each is rescaled with `(x − min) × 1/(max − min)` using the fixed ranges in
`CHANNEL_MIN_MAX` (`common/constants.py`), so typical values fall in roughly [0, 1]. Networks train
much better when inputs share a scale. The TorNet reference model (the released Keras CNN) uses
the same min/max constants but maps them to [−1, 1], as `(x − mid) / half-range`, so the −3
"no data" flag sits 2 below its valid range there and 3 below ours. A network can absorb the
difference; `scripts/score_reference.py` uses the reference's own mapping when it scores the
released weights.

**Missing data.** Cells with no echo are NaN in the data. NaN would poison every downstream sum, so
they are replaced with −3, a value outside the normal range that the network can learn to read as
"nothing here".

**Stacking.** The six normalized variables (2 tilts each, so 12 channels) are concatenated with the
range-folded mask (2 channels) into one 14-channel image. As far as the network is concerned, a
"pixel" is one azimuth/range cell and its 14 channels are everything measured there.

## CoordConv

A standard convolution is **translation invariant**: the same filter is applied everywhere, so it
cannot know where it is in the image. That is usually what you want in photos, where a cat is a cat
anywhere in the frame. Radar data is different. The polar grid stretches with distance: at 10 km a
0.5° azimuth bin is ~90 m wide, at 60 km it is ~520 m. A tornado signature looks bigger and sharper
close to the radar.

`CoordConv2D` (vendored unchanged from mit-ll/tornet in `models/coordconv.py`) fixes this by
appending the coordinate channels (`r` and `1/r`) to the input of every convolution:

```mermaid
flowchart LR
    X["feature map x<br/>[B, C, H, W]"] --> CAT(("concat"))
    CC["coordinates c<br/>[B, 2, H, W]"] --> CAT
    CAT --> CONV["Conv2d 3×3<br/>(C+2) → C_out"] --> RELU["ReLU"] --> XO["x'"]
    CC --> CO["c (passed through)"]
```

Filters can then learn behaviour that depends on distance. The coordinates are max-pooled alongside
the features at each block, so they keep matching the feature map's resolution.

## VGG-style blocks

The block structure follows **VGG**, a classic image-classification design: a few 3×3 convolutions,
then a 2× downsample, with the filter count doubling at each stage (64 → 128 → 256 → 512). Each
`VggBlock`:

1. runs 2 or 3 `CoordConv2D` layers with "same" padding (output size = input size);
2. max-pools features and coordinates by 2 with TensorFlow-style "same" padding
   (`maxpool2d_same`), so odd sizes round up (15 → 8);
3. applies **dropout** in training: randomly zeroes a fraction of activations each step (the config's
   `dropout`, default 0.1, so 10%), so the network can't rely on any one feature, which reduces
   overfitting.

## From likelihood map to a decision

The last layers are 1×1 convolutions, which mix channels independently at each location. The output
is a coarse **8 × 15 map** where each cell scores "tornado here?" for a region of the original patch.

`LightningWrapper` turns the map into one answer:

1. **Global max pool**: take the highest score anywhere in the map, `z`. The reasoning is that a
   sample is tornadic if a tornado is anywhere in it. This is the `head: "maxpool"` setting.
2. **Two-class logits** `[−z, z]`, so a standard cross-entropy loss can be used. Softmax of
   `[−z, z]` gives `P(tornado) = sigmoid(2z)`.
3. **Threshold** at 0.5 for accuracy/precision/recall. AUC and AUCPR use the raw probability.

Because the model outputs a spatial map before pooling, it also offers some localization: the
argmax cell suggests where in the patch the model "saw" the tornado. Nothing uses this yet.

## Input/output contract

| | Shape | Layout |
| --- | --- | --- |
| Each radar variable | `[B, 2, 120, 240]` | `[batch, tilt, azimuth, range]`, channels first |
| `range_folded_mask` | `[B, 2, 120, 240]` | same |
| `coordinates` | `[B, 2, 120, 240]` | `r`, `1/r` |
| Output of `TornadoLikelihood` | `[B, 1, 8, 15]` | unbounded scores (logits) |
| Output of `LightningWrapper` step | `[B, 2]` | `[−z, z]` logits |

Feeding tilt-last data (`[B, 120, 240, 2]`) does not raise an error but produces a model that cannot
learn. See [Data pipeline](03-data-pipeline.md#2-read-one-sample-from-disk).

`TornadoLikelihood.forward` is three steps that other models reuse: `stack_inputs` (normalize,
NaN → −3, concatenate variables and mask on the channel axis), `encode(x, c, upto_block)` (blocks 1
to K) and `decode(x, c, from_block)` (the remaining blocks and the head).

## Temporal model: CNN + transformer

`models/temporal.py`'s `AttentionFusion` (`temporal.fusion: "attention"`) sees the
last T frames of a sample (T = 1 is the control with the transformer but no history). It subclasses `TornadoLikelihood`, so it has the same blocks, head and
state-dict keys, plus `time_embedding` and `transformer.*` (~0.9 M parameters at 48 filters).

```mermaid
flowchart LR
    F["frames 1–T<br/>[B, T, tilt, az, rng]"] --> E["blocks 1–3, shared weights<br/>(frames folded into the batch)"]
    E --> T["T × 15 × 30 tokens of 192<br/>+ learned time embedding"]
    T --> A["transformer encoder<br/>full space-time attention"]
    A --> L["latest frame's tokens<br/>→ 192 × 15 × 30 map"]
    L --> B4["block 4 + head"] --> M["[B, 1, 8, 15] map"]
```

A **transformer** layer lets every token (one frame's feature vector at one grid cell) take a
weighted mix of every other token, with weights computed from how similar their contents are
("attention"). Here that means a feature in the latest frame can find the same rotation in an
earlier frame even where the storm has moved. The encoder is pre-norm (LayerNorm before attention
and the feed-forward part), GELU, feed-forward width 4 × 192, with `attention_dropout` inside.

**Starting point (`attention_identity_init`).** A transformer layer adds its output to the
tokens it reads (a *residual* connection). With PyTorch's default initialization, and a final
LayerNorm that rescales every token to the same size, the transformer starts out replacing the
CNN features rather than adding to them: measured on real data, its updates were 2–5× the size
of the block-3 features, and block 4's input kept only ~20% of their direction, from the first
step to the last epoch. t1–t6 were trained that way, and t6's seeds varied four to five times
as much as the baseline's (slow, seed-dependent starts). With `attention_identity_init: true`
each layer's last projections (attention output, feed-forward output) start at zero and there is
no final LayerNorm, so at the start block 4 sees the latest frame's block-3 features (plus a
small time embedding), exactly as in the baseline, and training learns how much to add from the
earlier frames. The default stays false so t1–t6 and their checkpoints rebuild unchanged.
The output map has the baseline's shape, so the head, the max pooling and the metrics are unchanged.

| | Shape |
| --- | --- |
| Each radar variable, `range_folded_mask` | `[B, T, 2, 120, 240]` (oldest frame first) |
| `coordinates` | `[B, 2, 120, 240]` (one set for all frames) |
| Output | `[B, 1, 8, 15]` |

Feeding a different number of frames than the model was built for raises an error. The design and
the other architectures considered are in [Architectures](temporal_model/03-architectures.md).

## Temporal model: (2+1)D convolution

`Conv3dFusion` (`temporal.fusion: "conv3d"`) mixes the frames early instead. A **(2+1)D
convolution** splits a filter that would slide over space and time into two cheaper steps: a 3×3
filter over space, then a filter over time only (3 frames wide, 1 × 1 in space).

```mermaid
flowchart LR
    F["frames 1–T"] --> S["blocks 1–2: each 3×3 layer per frame,<br/>then a filter across frames"]
    S --> C["stack the T maps,<br/>1×1 conv → 96 channels"]
    C --> B34["blocks 3–4 + head"] --> M["[B, 1, 8, 15] map"]
```

Each filter across frames starts as a pass-through, so the untrained model reads every frame the
way the baseline reads one. It adds 106 k parameters. Its weakness is the counterpart of the
transformer's strength: the filter across frames compares the *same* position in each frame, and
the storm moves.

## Temporal model: early fusion

`EarlyFusion` (`temporal.fusion: "early"`) is the simplest way to give the CNN the history: the T
frames are stacked as input channels (14 per frame, oldest first), so block 1's first convolution
reads 56 channels at T = 4 instead of 14. Everything after that first convolution is the baseline,
with the default initialization. It adds 18 k parameters. It was run as a control (t9: three of
five seeds, test AUCPR ~0.33, still rising at epoch 10, so untuned and underfit), then dropped by the user's choice on 2026-12-16;
the paper does not use it.

```mermaid
flowchart LR
    F["frames 1–4<br/>4 × 14 × 120 × 240"] --> C["stack channels<br/>56 × 120 × 240"] --> B["blocks 1–4 + head"] --> M["[B, 1, 8, 15] map"]
```
