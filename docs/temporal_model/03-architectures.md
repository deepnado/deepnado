# 3. Architectures

Five ways to combine the frames: four convolutional ones, from simplest to most explicitly
temporal, and a CNN + transformer hybrid. All five reuse the baseline's VGG-style blocks
(`VggBlock`, built from `CoordConv2D`), its 1×1 head and its max-pooled output, and all keep 48
start filters. The baseline itself has ~4.7 M parameters and, at batch 32,
takes 189 ms per training step on a GTX 1070 (the slowest card).

The baseline, for reference (shapes per sample, channels first):

| Stage | Output | Notes |
| --- | --- | --- |
| Input | 14 × 120 × 240 | 6 radar variables + range-folded mask, × 2 tilts |
| Block 1 (2 convs, pool) | 48 × 60 × 120 | |
| Block 2 (2 convs, pool) | 96 × 30 × 60 | receptive field ~14 px |
| Block 3 (3 convs, pool) | 192 × 15 × 30 | receptive field ~40 px |
| Block 4 (3 convs, pool) | 384 × 8 × 15 | receptive field ~90 px |
| Head (1×1 convs) | 1 × 8 × 15 | likelihood map, then max-pooled to one score |

Block 1 does about 17% of the compute but holds most of the stored activations, because it runs at
full resolution. That matters for the memory of any design that runs block 1 once per frame.

Costs below are measured where marked (one GPU, random inputs, forward + backward + AdamW; see
[Hardware fit](05-hardware-fit.md)) and estimated from operation counts otherwise.

## Early fusion (`temporal.fusion: "early"`) — done

Stack the T frames along the channel axis: input `[batch, 14·T, 120, 240]`. Only the first
convolution of block 1 changes, to accept 56 channels instead of 14 at T = 4.

```mermaid
flowchart LR
    F["frames 1–4<br/>4 × 14 × 120 × 240"] --> C["stack channels<br/>56 × 120 × 240"] --> B1["block 1<br/>(wider first conv)"] --> B2["blocks 2–4"] --> H["head → score"]
```

Implemented as `EarlyFusion` (2026-12-15), without the difference-channel variant, as the cheap
multi-frame control for the paper review: t9 (`config/temporal/t9_early_4f_10ep.json`, seeds 6–10,
t7's recipe, default initialization). Seeds 6–8 reached test AUCPR 0.317–0.339: they learned
slowly and were still rising at epoch 10 (underfit, untuned). t9 was then dropped by the user's choice on 2026-12-16 and
is not in the paper; a fair comparison would need a longer schedule or a start as the 1-frame model
(zero weights for the earlier frames' input channels).

- **Parameters:** +18 k (+0.4%): 4 683 553 at 48 filters.
- **Compute:** +10% at T = 4 (208 vs. 189 ms/step on a 1070, measured). Memory unchanged (3.06 GiB).
- **Strength:** cheapest, smallest change, easiest to attribute.
- **Weakness:** the storm moves up to ~35–55 px between frames 1 and 4 when it moves along the
  beam (9–14 km over 250-m gates; across the beam at 100 km it is ~10–15 azimuth bins), beyond the
  first layer's 3×3 view, so motion is mixed into the input before anything can align it. Deeper
  layers see far enough (receptive field ~44 px after block 3), so whether this matters is still
  an empirical question (t9 did not settle it; see above).
- **Variant: difference channels** (`temporal.difference_channels: true`): add `f2−f1, f3−f2, f4−f3`
  as 42 more input channels at T = 4, computed after normalization. +18 k parameters, ~+10%
  compute. It hands the network change directly, though, with motion, mostly the change from
  displacement.

## Late fusion (`temporal.fusion: "late"`)

Run blocks 1 to K on every frame with **shared weights** (one set, applied to each frame as if the
frames were extra samples in the batch), then concatenate the T feature maps along channels,
reduce them back to the normal width with a 1×1 convolution, and continue with the remaining blocks
and the head. `temporal.fusion_block` = K, default 3.

```mermaid
flowchart LR
    F["frames 1–4"] --> R["fold frames into the batch<br/>(4·batch) × 14 × 120 × 240"]
    R --> E["blocks 1–3<br/>shared weights"]
    E --> U["unfold<br/>batch × (4·192) × 15 × 30"]
    U --> M["1×1 conv<br/>→ 192 channels"]
    M --> B4["block 4"] --> H["head → score"]
```

| `fusion_block` | Combined at | Block-4 view after combining | Extra params | Compute vs. baseline | Peak memory, batch 32 |
| --- | --- | --- | --- | --- | --- |
| 2 | 30 × 60 | blocks 3–4 span ~90 px | +37 k | ~2.8× (538 ms, 1070, measured) | 7.56 GiB (measured) |
| 3 (default) | 15 × 30 | block 4 spans ~90 px | +148 k | ~3.4× (596 ms, 1080, measured) | 7.56 GiB (measured) |
| 4 | 8 × 15 | head only (1×1) | +590 k | ~4× (estimated) | ~8 GiB (estimated) |

- **Strength:** each frame is read the same way as the baseline reads one; frames meet where filters
  are wide enough to relate a storm to where it was. Block 4 combines them spatially, not just per
  pixel.
- **Weakness:** ~3–4× the compute, and memory near the 8 GB limit at batch 32, because block 1 runs
  on four times as many images. That needs gradient accumulation or activation checkpointing; see
  [Hardware fit](05-hardware-fit.md#gpu-memory).
- `fusion_block: 4` combines only in the 1×1 head, so it can't relate positions across frames;
  include it only if K = 3 clearly beats K = 2, to see where the trend stops.

## (2+1)D convolution (`temporal.fusion: "conv3d"`) — done

Implemented as `Conv3dFusion` (2026-12-04). Two choices the design left open: a ReLU follows each
convolution across frames, and each one starts as the identity (it passes each frame through
unchanged), so at the start of training blocks 1–2 read every frame exactly as the baseline reads
one, and the model learns how much to mix them. Measured: +106 k parameters (69 k across frames,
37 k in the 1×1 merge), 447 ms per 16 samples on a GTX 1080 and 545 ms on a 1070 (attention: 619 /
760), 5.34 GiB peak at batch 16; batch 32 does not fit.

Keep the frame axis inside blocks 1–2. Each convolution becomes a spatial 3×3 convolution applied
per frame (shared weights, as in late fusion) followed by a convolution across the frames only
(kernel 3 in time, 1×1 in space). After block 2 the frame axis is collapsed with a 1×1 convolution
over the stacked frames, and blocks 3–4 run as in the baseline.

```mermaid
flowchart LR
    F["frames 1–4"] --> S1["block 1: 3×3 per frame<br/>+ conv across frames"] --> S2["block 2: same"] --> C["collapse frames<br/>(1×1 conv)"] --> B34["blocks 3–4"] --> H["head → score"]
```

- **Parameters:** +~70 k (estimate; 106 k measured with the merge). **Compute:** ~2.7× (estimated). **Memory:** like late fusion at K = 2.
- **Idea:** lets features exchange information between neighbouring frames early, at every layer,
  instead of once.
- **Weakness:** the temporal filter still mixes the *same position* across frames, and at blocks
  1–2 a position covers only 5–14 px. It can learn "change here", not "this moved there".

## ConvLSTM (`temporal.fusion: "convlstm"`)

Run blocks 1–2 per frame with shared weights, then feed the four 96 × 30 × 60 feature maps in time
order through a ConvLSTM layer: it keeps a hidden feature map and updates it from each new frame
with 3×3 convolutions, so it can carry "what was here 5 minutes ago" forward. Its final hidden
state goes to blocks 3–4 and the head.

```mermaid
flowchart LR
    F1["frame 1"] --> E1["blocks 1–2"] --> L1["ConvLSTM step"]
    F2["frame 2"] --> E2["blocks 1–2"] --> L2["ConvLSTM step"]
    F3["frame 3"] --> E3["blocks 1–2"] --> L3["ConvLSTM step"]
    F4["frame 4"] --> E4["blocks 1–2"] --> L4["ConvLSTM step"]
    L1 --> L2 --> L3 --> L4 --> B34["blocks 3–4"] --> H["head → score"]
```

- **Parameters:** +~670 k (+14%), the most of any option. **Compute:** ~3× (estimated; the four
  steps run one after another). **Memory:** like late fusion at K = 2.
- **Idea:** the most explicit model of time: order matters, and the state can track a developing
  feature. Common in radar nowcasting.
- **Weakness:** biggest change, most parameters (more to overfit), slowest; with only 4 steps its
  advantage over simply concatenating 4 frames may be small.

## CNN + transformer (`temporal.fusion: "attention"`)

With `n_frames: 1` the same model is a control (done, t8): the transformer attends over the latest
frame's 450 tokens only, so it has the transformer and the recipe but no history.

Late fusion's encoder with attention as the way frames are combined. Blocks 1–3 run on each frame
with shared weights, exactly as in late fusion. The four 192 × 15 × 30 feature maps become
4 × 450 = 1,800 **tokens** (one per frame and position, each a 192-number feature vector), and a
learned **time embedding** is added to each so the model knows which frame a token came from.
A small transformer encoder (2 layers, 4 attention heads, width 192) lets every token look at
every other token, in every frame. The frame-4 tokens, now informed by all four frames, are
folded back into a 192 × 15 × 30 map for block 4 and the head.

```mermaid
flowchart LR
    F["frames 1–4"] --> E["blocks 1–3<br/>shared weights"]
    E --> T["1,800 tokens<br/>4 frames × 15 × 30<br/>+ time embedding"]
    T --> A["transformer encoder<br/>2 layers, 4 heads<br/>full space-time attention"]
    A --> L["frame-4 tokens<br/>→ 192 × 15 × 30"]
    L --> B4["block 4"] --> H["head → score"]
```

- **Parameters:** +~0.9 M (+19%). **Compute:** ~2.3× late fusion (749 ms per 16 samples on a
  GTX 1070, measured, vs. 323 ms). **Memory:** 5.29 GiB at batch 16 (measured), so batch 16 × 2
  like the other heavy arms.
- **Idea:** **attention** matches *content*: a feature in frame 4 can directly find the same
  rotation in frame 1 at a *different* position, wherever the storm has moved within the 15 × 30
  grid (each cell covers 8 × 8 input pixels). That answers the storm-motion problem head on,
  where the convolutional arms rely on wide receptive fields. Comparing it with late fusion,
  which has the same encoder and the same fusion point, isolates one question: attention vs.
  concatenation.
- **Why full space-time attention, not "divided":** divided attention (across time at each
  position, then across space within each frame) was measured at 645 ms vs. 749 ms, only ~15%
  cheaper, but its time step compares the *same* position across frames, the blind spot of the
  (2+1)D arm.
- **Weakness:** the most new parameters and the weakest built-in assumptions, so it is the arm
  most likely to overfit on ~13,900 tornado samples; it starts with attention dropout 0.1 and
  follows the gap rule like the others. With only 4 frames, attention across time alone adds
  little; the value is in attending across time *and* space.
- **On Apple silicon** most of its compute is still the CNN blocks (~70% of the operations); the
  transformer is ~22%. See [Appendix A](appendix-a-macbook-m5-max.md).

### Other CNN + transformer designs considered

| Design | How it works | Why not here |
| --- | --- | --- |
| Temporal transformer on pooled features | CNN per frame → one vector per frame → transformer over the 4 vectors | Pools away *where* things are before comparing frames; 4 tokens is too short a sequence to need attention |
| Divided space-time attention (TimeSformer-style) | Alternate attention across time per position and across space per frame | Measured; ~15% cheaper but weaker on motion (above) |
| Attention earlier (after block 2, 30 × 60) | Same as the chosen design, one block earlier | 7,200 tokens: ~16× the attention cost and memory. A follow-up if attention wins |
| Hybrid ViT (ViT-style transformer on a CNN stem) | Small CNN stem, then most layers are a transformer | A new backbone, not a temporal change: confounds the comparison and needs far more data |
| Axial / windowed attention (Swin-style) | Attention within local windows or along one axis at a time | Cheaper at high resolution, not needed at 1,800 tokens |
| Pretrained ViT / VLM encoder | Large image-pretrained encoder, fine-tuned | Parked until after the temporal work (SME idea) |
| CNN-LSTM / CNN-GRU | Pooled CNN features per frame through a recurrent layer | Covered in spirit by the ConvLSTM arm, which keeps spatial detail |

## Will 3D convolution, ConvLSTM or attention make a difference?

Honestly, unknown, and the plan treats it as a question to measure, not assume. Reasons to doubt it:
the sequence is only 4 frames long, so concatenation (late fusion) can already see all of them at
once; and the extra parameters pull against the overfitting limit. Reasons it might help: (2+1)D
and ConvLSTM build in the order of the frames, ConvLSTM can carry a feature forward as the storm
moves, and attention can match a feature across frames at different positions.

The rule for the paper: an arm counts as better only if its test AUCPR beats late fusion's by more
than the seed-to-seed spread (about 0.008 for v4) in the single-seed screen, **and** it holds up
over 5 seeds with Welch's t-test. Otherwise it is reported as "no measurable gain", which is a
useful result in its own right: the simpler model is enough.

## Shared details

- **Coordinates (CoordConv):** one (r, 1/r) set for all frames, since the patch doesn't move.
- **Missing data:** NaN is replaced by the background value −3 after normalization, as now, for
  every frame.
- **Output:** a 1 × 8 × 15 likelihood map (T × 8 × 15 with the auxiliary loss), max-pooled to one
  score per frame.
- **Dropout** stays after each block's pooling at 0.1, applied per frame in the shared blocks.
