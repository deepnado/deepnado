# 1. Design overview

## Why use time

A tornado comes out of a rotating storm, and the rotation usually tightens and strengthens over
minutes before the tornado forms. One radar snapshot shows where rotation is *now*; a sequence shows
whether it is growing, shrinking or moving. Forecasters read radar this way, looping through scans.
The TorNet paper trained on the last frame only and named the other frames as future work. A
web search on 2026-12-01 found no published model that feeds multiple TorNet frames as input (one
Lincoln Lab AMS 2025 abstract could not be read; recheck before claiming novelty).

## What the four frames are

Each TorNet file holds 4 frames, stamped exactly 300 s apart in every one of the 203,133 files, so
a sample covers 15 minutes. Each frame has its own label (`frame_labels`), and about 12,300 samples
become tornadic part-way through. A frame's data is the radar sweep nearest *before* its stamp, so
the true scan time jitters by up to several minutes, and 0.8% of samples repeat a scan. Details:
[Data pipeline: the four time frames](../03-data-pipeline.md#the-four-time-frames).

All four frames cover the **same patch of sky**: one set of azimuth and range bounds per file
(`az_lower`, `az_upper`, `rng_lower`, `rng_upper`). The patch does not follow the storm.

## The storm-motion problem

Storms move, typically 10–15 m/s. Over the 15 minutes from frame 1 to frame 4 that is 9–14 km. A
range gate is 250 m and an azimuth bin is 0.5° (about 260 m at 30 km range), so the storm shifts by
roughly **35–55 pixels** across the 120 × 240 image. Two consequences:

- A pixel in frame 1 and the same pixel in frame 4 are usually not the same part of the storm.
  Subtracting them gives mostly "the storm moved", not "the storm changed".
- A 3×3 filter at full resolution sees a 3-pixel neighbourhood. If the frames are stacked as input
  channels (early fusion), the first layers can't line the storm up across frames; only deeper
  layers, whose view is wider, can relate them.

Each block of the baseline network halves the image size, so a filter deep in the network covers
more of the original image. Its **receptive field** (how many input pixels one output depends on)
grows to about 14 pixels after block 2, about 40 after block 3 and about 90 after block 4. That is
why late fusion combines frames after block 3: the block-4 filters that read the combined features
span ~90 pixels, more than the storm's motion.

This is the question the architecture comparison answers: does it matter *where* the frames meet?

```mermaid
flowchart LR
    subgraph Baseline["Baseline (v4)"]
        B4["frame 4"] --> BN["CNN"] --> BS["score"]
    end
    subgraph Early["Early fusion"]
        E1["frames 1–4<br/>stacked as channels"] --> EN["CNN<br/>(wider first layer)"] --> ES["score"]
    end
    subgraph Late["Late fusion"]
        L1["frame 1"] --> S1["shared blocks 1–3"]
        L2["frame 2"] --> S2["shared blocks 1–3"]
        L3["frame 3"] --> S3["shared blocks 1–3"]
        L4["frame 4"] --> S4["shared blocks 1–3"]
        S1 & S2 & S3 & S4 --> F["combine"] --> LB["block 4 + head"] --> LS["score"]
    end
```

The four "shared blocks" boxes are one set of weights used four times. The (2+1)D, ConvLSTM and
CNN + transformer options are in [Architectures](03-architectures.md). The CNN + transformer
replaces late fusion's "combine" step with attention, which can match a feature across frames at
different positions: a direct answer to the motion problem.

## What must not change

To make the comparison with the baseline fair, these stay fixed:

- **`n_frames: 1` reproduces v4.** With one frame, the code takes today's path and the model is
  today's `TornadoLikelihood`, so old configs and checkpoints keep working and v4 seed 1234 still
  scores test AUCPR 0.538.
- **The label** is still the last frame's label. Earlier frames' labels are used only by the
  optional auxiliary loss.
- **Data:** train split 2013–2022 with 10% of storm episodes held out for validation
  (`val_fraction: 0.1`), the whole test split 2013–2022 for the reported score.
- **Model size and schedule:** 48 start filters, 12 epochs, 32 samples per GPU per weight update
  (192 across the 6 GPUs), AdamW at 3e-4 with 1-epoch warmup and cosine decay.
- **Regularization:** dropout 0.1, weight decay 0.05, azimuth shift ±24 bins, label smoothing 0.1.
- **The overfitting rule:** checkpoint selection skips epochs whose train/validation AUCPR gap is
  over 0.05, training stops after 2 such epochs in a row, and every result reports its gap.
- **Seeds 1–5** for the final comparison, and the same test views as `scripts/compare_tornet.py`.

Changes beyond the frames themselves (BatchNorm, the auxiliary loss, frame dropout, difference
channels) are tested one at a time, each against a run without it, so each gain can be attributed.
BatchNorm also gets a 1-frame control run, because it could raise the score on its own.
