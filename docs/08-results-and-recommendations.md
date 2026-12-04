# 8. Results and recommendations

This page records what the full training runs scored, how they compare with the published TorNet
baseline, what their learning curves say about the model, and what to change next. Update it after
each full run that changes the picture.

The runs restarted on 2026-12-02 with the model fixed at **48 start filters** (the TorNet paper's
width, about 4.7 million parameters). Earlier results, from a 64-filter series, were removed.

## Goal

Find a config that **trains to completion without overfitting**:

- its whole schedule runs, without the early stop on the gap (an early stop counts as a failure),
- the gap (`train_AUCPR - val_AUCPR`) at its chosen epoch is at most 0.05, and
- among the configs that do both, it has the best test AUCPR (all nulls).

Every version trains for **12 epochs at batch size 32**; those two stay fixed while the other
settings vary, unless a config overfits. The passing config becomes the baseline for the seed runs
and the temporal work below.

## The runs

The configs and their results are listed in
[`config/baseline/README.md`](../config/baseline/README.md), and every run is in the MLflow
experiment `baseline`.

| Version | Change | Epochs run | Chosen epoch, gap | Test AUCPR | Result |
| --- | --- | --- | --- | --- | --- |
| v1 | 48 filters, AdamW 3e-4 with warmup and cosine decay, dropout 0.3, azimuth shift ±24, label smoothing 0.1, weight decay 0.05, 12 epochs, batch size 32 | 12 | 12, 0.030 | 0.521 | Completed within the gap; just under the paper |
| v2 | Learning rate 4e-4 | 12 | 12, 0.022 | 0.518 | Completed within the gap; no better than v1 |
| v3 | v1 with dropout 0.2 (was 0.3) | 12 | 12, 0.040 | 0.525 | Completed within the gap; level with the paper |
| v4 | Dropout 0.1 (was 0.2) | 12 | 11, 0.048 | 0.538 | Completed within the gap, at its edge; above the paper on every view |

The TorNet paper's CNN scores AUC-PD 0.529 (all nulls, mean of 5 seeds, standard deviation 0.009).
Our test AUCPR matches AUC-PD to within 0.0002, so the two can be compared directly.

v3 and v4 against the paper's CNN (`scripts/compare_tornet.py`, test split 2013–2022, single seed
1234 against the paper's 5-seed mean):

| View | Metric | Paper CNN | v3 (dropout 0.2) | v4 (dropout 0.1) |
| --- | --- | --- | --- | --- |
| All nulls | AUC | 0.876 | 0.883 | 0.887 |
| All nulls | AUC-PD | 0.529 | 0.525 | 0.538 |
| All nulls | CSI | 0.349 | 0.344 | 0.353 |
| Random nulls | AUC-PD | 0.744 | 0.770 | 0.779 |
| Warning nulls | AUC-PD | 0.570 | 0.558 | 0.570 |

Lowering dropout from 0.3 to 0.1 raised the test score step by step (0.521, 0.525, 0.538) while the
gap grew (0.030, 0.040, 0.048). v4 is at the edge of the limit (0.051 at epoch 12), so dropout can't
go lower at 12 epochs.
`scripts/compare_tornet.py` re-scores a checkpoint with all of the paper's metrics and views.

### v4 over 5 seeds: the baseline

v4 was re-run with seeds 1–5 to compare like-for-like with the paper's 5-seed mean. The full
write-up, with charts and per-epoch histories, is
[`baseline/baseline-report.pdf`](baseline/baseline-report.pdf); the per-seed rows are in
[`config/baseline/README.md`](../config/baseline/README.md#seed-runs).

- **All 5 trained the full 12 epochs** and chose a checkpoint within the gap limit. In seeds 1 and 5
  the gap went over 0.05 in epochs 11–12 (the stop rule fired on the last epoch), so the checkpoint
  fell back to epoch 9 and 10. Seed 5 also started slowly, trailing the others until about epoch 6,
  and scored lowest.
- **The single seed-1234 run (0.538) was a lucky draw.** Over 5 seeds, test AUCPR is 0.524 ± 0.008.

Mean ± standard deviation over 5 seeds against the paper's CNN, with Welch's t-test p-values:

| View | Metric | Paper CNN | v4 (5 seeds) | p | Verdict |
| --- | --- | --- | --- | --- | --- |
| All nulls | AUC | 0.876 ± 0.005 | 0.885 ± 0.003 | 0.02 | Higher |
| All nulls | AUC-PD | 0.529 ± 0.009 | 0.524 ± 0.008 | 0.38 | No significant difference |
| All nulls | CSI | 0.349 ± 0.007 | 0.340 ± 0.006 | 0.07 | No significant difference |
| Random nulls | AUC | 0.925 ± 0.006 | 0.935 ± 0.002 | 0.01 | Higher |
| Random nulls | AUC-PD | 0.744 ± 0.011 | 0.772 ± 0.006 | <0.01 | Higher |
| Random nulls | CSI | 0.516 ± 0.013 | 0.545 ± 0.003 | 0.01 | Higher |
| Warning nulls | AUC | 0.791 ± 0.005 | 0.796 ± 0.004 | 0.15 | No significant difference |
| Warning nulls | AUC-PD | 0.570 ± 0.007 | 0.558 ± 0.007 | 0.03 | Lower |
| Warning nulls | CSI | 0.362 ± 0.007 | 0.354 ± 0.005 | 0.09 | No significant difference |

**Verdict: comparable to the paper.** On the headline metric (AUC-PD, all nulls) the two are
within each other's run-to-run noise. Ours separates tornadoes from random storms better, and is
slightly worse at telling tornadoes from tornado warnings that didn't produce one, the hardest view.
This is the baseline the temporal model has to beat.

## Lessons carried over from the earlier series

These come from the removed 64-filter runs and shaped v1's config:

- **Without regularization, long runs overfit.** Augmentation (`augment_az_shift`), dropout, weight
  decay and label smoothing together kept the gap within the limit for about 13–20 epochs.
- **A learning rate of 5e-4 sometimes stalls.** Validation AUCPR sat at the base rate (about 0.09)
  for 5–7 epochs before the model started learning, at random: identical configs stalled in one run
  and not in another, and the stall cost about 0.04 test AUCPR. At 3e-4 every run learned from the
  first epoch.
- **Single runs are noisy.** Two runs of one config scored 0.503 and 0.540, so a difference of a few
  hundredths between single runs is not evidence. Use the seed runs to compare configs that are
  close.

## Throughput and stability

- About 7 minutes per epoch at 64 filters with the GPUs at 95–100% utilization, a little less at
  48. Augmentation runs in the data loader workers and costs nothing measurable.
- Runs finish without a lock-up under the power caps (150 W on the 1080s, 130 W on the 1070s). See
  [Hardware](hardware/test-rig.md#power).
- Mixed precision won't help: the Pascal cards are slow at 16-bit math.

## Recommendations

```mermaid
flowchart LR
    A["1. Baseline: complete<br/>within the gap (done)"] --> B["2. Seed runs<br/>(done)"]
    B --> C["3. Use all 4 frames"]
    C --> D["4. Add BatchNorm"]
    D --> E["5. Tune the threshold<br/>on validation"]
```

### 1. Reach the baseline (done: v4)

Run versions until one meets the goal above. If a run stops early on the gap, add one notch of
regularization (weight decay 0.05 → 0.1, label smoothing 0.1 → 0.2, dropout 0.3 → 0.4); shorten
the 12 epochs only if regularization can't hold the gap. If it completes with validation still
rising, try a higher learning rate or lighter regularization rather than more epochs.

### 2. Run several seeds (done: see above)

Re-run the baseline config with 3–5 seeds and report the mean and standard deviation of the paper's
metrics on all three views. That makes the comparison with the paper like-for-like and measures our
own run-to-run noise. `deepnado -c <config> -s N` runs seed N under its own run name, and
`scripts/compare_tornet.py` summarizes a group of checkpoints as mean ± standard deviation next to
the paper's numbers (see [Operations](06-operations.md#repeating-a-config-with-several-seeds)).

### 3. Use the temporal data

TorNet stores 4 radar frames per sample, but the cache keeps only the last. How rotation develops
across frames is a strong tornado signal, and the TorNet paper named it as future work. The
simplest approach is to stack the frames as extra input channels. This needs a cache rebuild at
about 4× the disk space and a change to the model's first layer.

**Check the frame spacing first.** Stacking frames as channels assumes every sample's 4 frames are
evenly spaced and cover the same length of time; if they aren't, the model sees a different motion
per channel from sample to sample. Each file stores the frame times in its `time` variable
(seconds since 1970) and a per-frame tornado label in `frame_labels`.

Checked on 2026-12-02 (also in [Data pipeline](03-data-pipeline.md#the-four-time-frames)):

- **Stored times are uniform.** All 203,133 files (train and test, 2013–2022) have exactly 4
  frames, stamped exactly 300 s (5 min) apart, so every sample spans 15 minutes. There are no
  exceptions, and none of the files failed to read.
- **The stamps are the requested times, not the scan times.** The paper says each frame uses the
  radar sweep *nearest before* its stamp. Radar volume scans repeat roughly every 4–10 minutes
  depending on the scan mode, so a frame's data can be anything from a moment to several minutes
  older than its stamp. The files don't record the actual scan times, so this jitter can't be
  measured from them.
- **A few samples reuse a scan.** 1,577 of all 203,133 samples (0.8%) have two consecutive frames
  with identical reflectivity and velocity data (full count, 2026-12-03; an earlier 3,000-sample
  estimate gave 0.6%). In those samples the radar didn't complete a new scan within 5 minutes, so
  one frame repeats the previous one. The later frame pairs repeat more often (1→2: 387 samples,
  0.19%; 2→3: 783, 0.39%; 3→4: 811, 0.40%).
- **Most frames are non-tornadic.** 189,276 samples (93%) are 0 on all four frames. The rest
  mostly turn tornadic part-way through (0001: 6,201; 0011: 4,388; 0111: 1,709), and 1,559 are
  tornadic on all four. The training label is the last frame's label, so the earlier frames show
  the build-up before a tornado.

So stacking the frames as channels is sound: the nominal spacing is a fixed 5 minutes, with a few
minutes of jitter in the actual scan times. A repeated frame just reads as no change and is rare
enough to leave in.

The design (early vs. late fusion, (2+1)D and ConvLSTM, new config keys, whether the test rig can
run it, and the experiment plan) is in [Temporal model design](temporal_model/README.md).

### 4. Add normalization layers to the model

`TornadoLikelihood` stacks 10 CoordConv layers without normalization. **Batch normalization
(BatchNorm)** rescales each layer's outputs to a steady mean and spread during training. It can
allow a higher learning rate and has a mild regularizing effect. Use `sync_batchnorm=True` on the
Lightning `Trainer` so the statistics are computed across all 6 GPUs.

### 5. Report more useful threshold metrics

Precision, recall and F1 are logged at a fixed 0.5 threshold. Pick the threshold on validation (for
example, the one that maximizes CSI, as the paper does) and report test metrics at that threshold.

### Lower priority

- **More augmentation.** Small random range shifts (moving the coordinates with them) or random
  crops. Never mirror the azimuth axis: that reverses which way the storm appears to rotate.
- **Loss.** Try focal loss (which down-weights easy, confidently right samples), or retune the `w*`
  sample weights.
