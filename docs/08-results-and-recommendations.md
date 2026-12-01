# 8. Results and recommendations

This page records what the latest full training runs scored, how they compare, what their learning
curves say about the model, and what to change next. Update it after each full run that changes the
picture.

## The runs

Three full runs on the same data, one after another. Each one acted on what the one before it
showed:

- **v1** is the original baseline. It underfit: it was still improving when training stopped.
- **v2** fixed the optimization. It added per-epoch shuffling, seeding, AdamW, a 5× learning rate,
  warmup and cosine decay, and ran 30 epochs. It scored much better but overfit.
- **v3** added regularization to stop the overfitting: augmentation, more dropout, stronger weight
  decay, and a shorter run. It is the current `config/full_e2e_config.json`.

| | v1 | v2 | **v3 (current config)** |
| --- | --- | --- | --- |
| MLflow run (experiment 3) | `e92a2793e4be40fe9f847b0cbb0320a1` | `bc57ddfe9f79416caf9099a64dcf8aaa` | **`42d8c9b2792a4a20903dd16eeaa8a749`** |
| Date | 2026-11-30 | 2026-11-30 | 2026-12-01 |
| Optimizer | Adam, `weight_decay` 1e-3 | AdamW, `weight_decay` 0.01 | AdamW, `weight_decay` 0.05 |
| Learning rate | 1e-4, exponential decay to 7e-5 | 5e-4, 1 warmup epoch, cosine to 0 | Same as v2 |
| Epochs | 15 | 30 | 20 |
| Dropout | 0.1 | 0.1 | 0.2 |
| Augmentation | none | none | random azimuth shift, ±16 bins (±8°) |
| Shuffle / seed | Same order every epoch / none | Reshuffled / 1234 | Reshuffled / 1234 |
| Wall time | ~113 min | ~225 min | ~150 min |

The runs share everything else: train split 2013–2022 with 10% of storm episodes held out for
validation, the best checkpoint scored on the whole test split for 2013–2022, a 64-filter
`TornadoLikelihood` (~8.1 M parameters), and a batch of 32 per GPU on 6 GPUs (192 per step, ~811
steps per epoch). Each run's exact settings are in its MLflow params.

## Scores

Precision, recall and F1 are measured at a probability threshold of 0.5. AUC and AUCPR don't use a
threshold (see [Metrics](05-training-and-evaluation.md#metrics)). The test row is the one to report:
it scores the best-validation checkpoint on data that played no part in training or model choice.

| Test 2013–2022 (best checkpoint) | AUC | AUCPR | F1 | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| v1 (epoch 15 of 15) | 0.875 | 0.470 | 0.453 | 0.460 | 0.446 |
| v2 (epoch 21 of 30) | **0.898** | **0.577** | **0.534** | 0.531 | **0.537** |
| v3 (epoch 19 of 20) | 0.890 | 0.554 | 0.521 | **0.570** | 0.480 |

How far each run's training scores pulled ahead of validation:

| | Train AUCPR | Validation AUCPR | Gap | Validation after its peak |
| --- | --- | --- | --- | --- |
| v1 (last epoch) | 0.503 | 0.487 | 0.016 | still rising |
| v2 (last epoch) | 0.793 | 0.596 | **0.197** | fell 0.019 from its 0.615 peak |
| v3 (last epoch) | 0.656 | 0.596 | 0.060 | flat (peak 0.597 at epoch 19 of 20) |

- **v2 beat v1 by 0.107 test AUCPR**, ten times the ~0.01 run-to-run noise, so the optimization fix
  is a real improvement.
- **v3 stopped the overfitting.** The train/validation gap shrank from 0.20 to 0.06, and validation
  never turned down.
- **But v3 scores 0.023 lower than v2 on test.** That is more than the noise between two runs, though
  each version has been run only once. v3 trades some recall (0.537 → 0.480) for precision
  (0.531 → 0.570) at the 0.5 threshold.

## What the learning curves say

```mermaid
xychart-beta
    title "Validation AUCPR per epoch (lines: v1, v2, v3)"
    x-axis "epoch" [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
    y-axis "AUCPR" 0 --> 0.7
    line [0.103, 0.125, 0.170, 0.175, 0.186, 0.197, 0.220, 0.316, 0.374, 0.418, 0.435, 0.455, 0.470, 0.480, 0.487]
    line [0.117, 0.275, 0.484, 0.498, 0.532, 0.557, 0.544, 0.541, 0.591, 0.595, 0.563, 0.602, 0.605, 0.604, 0.602, 0.597, 0.604, 0.613, 0.607, 0.607, 0.615, 0.605, 0.605, 0.597, 0.601, 0.600, 0.600, 0.598, 0.596, 0.596]
    line [0.146, 0.136, 0.216, 0.333, 0.445, 0.495, 0.537, 0.524, 0.547, 0.563, 0.560, 0.584, 0.585, 0.586, 0.593, 0.593, 0.589, 0.595, 0.597, 0.596]
```

```mermaid
xychart-beta
    title "Train minus validation AUCPR per epoch (lines: v2, v3)"
    x-axis "epoch" [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
    y-axis "gap" -0.1 --> 0.2
    line [-0.022, -0.086, -0.121, -0.021, -0.012, -0.010, 0.015, 0.028, -0.003, 0.009, 0.057, 0.023, 0.019, 0.042, 0.058, 0.074, 0.077, 0.079, 0.095, 0.105, 0.110, 0.132, 0.145, 0.164, 0.168, 0.178, 0.183, 0.188, 0.195, 0.197]
    line [-0.048, -0.002, -0.035, -0.064, -0.062, -0.027, -0.039, -0.003, -0.005, -0.004, 0.014, 0.003, 0.016, 0.029, 0.031, 0.043, 0.054, 0.057, 0.057, 0.060]
```

### v1 underfit, v2 overfit

**Underfitting** means the model hasn't yet learned what the training data can teach: training and
validation scores are both mediocre and close together. **Overfitting** is the reverse: training
scores keep climbing while validation scores stall or fall, because the model memorizes training
samples instead of learning patterns that carry over to new ones.

v1 sat near 0.2 validation AUCPR for 7 epochs and was still rising at the end, a sign that its
learning rate was too low. v2's higher learning rate reached v1's final score by epoch 3. Validation
then levelled off near 0.60 by epoch 12, while training AUCPR kept climbing to 0.79.

### v3's regularization worked as intended

Three changes made v3's training samples harder to memorize:

- **Augmentation** shifts each training sample by a random angle of up to ±8° about the radar,
  so the model rarely sees the same sample twice (see
  [Data pipeline](03-data-pipeline.md#3-transform-from-raw-sample-to-model-input)).
- **Dropout** went from 0.1 to 0.2.
- **Weight decay** went from 0.01 to 0.05.

The gap stayed near zero until epoch 12 and reached only 0.06 by the end. Training scores sat
*below* validation for the first 10 epochs, which is expected: training is scored on augmented
samples with dropout on, and validation on clean ones with dropout off.

### Overfitting wasn't what limited v2's test score

v2's best checkpoint (epoch 21) was chosen on held-out validation episodes, which already protects
the reported score from v2's later, more overfit epochs. Each run's test score sits about the same
distance below its best validation score (0.038 for v2, 0.043 for v3), so v2 generalized to new
storms no worse than v3. Its larger gap shows that it memorized the training set. That alone
doesn't make it worse on new data.

v3 instead looks slightly *underfit* again. Its validation score was still edging up at epoch 19,
and it stopped only because the cosine schedule brought the learning rate to zero at epoch 20.
Training longer under the same regularization should lift it.

### Run-to-run noise

All three runs are single runs. v2 and v3 are seeded, but cuDNN isn't deterministic, so a repeat
with the same seed is close, not identical. Treat differences under about 0.01 as noise.

## Throughput and stability

- **Speed is unchanged** at ~7.5 min/epoch with the GPUs at 95–100% utilization. Augmentation runs
  in the data loader workers and costs nothing measurable.
- **Both new runs finished without a lock-up** under the power caps (150 W on the 1080s, 130 W on
  the 1070s). v3's 10-second readings averaged 514 W of total GPU power, peaking at 964 W, and single
  cards still read up to 210 W. See [Hardware](hardware/test-rig.md#power).
- **Swap fills up.** The full 8 GB of swap was in use by the end of v2, with about 41 GB of memory
  still available. Harmless so far.
- **Mixed precision still won't help.** The Pascal cards are slow at 16-bit math. Setting
  `torch.backends.cudnn.benchmark = True` remains a free, small speedup.

## Recommendations

```mermaid
flowchart LR
    A["1. Get gap under 0.05,<br/>then train longer"] --> B["2. Repeat best config<br/>with 2–3 seeds"]
    B --> C["3. Add BatchNorm"]
    C --> D["4. Use all 4 frames"]
    D --> E["5. Tune the threshold<br/>on validation"]
```

### 1. Get under the overfitting limit, then train longer

The project's limit is a train/validation AUCPR gap of at most 0.05 at the best epoch (see
`CLAUDE.md`). v3 ends just over it, at 0.057 at epoch 19. Training longer widens the gap, so a
30-epoch run needs more regularization than v3 has, not less. Try a wider augmentation
(`augment_az_shift` 24) or more dropout (0.3), check the gap, and only then lengthen the run to win
back the 0.023 test AUCPR v3 gave up against v2.

### 2. Measure the noise

Re-run the winning config with 2–3 seeds to learn how much test AUCPR moves between runs. This sets
the bar every later change has to clear.

### 3. Add normalization layers to the model

`TornadoLikelihood` stacks 10 CoordConv layers without normalization. **Batch normalization
(BatchNorm)** rescales each layer's outputs to a steady mean and spread during training. It can
allow a higher learning rate and has a mild regularizing effect. Use `sync_batchnorm=True` on the
Lightning `Trainer` so the statistics are computed across all 6 GPUs.

### 4. Use the temporal data

TorNet stores 4 radar frames per sample, but the cache keeps only the last. How rotation develops
across frames is a strong tornado signal. The simplest approach is to stack the frames as extra
input channels. This needs a cache rebuild at about 4× the disk space and a change to the model's
first layer. It is the largest modeling upside, and the most work.

### 5. Report more useful threshold metrics

Precision, recall and F1 are computed at a fixed 0.5 threshold, which is why v2 and v3 trade
precision against recall so differently. Pick the threshold on validation (for example, the one
that maximizes F1 or the critical success index) and report test metrics at that threshold.

### Lower priority

- **More augmentation.** Small random range shifts (moving the shift's coordinates with it) or
  random crops. Never mirror the azimuth axis: that reverses which way the storm appears to rotate.
- **Loss.** Try focal loss (which down-weights easy, confidently right samples), or retune the `w*`
  sample weights.
