# 5. Training and evaluation

Training searches for weight values that make the model's predictions match the labels. Evaluation
measures how well the result works on data it never trained on. Both live in `trainer.py`.

## The training loop

```mermaid
flowchart TB
    START(["Epoch start"]) --> NEXT{"Next batch?"}
    NEXT -- yes --> FWD["Forward pass<br/>model(x) → likelihood map → logits [−z, z]"]
    FWD --> LOSS["Loss<br/>mean(w × cross_entropy(logits, y))"]
    LOSS --> BWD["Backward pass<br/>gradients of loss w.r.t. every weight"]
    BWD --> SYNC["DDP: average gradients across GPUs"]
    SYNC --> OPT["AdamW step: update weights"]
    OPT --> LR["LR scheduler step: warm up or decay the learning rate"]
    LR --> MET["Update running train metrics"]
    MET --> NEXT
    NEXT -- no --> VAL["Validation pass<br/>(no gradients, no dropout, no weights)"]
    VAL --> LOG["Compute and log epoch metrics"]
    LOG --> GAP["gap = train_AUCPR − val_AUCPR"]
    GAP --> CK["Checkpoint if val_AUCPR is the best so far<br/>among epochs with gap ≤ max_train_val_gap;<br/>always save last.ckpt"]
    CK --> STOP{"Gap over the limit<br/>stop_after_gap_epochs<br/>epochs in a row?"}
    STOP -- yes --> END
    STOP -- no --> MORE{"More epochs?"}
    MORE -- yes --> START
    MORE -- no --> END(["fit() returns"])
```

Lightning runs this loop. deepnado supplies `training_step`, `validation_step`, `test_step` and
`configure_optimizers` in `LightningWrapper`. `num_sanity_val_steps=0` skips Lightning's usual
pre-training validation check.

## Loss

The **loss function** gives one number for how wrong the model is on a batch. Its gradient drives
every weight update, so the choice of loss is the choice of what "better" means.

`cce` (categorical cross-entropy, the default and the only fully supported option) is
`−log P(correct class)`. It is near 0 when the model is confident and right, and grows without bound
when the model is confident and wrong. `label_smooth` optionally softens the targets (e.g. 0.95/0.05
instead of 1/0), which discourages over-confidence.

The loss is computed per sample, multiplied by that sample's weight (`wN`, `wW`, `w0`, `w1`, `w2`;
see [Data pipeline](03-data-pipeline.md#3-transform-from-raw-sample-to-model-input)), and averaged:
`mean(w × loss)`. This matches Keras `sample_weight`, which the original TorNet baseline used.
Validation and test losses are unweighted.

`hinge` and `mae` are accepted by the config validator but don't support sample weights (training
stops with an error if weights are present, which they always are from `train()`). See
[known issues](07-decisions-and-known-issues.md#known-issues).

## Optimizer and learning-rate schedule

**Adam** adapts the step size for each weight individually based on the history of its gradients.
It is the standard default for CNNs. deepnado uses **AdamW**, the variant that applies weight decay
directly to the weights. (Plain Adam adds weight decay to the gradient, where its per-weight step
sizes rescale it, which weakens it unevenly.)

- `learning_rate` sets the base step size (e.g. 5e-4).
- `weight_decay` (e.g. 0.01) pulls weights slightly toward zero each step, a mild guard against
  overfitting. AdamW multiplies it by the learning rate, so it is usually larger than an Adam value.

The learning rate changes with every optimizer step. `lr_schedule` picks how.

**`cosine`** (used by the full-run config). For the first `warmup_epochs` the LR climbs in a straight
line from near zero to `learning_rate`. This **warmup** keeps a high learning rate from knocking the
untrained network off course in its first steps. After that the LR falls along a half cosine curve
to zero at the last step, so the final epochs fine-tune with small steps. The run length comes from
Lightning's `estimated_stepping_batches`, so the curve fits any number of GPUs or epochs.

```mermaid
xychart-beta
    title "Cosine schedule: lr=5e-4, 1 warmup epoch, 30 epochs"
    x-axis "epoch" [0, 1, 5, 10, 15, 20, 25, 30]
    y-axis "LR (×1e-4)" 0 --> 5
    line [0, 5, 4.77, 3.9, 2.64, 1.33, 0.36, 0]
```

**`exponential`** (the default, and the TorNet baseline's schedule):

```
lr(step) = learning_rate × lr_decay_rate ^ (step / lr_decay_steps)
```

With `lr_decay_rate=0.958` and `lr_decay_steps=1386`, the LR drops 4.2% every 1,386 steps. This is
Keras's `ExponentialDecay(staircase=False)`. On 6 GPUs an epoch is only ~811 steps, so over 15
epochs it lowers the LR by just 30%.

```mermaid
xychart-beta
    title "Exponential schedule: lr=1e-4, rate=0.958, decay_steps=1386"
    x-axis "step (thousands)" [0, 5, 10, 15, 20, 25, 30]
    y-axis "LR (×1e-5)" 0 --> 10
    line [10, 8.57, 7.34, 6.29, 5.38, 4.61, 3.95]
```

The current LR is logged each epoch.

## Reproducibility

With `seed` set, `train()` calls `pl.seed_everything(seed, workers=True)` before building anything.
That fixes weight initialization, dropout masks, data loader workers and the per-epoch training
shuffle. cuDNN still picks some nondeterministic GPU kernels, so two runs with one seed are close but
not bit-identical. Judge a change by several seeds, not one run.

## Multi-GPU training

With `devices: -1` Lightning uses every GPU via DDP (see
[Architecture](02-architecture.md#deployment-view)). Things to know:

- The **effective batch size** is `batch_size × number of GPUs`. With 6 GPUs and `batch_size: 32`,
  each step learns from 192 samples.
- Each GPU sees only its shard of the data, so step-level numbers are per-GPU. Epoch metrics are
  synchronized across GPUs (`sync_dist=True` for losses; torchmetrics objects sync themselves).
- Only rank 0 (the first process) writes the MLflow best-checkpoint tag.

## Metrics

All metrics are computed on `P(tornado)` over a **whole epoch**, not averaged per batch. That matters
because AUC computed per batch and then averaged is not the AUC of the epoch. They are logged with a
`train_`, `val_` or `test_` prefix.

### Why accuracy is not enough

Only ~6.8% of samples are tornadoes. A model that always answers "no tornado" is ~93% accurate and
useless. The metrics below are designed for this kind of imbalance.

### Threshold-based metrics (at P ≥ 0.5)

|  | Predicted: tornado | Predicted: no tornado |
| --- | --- | --- |
| **Actual: tornado** | True positive (TP) | False negative (FN): missed tornado |
| **Actual: no tornado** | False positive (FP): false alarm | True negative (TN) |

| Metric | Formula | Question it answers |
| --- | --- | --- |
| `Accuracy` | (TP + TN) / all | How often is the answer right? Misleading under imbalance. |
| `Precision` | TP / (TP + FP) | When it says "tornado", how often is it right? (1 − false-alarm ratio) |
| `Recall` | TP / (TP + FN) | Of real tornadoes, what fraction did it catch? (probability of detection) |
| `F1` | 2·P·R / (P + R) | Balance of precision and recall |

### Ranking metrics (threshold-free)

A forecaster can choose any threshold, trading misses against false alarms. These metrics measure
quality across all thresholds at once:

- **`AUC`** (area under the ROC curve): the probability that a randomly chosen tornado sample scores
  higher than a randomly chosen non-tornado sample. 0.5 is chance; 1.0 is perfect. Because the many
  easy negatives (random `NUL` storms) are simple to rank low, AUC can look high even when precision
  is poor.
- **`AUCPR`** (area under the precision–recall curve, a.k.a. average precision): averages precision
  over all recall levels. It focuses on the rare positive class. Chance level equals the positive
  rate (~0.07), not 0.5. **This is the headline metric and the one used to choose checkpoints.**

### Diagnostics

- `PosRate`: fraction of samples that are actually tornadic in this data.
- `MeanProb`: mean predicted probability. If it is far from `PosRate`, the model is systematically
  over- or under-predicting.

## Checkpoints

`best_checkpoint_callback()` keeps two files in
`<log_dir>/<job_name>/<mlflow run id>/checkpoints/`:

- `best-epochNN-val_AUCPR0.xxxx-gap0.xxx.ckpt`: the best epoch that isn't overfitting (below).
- `last.ckpt`: the final epoch, for resuming.

### The overfitting limit

**Overfitting** means the model memorizes its training samples instead of learning patterns that
carry over to new storms. Its sign is a growing **gap** between the training score and the
validation score. At the end of every epoch, `LightningWrapper.on_train_epoch_end` computes
`train_val_gap = train_AUCPR − val_AUCPR` and logs it.

- **Checkpoint selection respects the limit.** The best checkpoint is the epoch with the highest
  `val_AUCPR` among epochs whose gap is at most `max_train_val_gap` (default 0.05). Internally, an
  over-limit epoch's score (`checkpoint_score`) is its `val_AUCPR` minus 1, so it ranks below every
  epoch within the limit. If no epoch is within the limit, the best over-limit epoch is kept and
  `train()` warns.
- **Training stops early when the limit keeps being broken.** Once the gap has been over the limit
  for `stop_after_gap_epochs` epochs in a row (default 2; 0 turns it off), training stops and the
  best within-limit checkpoint is tested. This only saves time: an early stop is a signal to add
  regularization (see [Results](08-results-and-recommendations.md)). Two in a row rather than one,
  because the per-epoch gap wobbles by about ±0.01.

With augmentation and dropout on, the gap is negative early in a run: training is scored on
altered samples with dropout active, validation on clean ones.

After training, MLflow records the chosen checkpoint (`best_checkpoint`, `best_epoch`,
`gap_limit_met` and `stopped_on_gap_epoch` tags; `best_val_AUCPR` and `best_train_val_gap`
metrics), and both files (~97 MB each) are uploaded to the run's artifacts, so a model can be
retrieved from MLflow without access to the training machine. Set `mlflow_log_checkpoints: false`
to skip the upload.

To see how the model changes over a whole run, set `save_every_epoch: true`: every epoch's
checkpoint is then kept as `epochNN.ckpt` (counted from 0), beside the best and last, and uploaded
to MLflow as it is saved. `scripts/epoch_curve.py` scores each of them on the test split and the
validation set, per year too, and plots score against epoch. Paired with `stop_after_gap_epochs: 0`
(no early stop) this shows what happens past the point where the gap rule would act: config
`config/temporal/t5_attention_4f_15ep_every_epoch.json` is such a study.

## Honest scores: validation vs. test

Picking the best of N epochs by validation score is itself a form of fitting: the winning epoch is
partly lucky on that particular data. Its validation score is therefore **optimistically biased**.
An honest estimate needs data that influenced nothing.

```mermaid
flowchart LR
    subgraph legacy["val_fraction = 0 (legacy)"]
        direction TB
        L1["train split → training"]
        L2["test split (val_years) → validation<br/>→ choose best epoch"]
        L3["test_* on same years<br/>= also optimistic"]
        L1 --> L2 --> L3
    end
    subgraph honest["val_fraction > 0 (recommended)"]
        direction TB
        H1["train split, fit episodes → training"]
        H2["train split, holdout episodes → validation<br/>→ choose best epoch"]
        H3["test split (test_years) → test_*<br/>= unbiased, report this"]
        H1 --> H2 --> H3
    end
```

When `test_years` is set, `train()` reloads the best checkpoint after fitting and runs
`trainer.test()` on the test split, logging `test_*` metrics. With `val_fraction > 0`, those are the
numbers to report.

## Experiment tracking

Everything is logged to one MLflow run per training job: the experiment is `mlflow_name`, the run
is named `job_name`.

| What | Where in MLflow |
| --- | --- |
| Every config value | Parameters |
| Losses, metrics, learning rate | Metrics (per epoch; `train_loss_step` every 50 steps) |
| Train/validation gap | `train_val_gap` and `checkpoint_score` metrics (per epoch) |
| Best checkpoint | `best_checkpoint`, `best_epoch`, `gap_limit_met`, `stopped_on_gap_epoch` tags; `best_val_AUCPR`, `best_train_val_gap` metrics |
| Charts and radar images | Images, one series per key, one image per epoch |
| Best and last checkpoints | Artifacts |

### Diagnostic charts and images

Single numbers like AUCPR say *how well* the model does; these show *how* and *where*. At the end of
every validation epoch, `MlflowVisuals` (`src/deepnado/visuals.py`) collects every validation
sample's predicted probability, gathers them from all GPUs, and logs the images below. The epoch is
the MLflow step, so the run page's image view can scrub through training. The final test pass logs
the same charts and worst cases with a `test_` prefix.

| Key | Shows | What to look for |
| --- | --- | --- |
| `val_pr_roc` | Precision-recall and ROC curves | The trade-off behind AUCPR/AUC; where a useful operating threshold might be |
| `val_score_hist` | P(tornado) histograms for TOR, WRN, NUL | Whether TOR separates from the rest; whether WRN storms are the main false alarms |
| `val_recall_by_ef` | Recall at 0.5 per EF rating | Strong tornadoes should be caught more often than EF0s |
| `val_calibration` | Predicted probability vs. observed rate | Points on the diagonal mean "0.3" really means ~30% |
| `val_confusion` | Hits, misses, false alarms, correct nulls at 0.5 | Raw counts behind precision and recall |
| `val_false_alarms` | The highest-scoring non-tornadic samples | What fools the model |
| `val_misses` | The lowest-scoring tornadic samples | What the model can't see |
| `val_gallery` | The same 6 validation samples (2 TOR, 2 WRN, 2 NUL) every epoch | How the model's attention develops over training |

Each radar image row shows one sample on polar axes (range in km from the radar): lowest-tilt
reflectivity, lowest-tilt velocity, and the model's 8 × 15 per-cell tornado probability. The
probability panel uses each sample's own colour range (the colorbar has the real values), so it
shows where the model is looking even early in training, when every probability is low.

```mermaid
sequenceDiagram
    participant R0 as GPU process rank 0
    participant RN as GPU processes 1..N
    participant M as MLflow / MinIO
    loop each validation batch
        R0->>R0: keep probs, labels, category, EF; update worst-k candidates
        RN->>RN: same, for its own shard
    end
    R0->>RN: all_gather predictions and worst-k candidates
    RN->>R0: all_gather
    R0->>R0: draw charts; run model on the fixed gallery
    R0->>M: log_image(key, step = epoch) for each figure
```

Drawing and uploading takes a few seconds per epoch on rank 0; the other GPUs wait for it at the
next synchronization point. Set `log_visuals: false` to turn it off.
