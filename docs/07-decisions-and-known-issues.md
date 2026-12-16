# 7. Design decisions and known issues

## Decisions

Short records of choices that shape the system, and why they were made.

### Use PyTorch Lightning for the training loop
**Context:** The TorNet baseline is Keras. Rewriting it in plain PyTorch means hand-writing the
epoch loop, DDP setup, checkpointing and logging.
**Decision:** Use Lightning; deepnado writes only per-batch logic.
**Consequence:** Multi-GPU training, checkpointing and MLflow logging come almost free. Some behaviour (sharding, metric syncing) is implicit and has to be understood from Lightning's
docs.

### Read `.nc` files with netCDF4, not xarray
**Context:** xarray's open/decode overhead was about two thirds of per-sample load time.
**Decision:** Read with `netCDF4` and reproduce xarray's decoding by hand.
**Consequence:** ~2.6× faster reads. An equivalence test keeps the old xarray reader as a reference.

### Pre-build an uncompressed, memory-mapped cache
**Context:** Even with netCDF4, zlib decompression kept a 4-core CPU from feeding 6 GPUs.
**Decision:** A one-off `deepnado-cache` step writes float16 memmaps of the last frame per sample.
**Consequence:** ~2× training throughput at ~0.75 MB/sample of disk. The cache must be rebuilt by
hand when the reader changes, and it only supports single-frame training.

### Hold out validation by storm episode, using a hash
**Context:** Validating on the test split and choosing the best epoch on it biased the reported
scores. Splitting by sample would leak near-duplicates between sets.
**Decision:** `val_fraction` holds out whole `episode_id`s from the train split, chosen by
`crc32(episode_id)`.
**Consequence:** Unbiased `test_*` scores, and a holdout that stays the same across runs and year
selections. The legacy test-split validation is still the default when `val_fraction` is 0.

### Select checkpoints on AUCPR
**Context:** With ~7% positives, AUC and accuracy can look good while the model rarely finds
tornadoes precisely.
**Decision:** Keep the epoch with the best `val_AUCPR`.

### Enforce the overfitting limit in checkpoint selection
**Context:** The project's limit is a train/validation AUCPR gap of at most 0.05, but selection
used `val_AUCPR` alone. Validation kept creeping up late in a run while the gap grew, so the best
epoch was the most overfit one: v4 picked epoch 30 (gap 0.066). Epoch 22 was within the limit, but
it had been replaced as best by then and couldn't be tested.
**Decision:** `LightningWrapper.on_train_epoch_end` logs the gap and a selection score that ranks
over-limit epochs below every within-limit one (`max_train_val_gap`, default 0.05). Training stops
after `stop_after_gap_epochs` over-limit epochs in a row (default 2). Both live in the module hook,
because plain callbacks run before it at epoch end and `ModelCheckpoint` runs after it.
**Consequence:** The tested checkpoint respects the limit whenever any epoch does. A run that keeps
breaking the limit ends early instead of finishing a schedule that can't be used, which shortens
the tune-and-retry loop. A stopped run's cosine schedule never reaches its low-LR tail.

### Decay the learning rate per step, Keras-style
**Context:** An earlier `StepLR` was stepped per epoch with `step_size=lr_decay_steps` (1386), so the
LR never decayed.
**Decision:** `LambdaLR` stepped every optimizer step, matching Keras `ExponentialDecay`.

### Cosine LR with warmup, and AdamW
**Context:** The 15-epoch full run underfit. Its exponential schedule (tuned for one GPU) lowered
the LR by only 30%, and validation AUCPR sat near 0.2 for the first 7 epochs.
**Decision:** Add `lr_schedule: "cosine"` with `warmup_epochs`, sized from the run's real step count,
and switch Adam to AdamW. The full-run config uses a 5× higher LR (5e-4) over 30 epochs.
**Consequence:** The schedule fits any GPU count. Exponential stays the default, so older configs
still run, though under AdamW their `weight_decay` now acts more weakly than before.

### Regularize with azimuth-shift augmentation
**Context:** The 30-epoch cosine run overfit: train AUCPR 0.79 vs. validation 0.60.
**Decision:** Add `augment_az_shift`, which rotates each training sample about the radar by a random
number of azimuth bins (never a mirror, which would reverse the storm's rotation), and make the
dropout rate configurable (`dropout`). The full-run config uses ±16 bins, dropout 0.2, weight decay
0.05 and 20 epochs.
**Consequence:** The train/validation gap fell from 0.20 to 0.06, but test AUCPR fell from 0.577 to
0.554 in single runs. Overfitting wasn't what limited the test score, so regularization strength
should be chosen on validation and test scores, not on the gap alone. (These numbers are from the
earlier 64-filter series, since removed from [Results](08-results-and-recommendations.md).)

### Seed runs
**Context:** Two unseeded runs of one config differed by 0.01 test AUCPR.
**Decision:** An optional `seed` key calls `pl.seed_everything`, which also seeds the per-epoch
shuffle. The repo's configs use 1234.
**Consequence:** Repeat runs are close but not identical (cuDNN), so compare across several seeds.

### Log to MLflow only; drop TensorBoard
**Context:** Both received the same numbers. The TensorBoard server on mnemosyne only reads files
on its own disk, so it never saw runs from the training machine, and fixing that needed a shared
filesystem. MLflow already worked over the network and keeps its files in MinIO.
**Decision:** Remove the TensorBoard logger. Log charts and radar images to MLflow with
`log_image(step=epoch)`, and upload checkpoints as run artifacts.
**Consequence:** One dashboard, reachable from anywhere. No weight/gradient histograms (MLflow has
no equivalent). Training needs a MinIO key and `boto3`. Checkpoints moved from
`<job_name>/version_N/` to `<job_name>/<run id>/`, which ties them to their MLflow run.

### Pin mlflow to the server's version
**Context:** `mlflow` was unpinned. The client drifted to 3.18 while the server on mnemosyne was
2.18, and calls that need newer server endpoints failed.
**Decision:** Upgrade the server to 3.18.0 and pin the client to the same version.
**Consequence:** Client and server are upgraded together. A server upgrade also runs
`mlflow db upgrade` on its MySQL database.

### Pin torch 2.7.1
**Context:** The training machine has Pascal GPUs (sm_61); newer torch builds drop them.
**Decision:** Pin `torch==2.7.1`. Don't bump without checking Pascal support.

### Vendor `coordconv.py` verbatim
**Context:** It is MIT-LL code under its own notice.
**Decision:** Copy it unchanged, with per-file flake8 ignores, and don't restyle it.

## Known issues

Current gaps between what the configuration suggests and what the code does. Each is a candidate for
a fix.

| Issue | Where | Effect |
| --- | --- | --- |
| Attention arm's default start swamps the CNN features | `AttentionFusion` with `attention_identity_init` false (t1–t6): default-initialized transformer layers plus a final LayerNorm | Block 4 starts from mostly random input; slow, seed-dependent starts (t6: ±0.040 over seeds against v4's ±0.008). Fixed for new runs by `attention_identity_init: true` (t7); kept as the default so t1–t6 rebuild |
| Pinned `torch` has known vulnerabilities | `requirements.txt` pins `torch==2.7.1` because newer builds drop the Pascal (sm_61) GPUs the rig trains on | Five advisories (one high: a crafted checkpoint can corrupt memory through `torch.load(weights_only=True)`; fixed in 2.8–2.13). The affected functions aren't used, and every `torch.load` here (and Lightning's) runs a full unpickle (`weights_only=False`), so only load checkpoints this project made. Dependabot alerts dismissed as tolerable risk on 2026-12-15; revisit if the rig or the pin changes |
| Input normalization differs from the TorNet reference | `TornadoLikelihood` maps each variable's `CHANNEL_MIN_MAX` range to [0, 1]; the released reference CNN maps the same range to [−1, 1] | The −3 background flag is 3 below the valid range here, 2 below in the reference. Harmless for training from scratch, but weights can't be moved between the two without rescaling (`scripts/score_reference.py` does it) |
| Our likelihoods are less well calibrated than the reference's | Baseline and temporal Brier skill ~0.18 against the reference paper's 0.314 | Rankings (AUC, AUC-PD) are fine; probabilities read at face value are overconfident. A Platt recalibration fitted on the validation episodes fixes most of it (BSS 0.282 baseline, 0.300 temporal; `scripts/paper_figures.py`). Likeliest cause, untested: `label_smooth` 0.1 sets every null's target to 0.05; the released reference shares the sample weights but its code uses no label smoothing |
| Weight decay applies to LayerNorm and the time embedding | `configure_optimizers` passes every parameter to AdamW | Usually these are excluded; minor |
| No gradient clipping | `pl.Trainer` is built without `gradient_clip_val` | Standard for transformers; not yet tested here |
| `head` is validated but not used | `trainer.py` hard-codes global max pooling | Only `"maxpool"` exists, so harmless for now |
| `hinge` and `mae` losses don't work from `train()` | `_compute_loss` rejects sample weights for non-`cce` losses, and `train()` always passes weights | Training fails at the first step. `hinge` would also need labels in {−1, 1}. |
| `deepnado` without `-c` crashes | `DeepNadoEntry.run` reads `_training_config_path`, which is only set when `-c` is given | `AttributeError` instead of a usage message |
| Unused metric classes | `FromLogitsMetric`, `F1Score`, `ConfusionMatrixMetrics` in `trainer.py` | Dead code; torchmetrics' built-ins are used instead |
| Subcommand scaffolding is a stub | `cli_parser.py` | No subcommands exist yet |
| Two of five temporal architectures | `temporal.fusion` accepts `"attention"` and `"conv3d"` | The early, late and ConvLSTM arms of the [experiment plan](temporal_model/06-experiment-plan.md) aren't built, so the attention arm can't yet be read against late fusion (same encoder) |
| Radar images show only the latest frame | `visuals.py` | For multi-frame runs, galleries and worst cases plot frame T only, not the frames side by side |
| Little disk headroom with a 4-frame cache | Frames 1–3 need +426 GB (float16); 511 GB free since the download tarballs were removed (2026-12-03) | ~85 GB left once built: clean up local checkpoints between runs; uint8 frames 1–3 (+213 GB) if space runs short. See [hardware fit](temporal_model/05-hardware-fit.md#disk-space-without-buying-a-disk) |
| Data loading may not keep up at 4 frames | CPU-side float32 cast, coordinates and shift in `loader.py`; float32 over PCIe x1 (`gpu_preprocess` not implemented) | The slow attention arm needs ~4× fewer samples/s than v4, so it may keep up; faster arms likely won't. Planned `gpu_preprocess` moves the work to the GPU; see [hardware fit](temporal_model/05-hardware-fit.md#cpu-the-likeliest-bottleneck) |
| No normalization layers | `TornadoLikelihood` (`models/baseline.py`) | Needs a modest learning rate; at 1e-4 training started slowly (val AUCPR ~0.2 for 7 epochs). A higher LR fixed the slow start |
| Likelihoods are overconfident | Both v4 and t7: checkpoints are chosen on AUCPR, which depends only on the ranking of the likelihoods; nothing rewards calibration | Brier skill score 0.18 (v4 0.179 ± 0.018, t7 0.182 ± 0.031, 5 seeds) against the TorNet paper's 0.314; from 0.3 to 0.9 fewer tornadoes occur than predicted (`scripts/paper_figures.py`, `fig_reliability.png`). Ranking metrics are unaffected; a calibration fitted on the validation episodes is needed before reading them as probabilities |
| Threshold metrics use a fixed 0.5 | precision/recall/F1 in `trainer.py` | Not a meaningful operating point at ~6% positives; no threshold is tuned on validation |
