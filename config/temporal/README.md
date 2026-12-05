# Temporal full-run configs

One file per full training run of the multi-frame (temporal) model, named `tN_<description>.json`,
in the order the runs were made. Each is compared with the single-frame baseline, v4
([`config/baseline/v4_dropout0.1.json`](../baseline/v4_dropout0.1.json): test AUCPR 0.538 at seed
1234, 0.524 ± 0.008 over seeds 1–5). The design and the experiment plan are in
[`docs/temporal_model/`](../../docs/temporal_model/README.md).

Rules (as for `config/baseline/`):

- **A config is never edited after it has run.** A change, however small, is a new file with the
  next number.
- **`job_name` is the file name without `.json`**, and every run logs to the MLflow experiment
  `temporal` (test runs of the code go to `e2e` instead).
- **Hold v4's settings fixed** (48 start filters, 12 epochs, 32 samples per GPU per weight update,
  AdamW 3e-4 with 1-epoch warmup and cosine decay, dropout 0.1, weight decay 0.05, azimuth shift
  ±24, label smoothing 0.1, `val_fraction` 0.1, the whole test split 2013–2022, seed 1234 for
  screening) and vary only the temporal settings, unless a config overfits. Arms that don't fit
  batch 32 in 8 GB run `batch_size: 16` with `accumulate_grad_batches: 2`.
- **Add a row below** when a config runs, and fill in its result when it finishes. Report the gap
  with every result.

Numbering follows the order the runs are made, not the experiment plan's draft names: the CNN +
transformer arm was implemented first, so it is t1 here (the plan's draft calls it `t6`), and the
(2+1)D convolution second, t2 (the draft's `t4`).

| Config | Change | MLflow run (experiment `temporal`) | Epochs run | Chosen epoch, gap | Test AUCPR | Result |
| --- | --- | --- | --- | --- | --- | --- |
| [t1](t1_attention_4f_10ep.json) | v4 with 4 frames and the CNN + transformer (`temporal.fusion: "attention"`, 2 layers, 4 heads, attention dropout 0.1); batch 16 × `accumulate_grad_batches` 2; **10 epochs** (v4: 12), the user's choice for a first run | `210478f6515b4c9485cb7d1ba48c4e2d` | 10 | 8, 0.021 | 0.555 | Completed within the gap (epoch 10: 0.051, a late overrun; the in-limit epoch 8 was chosen). Test AUC 0.888. Beats v4 at the same seed (0.538) by 0.017 and v4's 5-seed mean (0.524 ± 0.008) by 0.031, on one seed; ~5 h 15 (09:29–14:44). Against the TorNet paper's CNN (5 seeds), with `scripts/compare_tornet.py` (`logs/compare/t1.*`): AUC-PD 0.555 / 0.780 / 0.589 vs. 0.529 / 0.744 / 0.570 and AUC 0.888 / 0.938 / 0.800 vs. 0.876 / 0.925 / 0.791 (all nulls / random nulls / warnings vs. confirmed); max CSI and max ACC also higher on every view. An earlier attempt, `affb71e02d164d35a2150dfd3face759` (08:29), was stopped by the user in epoch 1 to free the machine for a cache copy: not a crash, no result |
| [t2](t2_conv3d_4f_10ep.json) | t1 with the (2+1)D convolution instead of attention (`temporal.fusion: "conv3d"`: blocks 1–2 per frame with a convolution across frames after each 3×3 layer, starting as the identity; 1×1 merge after block 2); everything else as t1 | | | | | Not run yet (est. ~4 h 10) |
