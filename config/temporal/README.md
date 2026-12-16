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
| [t2](t2_conv3d_4f_10ep.json) | t1 with the (2+1)D convolution instead of attention (`temporal.fusion: "conv3d"`: blocks 1–2 per frame with a convolution across frames after each 3×3 layer, starting as the identity; 1×1 merge after block 2); everything else as t1 | `083ac3e0b3d84d10ad76866308fdaa29` | 10 | 8, 0.014 | 0.520 | Completed within the gap (epoch 10: 0.043); ~4 h 40 (16:53–21:33). Below t1 (0.555) and the paper's CNN (0.529 ± 0.009) on all nulls, despite a higher best val_AUCPR (0.613 vs. t1's 0.606). Against the paper (`logs/compare/t2.*`): AUC-PD 0.520 / 0.775 / 0.551 vs. 0.529 / 0.744 / 0.570, better on random nulls, worse on warnings; AUC 0.883 / 0.936 / 0.789. t1 stays the candidate |
| [t3](t3_attention_4f_10ep_lr2e-4.json) | t1 with the peak learning rate cut from 3e-4 to **2e-4**, to curb the late overfitting t1's seed runs showed (below); everything else as t1, 10 epochs | `e1129e8f9c384de5a407af19fc5b56bc` | 10 | 8, 0.047 | 0.548 | Completed; **last epochs over the gap** (epochs 9–10: 0.064, 0.072; the stop rule fired on the final epoch); 09:38–14:56. The lower rate made the overfitting worse, not better: train scores higher and validation lower than t1 from epoch 3 on (val_AUCPR peaks 0.596 vs. t1's 0.606). Likely cause: PyTorch's AdamW shrinks weights by `lr × weight_decay` each step, so cutting the rate by a third also cut the effective weight decay by a third. Against the paper (`logs/compare/t3.*`): AUC-PD 0.548 / 0.790 / 0.578 vs. 0.529 / 0.744 / 0.570, still above on all three views |
| [t4](t4_attention_4f_10ep_lr4e-4.json) | t1 with the peak learning rate raised from 3e-4 to **4e-4** (the user's choice after t3): a higher rate also strengthens AdamW's effective weight decay (`lr × weight_decay`) and adds step noise; 5e-4 stalled at chance on the baseline, hence the small step. Everything else as t1, 10 epochs | `bd009f78c39344bfb3d6bbcc102c4895` | 10 | 9, 0.046 | **0.568** | Completed within the gap (epoch 10: 0.052, 0.002 over, a small late overrun); 15:48–20:59. Learned faster than t1 (val_AUCPR 0.32 vs. 0.17 at epoch 2; no stall) and peaked higher (0.623 vs. 0.606), but the late gap is unchanged (epochs 8–10: 0.033 / 0.046 / 0.052 vs. t1's 0.021 / 0.041 / 0.051), so it did not fix the overfitting, and its chosen epoch sits closer to the limit than t1's (0.046 vs. 0.021). Best single-run test score so far. Against the paper (`logs/compare/t4.*`): AUC-PD 0.568 / 0.792 / 0.600 vs. 0.529 / 0.744 / 0.570; AUC 0.892 / 0.939 / 0.810 |
| [t5](t5_attention_4f_15ep_every_epoch.json) | **A deliberate overfitting study** (the user's design): t1 with **15 epochs**, the early stop **off** (`stop_after_gap_epochs` 0) and **every epoch's checkpoint kept** (`save_every_epoch`), so each epoch can be scored on the test set afterwards (`scripts/epoch_curve.py`). The cosine schedule stretches over 15 epochs, so the learning rate decays more slowly than in t1. Expected to overfit; not a candidate, and **not compared** with the paper or the other runs (the user's choice): its output is the epoch curves (`logs/epoch_curve/t5*`, drawn with `--no-paper`) | `5ba72303cb634d3d8c2262b5ad5350d7` | 15 (no early stop) | 10, 0.036 | 0.582 | Completed 07:58–16:01; every epoch scored on test and validation by `scripts/epoch_curve.py` (23 min on 6 GPUs; `logs/epoch_curve/t5*`). **The gap kept growing but test did not fall**: test AUCPR rose to 0.582 at epoch 10, then held at 0.570–0.581 through epoch 15 while the gap went 0.036 → 0.092 (training 0.663 → 0.729); validation peaked at 0.639 (epoch 13). The gap rule's choice (epoch 10) was the best test epoch. Per year, AUCPR follows each year's tornado rate (test 2013: 10.5% → 0.87; 2022: 3.6% → 0.36) while AUC stays 0.85–0.95, so the year-to-year spread is mostly the base rate, not the model; validation 2013 has only 5 tornadoes |
| [t6](t6_attention_4f_10ep_nostop.json) | t1 with the early stop **off** (`stop_after_gap_epochs` 0) and every epoch's checkpoint kept (`save_every_epoch`), 10 epochs; run over **seeds 1–5** (`-s N`) to see how the gap varies between seeds (the user's request after t5). Not a candidate config | | 5 seeds in MLflow `temporal` | | chosen 9, 10, 9, 9, 10; epoch-10 gap 0.048, 0.048, 0.059, 0.053, 0.038 (seeds 3 and 4 just over, last epoch only) | NC AUC-PD 0.520 ± 0.040 (paper 0.529 ± 0.009, p 0.64); RC 0.771 ± 0.028 (0.744, p 0.10); WC 0.553 ± 0.038 (0.570, p 0.37); RC AUC 0.937 vs 0.925, p 0.006. Seeds: 0.519, 0.560, 0.549, 0.515, 0.457. On par with the paper, wide seed spread (`logs/compare/t6_seeds.*`) | Done 2026-12-09 
| [t7](t7_attention_4f_10ep_identity_init.json) | t6 (stop off, every epoch kept) with `temporal.attention_identity_init` **true**: the transformer starts as the identity (zeroed output projections, no final LayerNorm), so the model starts as the baseline on the latest frame. In t1–t6 the transformer's random updates were 2–5× the CNN features at block 4's input, the suspected cause of the slow, seed-dependent start (t6: ±0.040 over seeds against v4's ±0.008). Run over seeds 6–10 (`-s N`) | 5 seeds in MLflow `temporal` | 10 each | 10, 9, 9, 8, 9 (gaps 0.039, 0.022, 0.035, 0.031, 0.046); epoch-10 gaps 0.039, 0.032, 0.047, 0.057, 0.050 (seed 9 0.007 over late, checkpoint in limit) | Seeds 6–10 vs. the paper (Welch): AUC-PD NC 0.553 ± 0.010 (p 0.004), RC 0.787 ± 0.005 (p 0.0003), WC 0.585 ± 0.012 (p 0.045); AUC 0.889 / 0.937 / 0.804 (all p < 0.006); best CSI 0.354 / 0.570 / 0.369 (p 0.15 / 0.0001 / 0.12); best ACC level except RC (p 0.0005). Seed spread ±0.010, like the paper's ±0.009 (t6 ±0.040); no early plateau. `logs/paper_plots/t7_*`, `logs/seed_curves/t7_*`, `logs/compare/t7_seeds.*` | Done seeds 6–10 (2026-12-10) |
| [t8](t8_attention_1f_10ep_identity_init.json) | **Control for the paper review**: t7 with `n_frames` **1**, so the same transformer (identity init, 2 layers, 4 heads) attends over the latest frame's 450 tokens only: the transformer and t7's recipe (10 epochs, batch 16 × 2, no early stop) without the history. 5 555 329 parameters (t7 less 3 time embeddings). Run over seeds 6–10, t7's seeds | 5 seeds in MLflow `temporal` | 10 (no early stop) | chosen 9, 10, 8, 9, 10 (seeds 6–10); gaps 0.045, 0.044, 0.038, 0.048, 0.047, all within the limit | 0.528, 0.532, 0.526, 0.532, 0.531: **0.530 ± 0.003** (v4 0.524 ± 0.008, t7 0.553 ± 0.010) | Done 2026-12-15, ~1.5 h per seed. **The transformer and t7's recipe without the history score like the baseline**, so t7's gain needs the earlier frames. Scored with `compare_tornet.py` → `logs/compare/t8_seeds.*` |
| [t9](t9_early_4f_10ep.json) | **Control for the paper review**: the cheapest multi-frame model, early fusion (`temporal.fusion: "early"`): the 4 frames stacked as 56 input channels into the baseline CNN (default initialization), t7's recipe otherwise. 4 683 553 parameters. Seeds 6–10 | 5 seeds in MLflow `temporal` | 10 (no early stop) | seeds 6–8: chosen 8, 9, 8; gaps 0.042, 0.030, 0.026 | seeds 6–8: 0.317, 0.332, 0.339 | Seeds 6–8 done 2026-12-15/16, ~3 h each. **Underfits**: train and validation AUC-PD rise slowly and are still rising at epoch 10 (seed 6 validation 0.37, t8's 0.57), far below the baseline; not tuned. Seed 9 was cut off by a reboot in its last epoch (MLflow run `16cba662…` marked FAILED, files in `logs/crashed/`); the rerun of seed 9 was stopped in epoch 2 when t9 was **dropped by the user's choice on 2026-12-16** (MLflow run `99294a38…` KILLED). Not in the paper; local checkpoints deleted (seeds 6–8 are in MLflow) |

## Seed runs

t1 was re-run with seeds 1–5 (`deepnado -c config/temporal/t1_attention_4f_10ep.json -s N`, job
names `t1_attention_4f_10ep_seed<N>`), one after another from 2026-12-05 07:58 (~5 h 15 each).
Every chosen checkpoint was within the gap (test AUCPR 0.548 ± 0.010 vs. the paper's
0.529 ± 0.009), but two seeds overran late by more than any accepted run (seed 3 by up to 0.017,
seed 5 by 0.020 and stopped early) and the other three ended at 0.043–0.048: t1's config overfits
in its last epochs. The user stopped the series on 2026-12-06 and had all six runs (seeds 1–5 and
a seed 3 rerun stopped in its first minutes) **purged from MLflow and deleted locally**; the run
IDs below no longer exist. t3 follows up with a lower learning rate.

| Seed | MLflow run (experiment `temporal`) | Epochs run | Chosen epoch, gap | Test AUCPR | Result |
| --- | --- | --- | --- | --- | --- |
| 1 | `329b384d5a5b4793bc13ec7847f78598` | 10 | 9, 0.039 | 0.559 | Completed within the gap (epoch 10: 0.048); 07:58–13:10. Test AUC 0.894 |
| 2 | `9139fd8071744f00a302ef095a63a714` | 10 | 10, 0.043 | 0.554 | Completed within the gap; 13:10–18:24. Test AUC 0.894 |
| 3 | `55f9ee716ffe406da43af66048651440` | 10 | 8, 0.035 | 0.549 | Completed; last epochs over the gap (epochs 9–10: 0.065, 0.067; the stop rule fired on the final epoch), in-limit epoch 8 chosen; 18:24–23:38. Test AUC 0.890 |
| 4 | `a887f2558d654ceab702a8573e31b287` | 10 | 10, 0.043 | 0.545 | Completed within the gap; 23:38–04:52 (2026-12-06). Test AUC 0.889 |
| 5 | `fb19361b4349422897dc17f407b59a13` | 9 | 7, 0.031 | 0.533 | **Stopped early on the gap** in epoch 9 of 10 (epochs 8–9: 0.059, 0.070, up to 0.020 over); in-limit epoch 7 chosen; 04:52–09:33. Test AUC 0.887 |

Seed 3 is re-run (decided 2026-12-06, before seeing a rerun result): its last epochs went up to
0.017 over the gap limit, more than any overrun accepted so far (v4: 0.013). The rerun replaces
the first attempt in the 5-seed comparison **whatever its test score**; the first attempt
(`55f9ee716ffe406da43af66048651440`, test AUCPR 0.549) stays listed above for the record. The rerun
uses the same seed, so it starts identically but drifts (cuDNN is nondeterministic). If it also
ends more than 0.013 over, the config, not the seed, needs changing (a new `t3`).
