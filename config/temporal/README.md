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

## Seed runs

t1 is re-run with seeds 1–5 (`deepnado -c config/temporal/t1_attention_4f_10ep.json -s N`, job
names `t1_attention_4f_10ep_seed<N>`), one after another from 2026-12-05 07:58 (~5 h 15 each), to
compare with the paper's 5-seed CNN with Welch's t-test.

| Seed | MLflow run (experiment `temporal`) | Epochs run | Chosen epoch, gap | Test AUCPR | Result |
| --- | --- | --- | --- | --- | --- |
| 1 | `329b384d5a5b4793bc13ec7847f78598` | 10 | 9, 0.039 | 0.559 | Completed within the gap (epoch 10: 0.048); 07:58–13:10. Test AUC 0.894 |
| 2 | `9139fd8071744f00a302ef095a63a714` | 10 | 10, 0.043 | 0.554 | Completed within the gap; 13:10–18:24. Test AUC 0.894 |
| 3 | `55f9ee716ffe406da43af66048651440` | 10 | 8, 0.035 | 0.549 | Completed; last epochs over the gap (epochs 9–10: 0.065, 0.067; the stop rule fired on the final epoch), in-limit epoch 8 chosen; 18:24–23:38. Test AUC 0.890 |
| 4 | `a887f2558d654ceab702a8573e31b287` | 10 | 10, 0.043 | 0.545 | Completed within the gap; 23:38–04:52 (2026-12-06). Test AUC 0.889 |
| 5 | `fb19361b4349422897dc17f407b59a13` | | | | Running (from 04:52) |

Seed 3 is re-run (decided 2026-12-06, before seeing a rerun result): its last epochs went up to
0.017 over the gap limit, more than any overrun accepted so far (v4: 0.013). The rerun replaces
the first attempt in the 5-seed comparison **whatever its test score**; the first attempt
(`55f9ee716ffe406da43af66048651440`, test AUCPR 0.549) stays listed above for the record. The rerun
uses the same seed, so it starts identically but drifts (cuDNN is nondeterministic). If it also
ends more than 0.013 over, the config, not the seed, needs changing (a new `t3`).
