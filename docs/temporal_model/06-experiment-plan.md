# 6. Experiment plan

All runs follow the existing rules: the 0.05 train/validation gap limit (check the `gap_limit_met`
and `stopped_on_gap_epoch` tags after every run), 48 filters, 12 epochs, 32 samples per GPU per
update, `val_fraction: 0.1`, test on the whole test split 2013–2022. Configs go in
`config/temporal/tN_<description>.json` (`job_name` = file name), with an index and results table in
`config/temporal/README.md`, and are **never edited after they run**. MLflow experiment:
`temporal`. Every T > 1 config sets `gpu_preprocess: true`.

Times are from [Hardware fit](05-hardware-fit.md) (estimates until Phase 0 measures them).

```mermaid
flowchart LR
    P0["Phase 0<br/>free disk, build,<br/>benchmark, parity"] --> P1["Phase 1<br/>2-frame early fusion"]
    P1 --> P2["Phase 2<br/>4-frame arms<br/>seed 1234"]
    P2 --> P3["Phase 3<br/>extras on the best arm<br/>+ BatchNorm control"]
    P3 --> P4["Phase 4<br/>5 seeds, 1/2/4-frame ablation,<br/>paper comparison"]
```

## Phase 0: groundwork (no model results)

1. ~~Remove the local download tarballs~~ (done 2026-12-03: 511 GB free).
2. Implement the changes in [Changes to the baseline](02-changes-to-baseline.md), with tests.
3. Build frame 3 for all years (2-frame cache), then frames 1–2 (4-frame cache), timing one year
   first.
4. Run the [hardware benchmarks](05-hardware-fit.md#phase-0-benchmarks); update that page.
5. **Parity checks**, both seed 1234:
   - `n_frames: 1`, all new keys at defaults: must match v4's test AUCPR 0.538 (same code path).
   - `n_frames: 1`, `gpu_preprocess: true` (config `t0_gpu_preprocess_1f`): must land within seed
     noise of v4 (v4's 5 seeds: 0.524 ± 0.008).

Time: ~1 day of work plus the cache build, ~3 h of runs.

## Phase 1: first temporal result

| Config | Change | Est. time |
| --- | --- | --- |
| `t1_early_2f` | `n_frames: 2`, early fusion | ~1 h 30 |

Fits on the current disk, so it can run while the frames 1–2 cache builds. Checks the whole
pipeline end to end and gives a first signal.

## Phase 2: which architecture (4 frames, seed 1234)

| Config | Change from t1 | Est. time |
| --- | --- | --- |
| `t2_early_4f` | `n_frames: 4` | ~1 h 40 |
| `t3_late_b3_4f` | late fusion, `temporal.fusion_block: 3`, batch 16 × 2 | ~3 h 05 |
| `t4_conv3d_4f` | (2+1)D, batch 16 × 2 | ~3 h |
| `t5_convlstm_4f` | ConvLSTM, batch 16 × 2 | ~3 h 30 |
| `t6_late_b2_4f` (optional) | late fusion, `temporal.fusion_block: 2` | ~2 h 50 |

`t6` runs only if late fusion leads, to see whether combining earlier or later matters. One seed
can't separate arms closer than ~0.008 AUCPR (v4's seed spread); arms within that of the leader go
forward to Phase 4 as a pair.

Time: ~11–14 h.

## Phase 3: features, one at a time, on the best arm

Each run adds one feature to the Phase 2 winner, so its effect is measurable on its own. A feature
is kept if it improves test AUCPR without breaking the gap rule.

| Config | Change | Notes |
| --- | --- | --- |
| `t7_..._fdrop0.1` | `temporal.frame_dropout: 0.1` | Regularizer; also the first fix if Phase 2 arms overfit |
| `t8_..._aux0.3` | `temporal.aux_loss_weight: 0.3` | Uses the per-frame labels |
| `t9_..._bn` | `batchnorm: true` | Same LR (3e-4) |
| `t10_bn_1f` | 1 frame + `batchnorm: true` | **Control:** BatchNorm's gain without time |
| `t11_early_4f_diff` | early fusion + `temporal.difference_channels: true` | On the early arm whichever arm won; it only applies there |

Then one combined run with the kept features (`t12_...`). Time: ~10–16 h.

## Phase 4: the paper's numbers

1. **Best config × seeds 1–5** (`deepnado -c <config> -s N`), against v4's 5 seeds. ~9–16 h.
2. **Frame ablation:** the same config at `n_frames: 2` × seeds 1–5 (1 frame is v4). Shows whether
   gains grow with the number of frames. ~7–8 h (early fusion) to ~14 h (late fusion).
3. If BatchNorm was kept: `t10_bn_1f` × seeds 1–5 too, so the comparison separates BatchNorm from
   time. ~7 h.
4. `scripts/compare_tornet.py` on every group: AUC, AUCPR, AUC-PD, best CSI, for all nulls, random
   nulls and warnings vs. confirmed tornadoes, next to the paper's 5-seed CNN.
   **Repeated-scan check:** score the test samples with and without a repeated frame separately,
   within each label (285 test samples have one). If the model reacts to repeats, scores differ
   between the two groups at the same label, which would point to the small train-split link
   between repeats and tornado labels described in
   [hyperparameters](04-training-features-and-hyperparameters.md#frame-dropout).
5. A PDF report in `docs/temporal_model/`, built like `scripts/baseline_report.py` (Welch's t-test
   p-values against v4 and the paper).
6. **Prior-work check** right before writing: repeat the 2026-12-01 search and read the Lincoln
   Lab AMS 2025 abstract ("Utilizing Deep Neural Networks for Short-Term Tornado Prediction and
   Detection using Multi-Modal Datasets") before claiming that no one has used TorNet's frames.

## Success criterion

The temporal model succeeds if its 5-seed mean test AUCPR is above v4's (0.524 ± 0.008) with
Welch's t-test p < 0.05, every seed meets the gap rule at its chosen checkpoint (a late overrun with
an in-limit checkpoint is acceptable, as for v4), and it is at least level on the other test views.
The 1/2/4-frame ablation and the BatchNorm control say where the gain comes from.

A null result (no arm beats v4) is still reported, with the ablation showing it.

## Budget

| Phase | Rig time (estimate) |
| --- | --- |
| 0 | ~3 h of runs + cache build (hours, CPU-bound) |
| 1 | ~1.5 h |
| 2 | ~11–14 h |
| 3 | ~10–16 h |
| 4 | ~25–40 h |
| **Total** | **~50–70 h** of rig time, about 3 days back to back |

The upper end assumes late fusion wins (its runs are ~2× longer) and BatchNorm is kept (adds a
control group). Runs are sequential, and **the whole program runs on one machine**: results
from different hardware are never mixed in one comparison. That machine is the test rig, unless
the Mac benchmark in [Appendix A](appendix-a-macbook-m5-max.md) says to move everything, v4
baseline included, to the Mac.
