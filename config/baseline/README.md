# Full-run config versions

One file per full training run, named `vN_<description>.json`, in the order the runs were made.
The numbering restarted at v1 on 2026-12-02, when the project settled on 48 start filters (the
TorNet paper's width, ~4.7 M parameters). The earlier 64-filter series, its MLflow runs and its
local report were deleted.

On 2026-12-04 the MLflow runs of v1–v3 (and every non-v4 run) were deleted at the user's request,
so their run ids below no longer resolve; the results in the table are the record. v4 and its
seeds 1–5 are kept, in MLflow and locally, as the temporal model's comparison group.

Rules:

- **A version is never edited after it has run.** A change, however small, is a new file with the
  next number. That keeps every result traceable to the exact config that produced it.
  One exception was made: on 2026-12-03 the sample cache moved from the home directory to
  `/opt/tornet_cache`, and `cache_dir` in v1–v4 was updated to match. That is a file location
  only; the cached data, and so the results, are unchanged. The MLflow params of those runs still
  show the old path.
- **`job_name` is the file name without `.json`**, so the MLflow run, the checkpoint directory and
  the file match.
- **Add a row below** when a version runs, and fill in its result when it finishes.
- **Keep `start_filters` at 48, `epochs` at 12 and `batch_size` at 32**, and vary everything else.
  Change the epochs only if a config overfits.

| Version | Change from the previous version | MLflow run (experiment `baseline`) | Epochs run | Chosen epoch, gap | Test AUCPR | Result |
| --- | --- | --- | --- | --- | --- | --- |
| [v1](v1_48filters_lr3e-4_12ep.json) | Start: 48 filters, AdamW 3e-4 with 1-epoch warmup and cosine decay, dropout 0.3, azimuth shift ±24, label smoothing 0.1, weight decay 0.05, seed 1234, 12 epochs, batch size 32 | `5a1eb970f7444737a78422e1a21dae8f` | 12 | 12, 0.030 | 0.521 | Completed within the gap; just under the paper (0.529), val still rising |
| [v2](v2_lr4e-4.json) | Learning rate 4e-4 (was 3e-4) | `b3c5d2d3ad8843d8863484f861af4faf` | 12 | 12, 0.022 | 0.518 | Completed within the gap; no better than v1 |
| [v3](v3_dropout0.2.json) | v1 (LR 3e-4) with dropout 0.2 (was 0.3) | `57cc800df04d4504809e21ea44e35d7e` | 12 | 12, 0.040 | 0.525 | Completed within the gap; level with the paper (0.529 ± 0.009) |
| [v4](v4_dropout0.1.json) | Dropout 0.1 (was 0.2) | `54a1b987aae64223a50e6f0529e925a5` | 12 | 11, 0.048 | 0.538 | Completed within the gap, at its edge (epoch 12: 0.051); above the paper on every view |

## Seed runs

v4 was re-run with seeds 1–5 (`deepnado -c config/baseline/v4_dropout0.1.json -s N`, job names
`v4_dropout0.1_seed<N>`) to compare with the paper's 5-seed mean. The comparison and full write-up
are in [`docs/baseline/baseline-report.pdf`](../../docs/baseline/baseline-report.pdf).

| Seed | MLflow run (experiment `baseline`) | Epochs run | Chosen epoch, gap | Test AUCPR | Result |
| --- | --- | --- | --- | --- | --- |
| 1 | `deafd22c61254bd29cd6886669a63bb0` | 12 | 9, 0.028 | 0.525 | Completed; epochs 11–12 over the gap, so epoch 9 chosen |
| 2 | `0fd7e8d1cbfb4f65908bf92d0bdad7fb` | 12 | 12, 0.047 | 0.535 | Completed within the gap |
| 3 | `7f19539691a14cd6b98f38bb3c3df645` | 12 | 12, 0.049 | 0.526 | Completed within the gap |
| 4 | `a6f59ba33c0a449f93b50d20abc8e640` | 12 | 12, 0.036 | 0.524 | Completed within the gap |
| 5 | `a8bf5ff3ec9b4de485652a6bbacc8cd6` | 12 | 10, 0.050 | 0.512 | Completed; epochs 11–12 over the gap, so epoch 10 chosen; slow start |
| Mean ± std | | | 0.042 ± 0.010 | 0.524 ± 0.008 | Paper CNN: 0.529 ± 0.009 |

The configs directly in `config/` (`config.json`, `e2e_config.json`, `large_e2e_config.json`) are
small dev and smoke-test runs, not versions.
