# Scripts

The purpose of the scripts folder is to be a location where developers can test out new ideas and
build functional code blocks prior to integration with the package command line interface.

# Available Scripts

1. plot_example.py - This script simply creates a data loader, adds some test files, and runs the
   existing plot utility.
2. run_detached.sh - Runs a long job (e.g. `deepnado -v -c config/baseline/v1_48filters_lr3e-4_12ep.json`) detached
   from the terminal with `setsid nohup`, logging to `logs/runs/<name>-<timestamp>.log`, with
   `exit=N` as the last line.
3. gpu_telemetry.sh - Logs GPU temperature, power draw, clocks and utilisation every 10 s (or the
   number of seconds given) to `logs/telemetry/gpu-<timestamp>.csv`, and CPU/NVMe temperature,
   load, free memory and swap use to `logs/telemetry/system-<timestamp>.csv`. Both are flushed line
   by line so the readings before a crash survive. `gpu_telemetry.sh stop` ends it.
4. compare_tornet.py - Scores checkpoints on the test split with the TorNet paper's metrics (AUC,
   AUC-PD, best CSI and ACC over thresholds) on its three views (all nulls, random nulls, warnings
   vs. confirmed tornadoes), for comparison with the paper's Table 2. It reads the model width from
   each checkpoint, prints each view's tornado rate to confirm the views match the paper's, and with
   `--out` saves the metrics and each checkpoint's path (JSON) and the per-sample probabilities
   (.npz). It splits the test set across every GPU (`--devices`, default all; `--workers` loader
   workers per device) and puts the samples back in order, so the output matches a one-GPU run.
   Every checkpoint, in a group or not, is listed next to the paper's 5-seed CNN numbers:
   `python scripts/compare_tornet.py -d /opt/tornet_data --cache-dir /opt/tornet_cache
   --out logs/compare/run v4=logs/<job>/<run id>/checkpoints/best-....ckpt`.
   Checkpoints that share a NAME (repeated, or a quoted glob such as
   `base='logs/<job>_seed*/*/checkpoints/best-*.ckpt'`) form a group: each is scored as NAME#1,
   NAME#2, ..., then the group is summarized as mean ± sample standard deviation next to the
   paper's 5-seed CNN result. Pair it with `deepnado -s N` to run the seeds.
   `--split train --subset holdout --holdout-fraction 0.1` scores a `val_fraction` run's
   validation episodes instead of the test split (`paper_figures.py` fits its recalibration on
   them: `logs/compare/{v4,t7}_val`).
5. epoch_curve.py - Scores every epoch checkpoint of one run (trained with `save_every_epoch`) on
   the test split and on the validation set (the held-out train episodes), each over the run's
   own years, reusing compare_tornet.py's parallel scoring. Writes the metrics overall, per paper
   view and per year (`<out>.csv`, `<out>.json`), the per-sample probabilities
   (`<out>_<set>.npz`), and three figures: AUCPR by epoch for training (from MLflow), validation
   and test next to the paper's CNN (`_aucpr.png`; `--no-paper` leaves the paper out), test AUC-PD by epoch in the three paper views
   (`_views.png`) and AUCPR by year and epoch (`_years.png`):
   `python scripts/epoch_curve.py -d /opt/tornet_data --cache-dir /opt/tornet_cache
   --run-dir logs/<job>/<run id> --out logs/epoch_curve/<name>`.
6. seed_curves.py - Plots several seeds of one config epoch by epoch: every seed's
   train/validation gap on one chart with the gap limit (`<out>_gap.png`), and one panel per seed
   with its training, validation and (from `epoch_curve.py --out` JSON, if given) test AUCPR
   (`<out>_aucpr.png`), plus `<out>.csv`. The curves come from each run's MLflow history:
   `python scripts/seed_curves.py --runs 'logs/<job>_seed*/*/' --epoch-curves
   'logs/epoch_curve/<name>_seed*.json' --out logs/seed_curves/<name>`.
7. baseline_report.py - Builds the PDF report for a multi-seed baseline (e.g.
   `docs/baseline/baseline-report.pdf`) from a config, a seed group's `compare_tornet.py --out`
   files and the seeds' MLflow runs (found from the run id in each checkpoint path). The PDF is
   self-contained: no MLflow links. Needs `pip install -e .[report]`:
   `python scripts/baseline_report.py -c config/baseline/v4_dropout0.1.json --compare
   logs/compare/v4_seeds --group v4 -o docs/baseline/baseline-report.pdf`.
8. paper_plots.py - Plots a `compare_tornet.py` seed group against the paper's 5-seed CNN:
   `<out>_metrics.png` (every measure and view, each seed, mean ± std beside the paper's, Welch
   p-values), `<out>_pr.png` (each seed's precision-recall curve per view) and, given
   `epoch_curve.py` JSON, `<out>_epochs.png` (test AUC-PD and AUC by epoch against the paper's
   band): `python scripts/paper_plots.py logs/compare/<name>_seeds <group> logs/paper_plots/<name>
   logs/epoch_curve/<name>_seed*.json`.
9. temporal_report.py - Builds the PDF report for a multi-seed temporal run (e.g.
   `docs/temporal_model/t7-report.pdf`, gitignored: build it locally): setup, the temporal series so far, each seed's run, the
   comparison with the paper (Welch's t-test) and the `paper_plots.py` and `seed_curves.py`
   figures. Self-contained like `baseline_report.py`, whose helpers it reuses. Needs
   `pip install -e .[report]`: `python scripts/temporal_report.py -c <config> --compare
   logs/compare/t7_seeds --group t7_seeds --paper-plots logs/paper_plots/t7 --seed-curves
   logs/seed_curves/t7 -o docs/temporal_model/t7-report.pdf`.
10. verify_cache.py - Checks a 4-frame sample cache (`deepnado-cache --frames 4`) for correctness and
   integrity, one worker per split/year: completion markers and no leftover `.partial` files, the
   last-frame files not rewritten, row counts, order, shapes and dtypes, per-frame labels and times
   (300 s apart), every row read for unwritten frames or inf values, and a random sample of rows
   compared exactly with the `.nc` files. It also reports repeated scans and per-frame label
   patterns, and exits 1 if anything is wrong (~10 min for all years with 8 workers):
   `python scripts/verify_cache.py -d /opt/tornet_data -c /opt/tornet_cache -j 8`.
11. frame_ablation.py - Scores multi-frame checkpoints on the test split as trained ("full") and
   with the earlier frames replaced three ways: "static" (copies of the latest frame: a storm that
   neither moves nor changes, an input never seen in training), "reversed" (the real earlier
   frames in reverse order), "other" (the earlier frames of a random test sample from a different
   storm episode: realistic history of the wrong storm, with no information about the label) and
   "other_same" (as "other", but from a sample of the same category: not an ablation, since the
   donor's history then carries the label; it shows how much the model reads from it). The latest
   frame, coordinates and labels never change. The full pass reproduces `compare_tornet.py`'s
   scores. Writes `<out>.json` (scores per mode and view) and `<out>.npz` (per-sample
   probabilities, keys `<name>|<mode>`), splitting the test set across every GPU:
   `python scripts/frame_ablation.py -d /opt/tornet_data --cache-dir /opt/tornet_cache
   --out logs/compare/t7_frame_ablation
   t7='logs/t7_attention_4f_10ep_identity_init_seed*/*/checkpoints/best-*.ckpt'`.
12. paper_figures.py - Makes the paper's figures (`fig_*.png`) and statistics (`stats.json`)
   from saved outputs only: means and Welch p-values against the paper and between our models
   (with Holm's correction per family of 12 tests), an equivalence test (TOST) of the baseline
   against the paper, a paired bootstrap over storm episodes and seeds (`--n-boot`, default 1000),
   detection by EF rating and frame-label pattern with p-values (at each seed's max-CSI threshold
   on its own validation episodes, applied unchanged to the test set, with the test CSI there), subset scores (AUC, AUC-PD and its
   skill over the base rate) with the number of tornadoes and episodes behind them, the reference
   metric as the TorNet code computes it (Keras, 2000 thresholds), Brier skill and a Platt
   recalibration fitted on the validation episodes, the calibration causes (the mean likelihood
   that `RECIPE_CONFIG`'s sample weights and label smoothing predict, and the Brier skill with
   each undone analytically), and the frame ablation. Inputs: the `v4_seeds`,
   `t7_seeds`, `t6_seeds` and `v4_val`/`t7_val` compare files and, when present, `t8_seeds`,
   `reference` (`score_reference.py`), the frame ablation, `seed_curves.py`'s
   `t6.csv`/`t7.csv`, the catalog and the tornadic test files' frame labels. It rebuilds the
   compare files' sample order with `query_catalog` (test, 2013–2022, seed 1234) and stops if it
   doesn't match: `python scripts/paper_figures.py -d /opt/tornet_data -o logs/paper`.
13. temporal_paper.py - Builds the academic paper (`docs/paper/deepnado-temporal-paper.pdf`) in
   the layout of the TorNet reference paper (two columns, running heads, full-width figures and
   tables at the top of a page, author-year references) from `paper_figures.py`'s output and the
   v4 and t7 configs. The text is in the script; numbers come from the statistics. Needs
   `pip install -e .[report]` and the Liberation Serif fonts:
   `python scripts/temporal_paper.py --figures logs/paper -o docs/paper/deepnado-temporal-paper.pdf`.
14. score_reference.py - Scores the TorNet authors' released CNN (`tornado_detector_baseline.keras`
   from Hugging Face, `tornet-ml/tornado_detector_baseline_v1`) with deepnado's own pipeline and
   metrics: it copies the Keras weights into a `TornadoLikelihood`, with the reference's own [-1, 1]
   input normalization and sigmoid output, and writes `<out>.json` (metrics per view, Brier skill)
   and `<out>.npz` in the compare files' sample order. Reads only the file's `config.json` and
   `model.weights.h5` (no code from it). Needs `pip install -e .[reference]` (h5py):
   `python scripts/score_reference.py -d /opt/tornet_data --cache-dir /opt/tornet_cache --keras
   logs/reference/tornado_detector_baseline.keras --out logs/compare/reference` (CPU by default).
15. init_scale.py - Measures, at initialization and on real test samples, how much the attention
   model's transformer changes the latest frame's CNN features before block 4 (update size
   relative to the features, before and after the final LayerNorm, and their cosine), for the
   default and the identity initialization over seeds 1–5:
   `python scripts/init_scale.py -d /opt/tornet_data --cache-dir /opt/tornet_cache --out
   logs/paper/init_scale.json` (CPU, a few minutes).
