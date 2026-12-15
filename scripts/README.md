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
11. frame_ablation.py - Scores multi-frame checkpoints on the test split twice, as trained
   ("full") and with every earlier frame replaced by a copy of the latest one ("static": a storm
   that neither moves nor changes), to measure how much a model draws from the time history. The
   full pass reproduces `compare_tornet.py`'s scores. Writes `<out>.json` (scores per mode and
   view) and `<out>.npz` (per-sample probabilities, keys `<name>|<mode>`), splitting the test set
   across every GPU: `python scripts/frame_ablation.py -d /opt/tornet_data --cache-dir
   /opt/tornet_cache --out logs/compare/t7_frame_ablation
   t7='logs/t7_attention_4f_10ep_identity_init_seed*/*/checkpoints/best-*.ckpt'`.
12. paper_figures.py - Makes the paper's figures (`fig_*.png`) and statistics (`stats.json`:
   means, Welch p-values against the paper and between our models, detection by EF rating and
   frame-label pattern, false alarms by null category, Brier skill, the frame ablation) from saved
   outputs only: the `v4_seeds`, `t7_seeds` and `t6_seeds` compare files, the frame ablation,
   `seed_curves.py`'s `t6.csv`/`t7.csv`, the catalog and the tornadic test files' frame labels.
   It rebuilds the compare files' sample order with `query_catalog` (test, 2013–2022, seed 1234)
   and stops if it doesn't match: `python scripts/paper_figures.py -d /opt/tornet_data -o
   logs/paper`.
13. temporal_paper.py - Builds the academic paper (`docs/paper/deepnado-temporal-paper.pdf`) in
   the layout of the TorNet reference paper (two columns, running heads, full-width figures and
   tables at the top of a page, author-year references) from `paper_figures.py`'s output and the
   v4 and t7 configs. The text is in the script; numbers come from the statistics. Needs
   `pip install -e .[report]` and the Liberation Serif fonts:
   `python scripts/temporal_paper.py --figures logs/paper -o docs/paper/deepnado-temporal-paper.pdf`.
