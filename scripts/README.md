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
5. baseline_report.py - Builds the PDF report for a multi-seed baseline (e.g.
   `docs/baseline/baseline-report.pdf`) from a config, a seed group's `compare_tornet.py --out`
   files and the seeds' MLflow runs (found from the run id in each checkpoint path). The PDF is
   self-contained: no MLflow links. Needs `pip install -e .[report]`:
   `python scripts/baseline_report.py -c config/baseline/v4_dropout0.1.json --compare
   logs/compare/v4_seeds --group v4 -o docs/baseline/baseline-report.pdf`.
6. verify_cache.py - Checks a 4-frame sample cache (`deepnado-cache --frames 4`) for correctness and
   integrity, one worker per split/year: completion markers and no leftover `.partial` files, the
   last-frame files not rewritten, row counts, order, shapes and dtypes, per-frame labels and times
   (300 s apart), every row read for unwritten frames or inf values, and a random sample of rows
   compared exactly with the `.nc` files. It also reports repeated scans and per-frame label
   patterns, and exits 1 if anything is wrong (~10 min for all years with 8 workers):
   `python scripts/verify_cache.py -d /opt/tornet_data -c /opt/tornet_cache -j 8`.
