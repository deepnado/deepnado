# Scripts

The purpose of the scripts folder is to be a location where developers can test out new ideas and
build functional code blocks prior to integration with the package command line interface.

# Available Scripts

1. plot_example.py - This script simply creates a data loader, adds some test files, and runs the
   existing plot utility.
2. run_detached.sh - Runs a long job (e.g. `deepnado -v -c config/full_e2e_config.json`) detached
   from the terminal with `setsid nohup`, logging to `logs/runs/<name>-<timestamp>.log`, with
   `exit=N` as the last line.
3. gpu_telemetry.sh - Logs GPU temperature, power draw, clocks and utilisation every 10 s (or the
   number of seconds given) to `logs/telemetry/gpu-<timestamp>.csv`, and CPU/NVMe temperature,
   load, free memory and swap use to `logs/telemetry/system-<timestamp>.csv`. Both are flushed line
   by line so the readings before a crash survive. `gpu_telemetry.sh stop` ends it.
