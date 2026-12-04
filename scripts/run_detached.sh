#!/usr/bin/env bash
# Run a long job detached from the terminal, so it survives an SSH or Claude Code session ending.
# Output goes to logs/runs/<name>-<timestamp>.log (not /tmp, so it survives a reboot), and the
# job's exit code is appended as the last line ("exit=N").
#
#   scripts/run_detached.sh v6 deepnado -v -c config/baseline/v6_48filters_10ep.json
#   tail -f logs/runs/full-*.log
set -euo pipefail
if [ $# -lt 2 ]; then
    echo "usage: $0 <name> <command> [args...]" >&2
    exit 2
fi
name=$1
shift
cd "$(dirname "$0")/.."
mkdir -p logs/runs
log="logs/runs/${name}-$(date +%Y%m%d-%H%M%S).log"
if [ -f venv/bin/activate ]; then
    # shellcheck disable=SC1091
    . venv/bin/activate
fi
export MLFLOW_DISABLE_AGENT_HINT=1
# setsid: new session, no controlling terminal, so no SIGHUP when the login ends.
setsid nohup bash -c '"$@"; echo "exit=$?"' _ "$@" >"$log" 2>&1 </dev/null &
echo "pid $!  log $log"
