#!/usr/bin/env bash
# Log GPU temperature, power and clocks every N seconds (default 10) to a CSV, detached, so the
# last readings before a crash or power loss survive. Lines are flushed as they are written.
#
#   scripts/gpu_telemetry.sh            # start; prints the pid and file
#   scripts/gpu_telemetry.sh stop
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/telemetry
pidfile=logs/telemetry/gpu_telemetry.pid
if [ "${1:-}" = "stop" ]; then
    kill "$(cat "$pidfile")" && rm -f "$pidfile" && echo stopped
    exit 0
fi
if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "already running (pid $(cat "$pidfile"))"
    exit 0
fi
interval=${1:-10}
out="logs/telemetry/gpu-$(date +%Y%m%d-%H%M%S).csv"
fields=timestamp,index,temperature.gpu,power.draw,power.limit,clocks.sm,fan.speed,utilization.gpu
setsid nohup stdbuf -oL nvidia-smi --query-gpu=$fields --format=csv -l "$interval" \
    >"$out" 2>&1 </dev/null &
echo $! >"$pidfile"
echo "pid $!  file $out"
