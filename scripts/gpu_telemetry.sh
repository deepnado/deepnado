#!/usr/bin/env bash
# Log GPU and system health every N seconds (default 10), detached, so the last readings before a
# crash or power loss survive it. Lines are flushed as they are written.
#   logs/telemetry/gpu-<ts>.csv     per GPU: temperature, power draw/limit, SM clock, fan, utilisation
#   logs/telemetry/system-<ts>.csv  CPU package and NVMe temperature, 1-min load, free memory, swap
#
#   scripts/gpu_telemetry.sh [seconds]   # start; prints the pids and files
#   scripts/gpu_telemetry.sh stop
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/telemetry
pidfile=logs/telemetry/gpu_telemetry.pid
if [ "${1:-}" = "stop" ]; then
    # shellcheck disable=SC2046
    kill $(cat "$pidfile") && rm -f "$pidfile" && echo stopped
    exit 0
fi
if [ -f "$pidfile" ] && kill -0 $(cat "$pidfile") 2>/dev/null; then
    echo "already running (pids $(cat "$pidfile"))"
    exit 0
fi
interval=${1:-10}
ts=$(date +%Y%m%d-%H%M%S)
gpu_out="logs/telemetry/gpu-$ts.csv"
sys_out="logs/telemetry/system-$ts.csv"
fields=timestamp,index,temperature.gpu,power.draw,power.limit,clocks.sm,fan.speed,utilization.gpu
setsid nohup stdbuf -oL nvidia-smi --query-gpu=$fields --format=csv -l "$interval" \
    >"$gpu_out" 2>&1 </dev/null &
gpu_pid=$!

# hwmon sensor by driver name (coretemp = Intel CPU package, k10temp = AMD, nvme = SSD), in °C.
hwmon_temp() {
    for h in /sys/class/hwmon/hwmon*; do
        if [ "$(cat "$h/name")" = "$1" ] && [ -r "$h/temp1_input" ]; then
            echo $(($(cat "$h/temp1_input") / 1000))
            return
        fi
    done
    echo ""
}
export -f hwmon_temp
setsid nohup bash -c '
    echo "timestamp,cpu_temp_c,nvme_temp_c,load1,mem_available_mb,swap_used_mb"
    while true; do
        cpu=$(hwmon_temp coretemp); [ -n "$cpu" ] || cpu=$(hwmon_temp k10temp)
        read -r load1 _ </proc/loadavg
        avail=$(awk "/^MemAvailable/ {print int(\$2/1024)}" /proc/meminfo)
        swap=$(awk "/^SwapTotal/ {t=\$2} /^SwapFree/ {f=\$2} END {print int((t-f)/1024)}" /proc/meminfo)
        echo "$(date "+%Y/%m/%d %H:%M:%S"),$cpu,$(hwmon_temp nvme),$load1,$avail,$swap"
        sleep "$0"
    done' "$interval" >"$sys_out" 2>&1 </dev/null &
echo "$gpu_pid $!" >"$pidfile"
echo "pids $gpu_pid $!  files $gpu_out $sys_out"
