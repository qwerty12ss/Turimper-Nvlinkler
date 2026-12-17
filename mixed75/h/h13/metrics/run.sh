#!/bin/bash
# Warm laboratory server required. This script never starts/stops a model or changes driver settings.
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$1" && pwd)
H=$(cd "$2" && pwd)
mode=${3:-3}
name=${4:-met128}
export X H
export H13_FREQ=${H13_FREQ:-10000}
[[ "$H13_FREQ" =~ ^(3000|10000)$ ]] || exit 2
[[ "$X" == */tp2-H13-lab-engine-1216 && "$H/metrics" == "$D" && "$name" =~ ^[a-zA-Z0-9_-]+$ && "$mode" =~ ^[34]$ ]]
cd "$X"
test ! -e STOP && test ! -e "$H/results/$name" || { echo 'Lab stopped or output already exists'; exit 2; }
NS=$(realpath ../tp2-ncu-5-1214/ncu/opt/nvidia/nsight-compute/2025.3.1/host/target-linux-x64/nsys)
test -x "$NS"
result="$D/$name"
mkdir -m 700 "$result"
ram=$(mktemp -d /dev/shm/h13metric.XXXXXXXX)
echo "$H13_FREQ" > "$result/frequency"
echo "$ram" > "$result/ram.path"
echo "Report directory $ram; summaries $result"
bash lab.sh -B "$D/parse.py" --check
(
    # Wait for the profiler to initialize before any requests. The system profiler
    # follows only /usr/bin/tail, while the actual workload runs unprivileged.
    for i in $(seq 1 50); do
        if test -e "$ram/nsys-failed"; then exit 3; fi
        if grep -q 'Collecting data' "$result/nsys.log" 2>/dev/null;then break;fi
        sleep 0.1
    done
    sleep 1
    test ! -e "$ram/nsys-failed" && test ! -e STOP || exit 3
    plan="0:time:fox,$mode:warm:fox,$mode:time:fox,$mode:time:text,0:time:text"
    if [[ "$name" == met128c ]];then plan="$mode:time:fox,$mode:time:fields,$mode:time:text,$mode:time:fox,$mode:time:text";fi
    bash lab.sh -B "$H/cases.py" "$name" 128 "$plan"
) > "$result/cases.log" 2>&1 & probe=$!
status=0
(
    cd "$ram"
    # Private 0700 directory. File itself must be readable by the invoking uid.
    umask 022
    sudo -n "$NS" profile -s none --cpuctxsw=none --trace=none \
       --gpu-metrics-devices=3,4 --gpu-metrics-set=tu10x --gpu-metrics-frequency="$H13_FREQ" \
       -o "$ram/metrics" /usr/bin/tail --pid="$probe" -s .15 -f /dev/null || { rc=$?; touch "$ram/nsys-failed"; exit "$rc"; }
) > "$result/nsys.log" 2>&1 & prof=$!
probe_rc=0
wait "$probe" || probe_rc=$?
wait "$prof" || status=$?
tail -n 8 "$result/cases.log"
if ((status!=0));then tail -c 700 "$result/nsys.log";exit "$status";fi
if ((probe_rc!=0));then exit "$probe_rc";fi
test -r "$ram/metrics.nsys-rep" || { echo 'Cannot read profiler output'; ls -l "$ram";exit 5; }
TMPDIR="$ram" HOME="$ram" XDG_CACHE_HOME="$ram/cache" "$NS" export -t parquetdir -o "$ram/parquet" "$ram/metrics.nsys-rep" > "$result/export.log" 2>&1 || { tail -c 480 "$result/export.log"; exit 6; }
TMPDIR="$ram" bash lab.sh -B "$D/parse.py" "$ram/parquet" "$H/results/$name/results.jsonl" "$result"
