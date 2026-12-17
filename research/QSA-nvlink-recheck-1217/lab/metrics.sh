#!/bin/bash
# Warm laboratory server required. This script never starts/stops a model or changes driver settings.
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$1" && pwd)
H=$(cd "$2" && pwd)
mode=${3:-512}
name=${4:-met128}
export X H
export H13_FREQ=${H13_FREQ:-3000}
[[ "$H13_FREQ" =~ ^(3000|10000)$ ]] || exit 2
[[ "$X" == */tp2-qnv2-1217 && "$H/lab" == "$D" && "$name" =~ ^[a-zA-Z0-9_-]+$ && "$mode" =~ ^(64|128|256|512)$ ]]
cd "$X"
test ! -e STOP && test ! -e "$H/results/$name" || { echo 'Lab stopped or output already exists'; exit 2; }
NS=$(realpath ../tp2-ncu-5-1214/ncu/opt/nvidia/nsight-compute/2025.3.1/host/target-linux-x64/nsys)
test -x "$NS"
result="$H/data/$name"
mkdir -m 700 "$result"
ram=$(mktemp -d "$(cat "$H/root")/hw.XXXXXXXX")
echo "$H13_FREQ" > "$result/frequency"
echo "$ram" > "$result/ram.path"
echo "Report directory $ram; summaries $result"
bash lab.sh -B "$D/counters.py" --check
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
    export FAST_PLAN=1 GDN14=packed Q14=01 HC14=2 DUO14=1
    bash lab.sh -B "$H/lab/collect.py" "$name" "$mode" '18:pBtimers:fox,18:pStimers:fox,18:pstimers:fox,18:pbtimers:fox,18:pstimers:fox,18:pbtimers:fox,18:pBtimers:fox,18:pStimers:fox,18:pbtimers:fox,18:pstimers:fox,18:pStimers:fox,18:pBtimers:fox,18:pbtimers:fox,18:pStimers:fox,18:pstimers:fox,18:pBtimers:fox'
    sleep 1.5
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
TMPDIR="$ram" bash lab.sh -B "$D/counters.py" "$ram/parquet" "$H/results/$name/results.jsonl" "$result"
