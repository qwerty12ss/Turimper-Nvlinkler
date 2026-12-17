#!/bin/bash
set -euo pipefail
export eng="$p/tp2-H12-$1-engine-1216"
[[ "$1" =~ ^round[1-9][0-9]?$ && -f "$eng/STOP" && -f "$eng/tree7.so" && ! -e "$h12/STOP" ]]
export E=$eng
cd "$eng"
exec 7>"$h12/cardlock"
flock -n 7
if [[ -f engine.log ]];then mv engine.log "$h12/$1-$(date +%H%M%S).log";fi
if [[ -e "$lab/endwatch" ]];then mv "$lab/endwatch" "$h12/$1-watch-stop";fi
while [[ "$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)" -lt 90 ]];do
    [[ ! -e "$h12/STOP" && $(date +%s) -lt 1797396510 ]] || exit 3
    sleep 5
done
[[ $(date +%s) -lt 1797396510 ]]
date -Is
mv STOP "$h12"/previous-stop
trap 'touch STOP; touch "$lab/endwatch"' EXIT
"$py" "$tst/watch.py" > "$h12/$1-watch.log" 2>&1 &
watcher=$!
(while [[ ! -e STOP && ! -e "$h12/STOP" && $(date +%s) -lt 1797397140 ]];do sleep 4;done; touch STOP) &
guard=$!
bash lab.sh gate.py serve.py >engine.log 2>&1 || true
touch STOP; touch "$lab/endwatch"
wait "$watcher" || true
wait "$guard" || true
date -Is
