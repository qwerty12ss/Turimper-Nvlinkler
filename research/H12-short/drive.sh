#!/bin/bash
# Single server for several disjoint short series. All calls are bounded by wall time and user's traffic has priority.
set -euo pipefail
round=$1;shift
cd "$home12"
[[ "$round" =~ ^round[3-9][0-9]?$ ]]
dir="$p/tp2-H12-$round-engine-1216"
[[ -f "$dir/STOP" && -e "$dir/policy12" && ! -e "$h12/STOP" ]]
if [[ "$round" = round3 ]];then
    for i in {1..1200};do
       if grep -q '^CONTROL FINISHED' "$h12/control.log";then break;fi
       if grep -qE 'Error: |failed|Traceback' "$h12/control.log" || test -e "$h12/STOP";then exit 2;fi
       sleep 3
    done
    grep -q '^CONTROL FINISHED' "$h12/control.log"
fi
echo "START $round $(date -Is)"
bash server.sh "$round" > "$h12/$round-boot.log" 2>&1 & owner=$!
sleep 2
cd "$dir"
trap 'touch STOP;wait "$owner" || true' EXIT
for i in {1..600};do
    if grep -q 'Application startup complete' engine.log;then break;fi
    if grep -Eq 'Traceback|Error: |yielding|RAM below|Application startup failed' engine.log || [[ -e STOP ]];then echo "failed";exit 2;fi
    sleep 2
done
grep -q 'Application startup complete' engine.log
for f in "$@"; do
    [[ "$f" =~ ^[a-zA-Z0-9_.-]+\.sh$ && -e "$home12/$f" ]]
    echo "RUN $f $(date -Is)"
    bash "$home12/$f"
    echo "DONE $f $(date -Is)"
done
touch STOP
wait "$owner"
trap - EXIT
echo "$round COMPLETE $(date -Is)"
