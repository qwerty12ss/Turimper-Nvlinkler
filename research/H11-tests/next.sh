#!/bin/bash
set -euo pipefail
cd "$tst"
for i in {1..300};do
  if [[ -f "$eng/STOP" ]] && grep -q '^VERIFIED TRACE/' "$lab/A2-trace.log" && grep -q '^DONE A2' "$lab/A2.log";then break;fi
  sleep 2
done
[[ -f "$eng/STOP" ]]
grep '^VERIFIED TRACE/' "$lab/A2-trace.log"
for i in {1..100};do
 if nvidia-smi --query-gpu=memory.used -i 3,4 --format=csv,noheader,nounits|awk '{if($1>=1200)bad=1}END {exit bad||NR!=2}';then break;fi
 sleep 1
done
sleep 5
cd "$eng"
mv STOP "$lab/stop-a2-finished"
bash lab.sh gate.py "$tst/compute/run12c.py" >"$lab/12c.log" 2>&1 || tail -4 "$lab/12c.log"
touch STOP
cd "$tst"
bash laboratory.sh H11K > "$lab/K-lifecycle.log" 2>&1
bash laboratory.sh H11F > "$lab/F-lifecycle.log" 2>&1
echo "k+f finished $(date -Is)"
