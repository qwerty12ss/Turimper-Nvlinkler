#!/bin/bash
set -euo pipefail
cd "$tst"
bash transition.sh A2
echo "START A2 $(date -Is)"
bash "$lab/start.sh" >"$lab/A2.boot" 2>&1 & owner=$!
sleep 2
STAY=1 bash series.sh A2 > "$lab/A2.log" 2>&1 || { tail -7 "$lab/A2.log";exit 1; }
cd "$eng"
bash lab.sh "$lab/run.py" TRACE 128 seo 1 > "$lab/A2-trace.log" 2>&1
cmp "$lab/results/TRACE/128-seo/cold1/seo.hashes" "$lab10/results/H10/128-seo/cold1/seo.hashes"
bash "$lab/stop.sh"
wait "$owner" || true
echo "A2 collected $(date -Is)"
