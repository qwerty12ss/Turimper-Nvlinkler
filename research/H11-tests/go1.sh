#!/bin/bash
set -euo pipefail
cd "$tst"
date;bash "$lab/start.sh" >"$lab/A1-boot-reset.log" 2>&1 & owner=$!
sleep 2
bash series.sh A1 > "$lab/A1.log" 2>&1 || { tail -2 "$lab/A1.log"|cut -c1-143;exit 1; }
wait "$owner" || true
# avoid re-running micro2 in the switch after its exhaustive test has passed
bash A2-after.sh >"$lab/A2-transition.log" 2>&1
