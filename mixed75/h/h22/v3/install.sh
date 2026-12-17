#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$W"
[[ -f "$E/STOP" && ! -f "$E/state/key" ]] || exit 3
grep -q 'TP PASSED' runs/reservec*.log
grep -q 'actual OK' runs/reservec*.log
CUDA_VISIBLE_DEVICES="" "$PY" -B v3/overlay.py "$E"
for p in v3/src/*.py v3/lab/h22.so;do cmp "$p" "$E/${p##*/}";done
(cd "$E";CUDA_VISIBLE_DEVICES="" bash lab.sh -B "$W/dry_historical.py")
touch lab/c-ready
