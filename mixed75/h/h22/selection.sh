#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$W"
test -e "$(cat root)/tracebWSP_11-000/activation.bin"
test -f "$E/STOP"
test -s data/density.csv
left=$((STOP_TIME-$(date +%s)-145))
test "$left" -gt 90
CUDA_VISIBLE_DEVICES="" exec timeout "$left" taskset -c 12 nice -n 10 "$PY" -u -B v3/selection.py "$@"
