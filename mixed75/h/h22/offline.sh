#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$W"
test -e lab/trace_ready
test ! -e lab/trace_removed
CUDA_VISIBLE_DEVICES="" exec taskset -c 12 nice -n 10 "$PY" -u -B offline.py
