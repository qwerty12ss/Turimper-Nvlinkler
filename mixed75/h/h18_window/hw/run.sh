#!/bin/bash
set -euo pipefail
cd "$Z"
test -e STOP
test ! -e "$U/ABORT_HARDWARE"
export E="$Z" eng="$Z" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
flock -n "$H/cardlock" bash lab.sh -B "$U/hw/gate18.py" "$U/hw/$1.py" "${@:2}"
