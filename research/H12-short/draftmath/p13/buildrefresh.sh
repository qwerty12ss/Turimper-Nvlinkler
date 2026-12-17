#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TMPDIR=$(mktemp -d /dev/shm/datt12.XXXXXXXX)
trap 'rm -rf -- "$TMPDIR"' EXIT
/usr/local/cuda-13.0/bin/nvcc -arch=sm_75 -std=c++17 -O3 -Xcompiler=-fPIC -shared --cudart shared --threads 2 -Xptxas=-v --ftz=false --fmad=true --prec-div=true refresh13.cu -o librefresh13.so.new >buildrefresh.log 2>&1
mv librefresh13.so.new librefresh13.so
grep 'Used' buildrefresh.log
