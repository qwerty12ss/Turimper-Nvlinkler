#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TMPDIR=$(mktemp -d /dev/shm/datt12.XXXXXXXX)
trap 'rm -rf -- "$TMPDIR"' EXIT
/usr/local/cuda-13.0/bin/nvcc -arch=sm_75 -std=c++17 -O3 -Xcompiler=-fPIC -shared --cudart shared --threads 2 -Xptxas=-v --ftz=false --fmad=true --prec-div=true gemm12.cu -o libgemm12.so.new >buildgemm.log 2>&1
mv libgemm12.so.new libgemm12.so
grep 'Used' buildgemm.log
