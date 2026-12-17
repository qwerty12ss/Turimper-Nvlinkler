#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TMPDIR=/dev/shm
python3 -B gen_keep8.py >keep8-compile.log
nvcc=/usr/local/cuda-13.0/bin/nvcc
"$nvcc" -I../../../qwen4-fp8-sm75-tp2/.build/seppia/src -std=c++17 -arch=sm_75 -O3 --threads 2 --shared --cudart shared -Xcompiler -fPIC -Xptxas=-v keep8.cu -o keep8.so.tmp >>keep8-compile.log 2>&1 || { tail -18 keep8-compile.log; exit 1; }
mv keep8.so.tmp keep8.so
grep -E 'spill|Used [0-9]+ registers' keep8-compile.log|tail -26
sha256sum keep8.so
