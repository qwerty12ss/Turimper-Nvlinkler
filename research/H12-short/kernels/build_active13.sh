#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TMPDIR=/dev/shm
python3 -B gen_active13.py "$1"
nvcc=/usr/local/cuda-13.0/bin/nvcc
"$nvcc" -std=c++17 -arch=sm_75 -O3 --threads 2 --shared --cudart shared -Xcompiler -fPIC -Xptxas=-v active13.cu -o active13.so.tmp >active13-compile.log 2>&1 || { tail -16 active13-compile.log; exit 1; }
if grep -Eq '[1-9][0-9]* bytes spill' active13-compile.log; then grep -B2 -E '[1-9][0-9]* bytes spill' active13-compile.log|head -14; exit 1; fi
mv active13.so.tmp active13.so
sha256sum active13.cu active13.so
