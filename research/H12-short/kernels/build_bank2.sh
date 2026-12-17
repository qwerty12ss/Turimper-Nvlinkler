#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TMPDIR=/dev/shm
python3 -B gen_bank2.py "$1"
nvcc=/usr/local/cuda-13.0/bin/nvcc
"$nvcc" -std=c++17 -arch=sm_75 -O3 --threads 2 --shared --cudart shared -Xcompiler -fPIC -Xptxas=-v bank2.cu -o bank2.so.tmp >bank2-compile.log 2>&1 || { tail -16 bank2-compile.log; exit 1; }
if grep -Eq '[1-9][0-9]* bytes spill' bank2-compile.log; then grep -B2 -E '[1-9][0-9]* bytes spill' bank2-compile.log|head -14; exit 1; fi
mv bank2.so.tmp bank2.so
sha256sum bank2.cu bank2.so
