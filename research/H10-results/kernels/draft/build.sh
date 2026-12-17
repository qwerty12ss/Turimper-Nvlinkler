#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export TMPDIR="$PWD"
NVCC=/usr/local/cuda-13.0/bin/nvcc
"$NVCC" --threads 2 -arch=sm_75 -std=c++17 -O3 -Xptxas=-v -Xcompiler -fPIC --shared --cudart=shared -L/usr/local/cuda-13.0/lib64 tree7.cu -o tree7.so.tmp
mv tree7.so.tmp tree7.so
