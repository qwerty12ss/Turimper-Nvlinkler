#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export TMPDIR="$PWD" CUDA_VISIBLE_DEVICES=
python3 -B gen.py
NVCC=/usr/local/cuda-13.0/bin/nvcc
"$NVCC" --threads 2 -arch=sm_75 -std=c++17 -O3 -Xptxas=-v -Xcompiler -fPIC --shared --cudart=shared -L/usr/local/cuda-13.0/lib64 tree12.cu -o tree12.so.tmp
mv tree12.so.tmp tree12.so
sha256sum tree12.cu tree12.so fast12.cuh gen.py h10state.inc h10feedback.inc parameters.inc > build.sha256
