#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export TMPDIR="$PWD" CUDA_VISIBLE_DEVICES=
python3 -B gpu_gen.py
NVCC=/usr/local/cuda-13.0/bin/nvcc
"$NVCC" --threads 2 -arch=sm_75 -std=c++17 -DH12_TEST=0 -O3 -Xptxas=-v -Xcompiler -fPIC --shared --cudart=shared -L/usr/local/cuda-13.0/lib64 tree14.cu -o tree14.so.tmp
mv tree14.so.tmp tree14.so
! nm -D --defined-only tree14.so|grep -Eq ' (snapshot13|bytes13)$'
sha256sum tree14.cu tree14.so unigram.cuh gpu_gen.py h10state.inc h10feedback.inc parameters.inc > gpu.sha256
