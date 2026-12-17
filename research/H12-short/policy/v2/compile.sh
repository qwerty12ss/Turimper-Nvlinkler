#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export TMPDIR="$PWD" CUDA_VISIBLE_DEVICES=
python3 -B gen.py
NVCC=/usr/local/cuda-13.0/bin/nvcc
for spec in '0 tree13' '1 test13';do
  read -r mark output <<<"$spec"
  "$NVCC" --threads 2 -arch=sm_75 -std=c++17 -DH12_TEST="$mark" -O3 -Xptxas=-v -Xcompiler -fPIC --shared --cudart=shared -L/usr/local/cuda-13.0/lib64 tree13.cu -o "$output.so.tmp"
  mv "$output.so.tmp" "$output.so"
done
! nm -D --defined-only tree13.so| grep -Eq ' (snapshot13|bytes13)$'
sha256sum tree13.cu tree13.so test13.so extra.cuh gen.py h10state.inc h10feedback.inc parameters.inc > build.sha256
