#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=
export CUDA_HOME=/usr/local/cuda-13.0
export TMPDIR=$(mktemp -d /dev/shm/qsa11-tail.XXXXXXXX)
trap 'rm -rf -- "$TMPDIR"' EXIT
"$CUDA_HOME/bin/nvcc" --threads 2 -arch=sm_75 -std=c++17 -O3 -Xcompiler -fPIC --shared --cudart=shared      -L"$CUDA_HOME/lib64" -Xlinker -rpath -Xlinker "$CUDA_HOME/lib64" -Xptxas=-v tail11.cu -o tail11.so.tmp
mv tail11.so.tmp tail11.so
