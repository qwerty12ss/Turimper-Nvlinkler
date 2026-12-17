#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export QSA_BASE=$(realpath ../../../../../qwen4-fp8-sm75-tp2)
export CUDA_HOME=/usr/local/cuda-13.0
mkdir -p tmp
export TMPDIR="$PWD/tmp"
export CUDA_VISIBLE_DEVICES=
python3 prepare.py
"$CUDA_HOME/bin/nvcc" --threads 2 -arch=sm_75 -std=c++17 -O3 -Xptxas=-v -Xcompiler -fPIC --shared --cudart=shared \
     -L"$CUDA_HOME/lib64" -Xlinker -rpath -Xlinker "$CUDA_HOME/lib64" qsa10.cu -o libqsa10.so
