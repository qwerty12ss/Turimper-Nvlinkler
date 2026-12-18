#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
dir=${TURIMPER_STATE:-$HOME/.local/state/nemo75}
for name in "$@"; do
    "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC -Xptxas=-v "$name.cu" -o "$dir/$name.so.tmp"
    mv "$dir/$name.so.tmp" "$dir/$name.so"
done
