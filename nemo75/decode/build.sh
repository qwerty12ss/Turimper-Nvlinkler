#!/bin/bash
set -eu
cd "$(dirname "$0")"
dir=${TURIMPER_STATE:-$HOME/.local/state/nemo75}
mkdir -p "$dir"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC -Xptxas=-v draft.cu -o "$dir/draft.so.tmp"
mv "$dir/draft.so.tmp" "$dir/draft.so"
