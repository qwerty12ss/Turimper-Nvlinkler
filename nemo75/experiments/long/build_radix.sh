#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
dir=${TURIMPER_STATE:-$HOME/.local/state/nemo75}
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC -Xptxas=-v radix.cu -o "$dir/radix.so.tmp"
mv "$dir/radix.so.tmp" "$dir/radix.so"
