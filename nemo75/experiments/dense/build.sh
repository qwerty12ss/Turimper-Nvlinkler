#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=${TURIMPER_STATE:-$HOME/.local/state/nemo75}/prof
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC -Xptxas=-v experiments/dense/bench.cu -o "$dir/panel.tmp.so" > "$dir/panel.ptx" 2>&1 || { tail "$dir/panel.ptx"; exit 1; }
mv "$dir/panel.tmp.so" "$dir/panel.so"
