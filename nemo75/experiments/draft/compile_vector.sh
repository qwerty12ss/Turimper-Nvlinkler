#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=${TURIMPER_STATE:-$HOME/.local/state/nemo75}/prof
src=$dir/vector-test
mkdir -p "$src"/{batch,decode}
cp sm75.cu "$src"
cp batch/*.cuh "$src/batch/"
cp decode/*.cuh "$src/decode/"
python3 experiments/draft/vector.py "$src"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC -Xptxas=-v "$src/sm75.cu" -o "$dir/vector.tmp.so" > "$dir/vector.ptx" 2>&1
mv "$dir/vector.tmp.so" "$dir/vector.so"
