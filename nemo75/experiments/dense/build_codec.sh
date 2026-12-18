#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=${TURIMPER_STATE:-$HOME/.local/state/nemo75}/prof
src=$dir/codec-test
mkdir -p "$src"/{batch,decode}
cp sm75.cu "$src"
cp batch/*.cuh "$src/batch/"
cp decode/*.cuh experiments/dense/{coded,layout}.cuh "$src/decode/"
python3 experiments/dense/generate.py "$src"
nvcc=${CUDA_HOME:-/usr/local/cuda}/bin/nvcc
"$nvcc" -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC experiments/dense/storage.cu -o "$dir/storage.tmp.so"
mv "$dir/storage.tmp.so" "$dir/storage.so"
"$nvcc" -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC -Xptxas=-v "$src/sm75.cu" -o "$dir/codec.tmp.so" > "$dir/codec.ptx" 2>&1 || { tail "$dir/codec.ptx"; exit 1; }
mv "$dir/codec.tmp.so" "$dir/codec.so"
