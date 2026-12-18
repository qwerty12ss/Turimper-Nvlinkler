#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=${TURIMPER_STATE:-$HOME/.local/state/nemo75}/prof
src=$dir/peer-test
mkdir -p "$src"/{batch,decode}
cp sm75.cu "$src"
cp batch/*.cuh "$src/batch/"
cp decode/*.cuh "$src/decode/"
python3 experiments/long/gen_peer.py "$src"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC -Xptxas=-v "$src/sm75.cu" -o "$dir/peerscore.tmp.so" > "$dir/peerscore.ptx" 2>&1
mv "$dir/peerscore.tmp.so" "$dir/peerscore.so"
