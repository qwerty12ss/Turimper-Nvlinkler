#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=${TURIMPER_STATE:-$HOME/.local/state/nemo75}/prof
python3 experiments/draft/gen_vocab.py "$dir/variant.cu"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC -I "$PWD" "$dir/variant.cu" -o "$dir/variant.tmp.so"
mv "$dir/variant.tmp.so" "$dir/variant.so"
