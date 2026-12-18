#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=${TURIMPER_STATE:-$HOME/.local/state/nemo75}/prof
python3 experiments/draft/gen_vocab.py "$dir/hint.cu"
python3 experiments/draft/history_compile.py "$dir/hint.cu"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC -I "$PWD" "$dir/hint.cu" -o "$dir/hint.tmp.so"
mv "$dir/hint.tmp.so" "$dir/hint.so"
