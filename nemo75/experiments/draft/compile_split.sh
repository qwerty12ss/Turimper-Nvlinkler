#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
dir=${TURIMPER_STATE:-$HOME/.local/state/nemo75}/prof
python3 experiments/draft/splitgen.py
/usr/local/cuda/bin/nvcc -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC experiments/draft/tmp_split.cu -o "$dir/split_draft.so"
rm experiments/draft/tmp_split.cu
