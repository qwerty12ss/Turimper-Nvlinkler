#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
dir=${TURIMPER_STATE:-$HOME/.local/state/nemo75}
mkdir -p "$dir"
if ! (( $# )); then set -- experts mix mqa rank score parallel gather stable fixed_norm storage; fi
for src in "$@"; do
  dst=$src
  if [[ "$src" == experts ]]; then dst=group75; fi
  libs=()
  if [[ "$src" == stable ]]; then libs+=(-lcublasLt); fi
  "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC -Xptxas=-v "$src.cu" "${libs[@]}" -o "$dir/$dst.so.tmp"
  mv "$dir/$dst.so.tmp" "$dir/$dst.so"
done
