#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
python3 -B gen4.py
nvcc="${CUDA_HOME:-/usr/local/cuda-13.0}/bin/nvcc"
for src in src4/*.cu; do
  name=$(basename "$src" .cu)
  "$nvcc" -std=c++17 -arch=sm_75 -O3 --threads 2 --shared --cudart shared -Xcompiler -fPIC -Xptxas=-v "$src" -o "src4/$name.so.tmp" > "src4/$name.log" 2>&1 || { cat "src4/$name.log";exit 1; }
  mv "src4/$name.so.tmp" "src4/$name.so"
  echo "$name"
  grep -E 'spill|Used [0-9]+ registers' "src4/$name.log"
done
sha256sum src4/*.so > src4/SHA256SUMS
