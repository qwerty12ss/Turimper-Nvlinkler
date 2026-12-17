#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
nvcc_bin="/usr/local/cuda-13.0/bin/nvcc"
"$nvcc_bin" -std=c++17 -arch=sm_75 -O3 --shared -Xcompiler -fPIC --cudart shared -Xptxas=-v h10_head.cu -o head10.so.new
mv head10.so.new head10.so
