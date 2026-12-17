#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
cuda=${CUDA_HOME:-/usr/local/cuda-13.0}
"$cuda/bin/nvcc" -std=c++17 -arch=sm_75 --cudart shared -O3 -Xcompiler -fPIC --shared -Xptxas=-v -lineinfo scale15.cu -o libscale15.so
