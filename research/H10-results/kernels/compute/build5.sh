#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
nvcc="${CUDA_HOME:-/usr/local/cuda-13.0}/bin/nvcc"
"$nvcc" -std=c++17 -arch=sm_75 -O3 --threads 2 --shared --cudart shared -Xcompiler -fPIC -Xptxas=-v dense5.cu -lcublasLt -o dense5.so.new
mv dense5.so.new dense5.so
sha256sum dense5.so > dense5.sha256
