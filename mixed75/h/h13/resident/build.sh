#!/bin/bash
set -eu
cd "$(dirname "$0")"
"${NVCC:-/usr/local/cuda/bin/nvcc}" -O3 -std=c++17 -arch=sm_75 --cudart shared --shared -Xcompiler -fPIC resident13.cu -o libresident13.so
