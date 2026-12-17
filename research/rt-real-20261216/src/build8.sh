#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
mkdir -p build data
exec 8>build/run.lock
flock -n 8
nvcc=/usr/local/cuda/bin/nvcc
inc=local/optix-dev-9.0.0/include
"$nvcc" -std=c++17 -O3 -arch=sm_75 --cudart shared -I"$inc" -Isrc src/k8.cu -lcuda -ldl -Xptxas=-v -o build/k8 2>build/compile8.log || { head -36 build/compile8.log; exit 1; }
