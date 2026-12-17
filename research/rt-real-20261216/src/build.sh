#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
mkdir -p build data
exec 8>build/run.lock
flock -n 8
nvcc=/usr/local/cuda/bin/nvcc
inc=local/optix-dev-9.0.0/include
"$nvcc" -std=c++17 -O3 -ptx -arch=compute_75 -I"$inc" src/rays.cu -o build/rays.ptx
"$nvcc" -std=c++17 -O3 -arch=sm_75 --cudart shared -I"$inc" -Isrc src/probe.cu -lcuda -ldl -Xptxas=-v -o build/probe 2>build/compile.log || { head -36 build/compile.log; exit 1; }
