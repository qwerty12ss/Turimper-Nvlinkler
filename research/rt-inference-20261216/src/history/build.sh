#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
mkdir -p build data
python3 src/generate.py
nvcc=/usr/local/cuda/bin/nvcc
inc=local/optix-dev-9.0.0/include
"$nvcc" -std=c++17 -O3 -ptx -arch=compute_75 -I"$inc" src/rays.cu -o build/rays.ptx
"$nvcc" -std=c++17 -O3 -arch=sm_75 --cudart shared -I"$inc" -Ibuild src/test.cu -lcuda -ldl -Xptxas=-v -o build/probe 2>data/compile.log || { head -50 data/compile.log; exit 1; }
