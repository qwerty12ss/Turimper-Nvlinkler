#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
mkdir -p build data
python3 src/generate.py; python3 src/profile.py
nvcc=/usr/local/cuda/bin/nvcc
inc=local/optix-dev-9.0.0/include
cpdir=$PWD/local/cupti/usr/local/cuda-13.0/targets/x86_64-linux
"$nvcc" -std=c++17 -O3 -ptx -arch=compute_75 -I"$inc" src/profile-rays.cu -o build/rays.ptx
"$nvcc" -std=c++17 -O3 -arch=sm_75 --cudart shared -I"$inc" -Ibuild -I"$cpdir/include" -L"$cpdir/lib" -Xlinker "-rpath=$cpdir/lib" src/profile.cu -lcuda -lcupti -ldl -Xptxas=-v -o build/probe 2>data/compile-profile.log || { head -32 data/compile-profile.log; exit 1; }
