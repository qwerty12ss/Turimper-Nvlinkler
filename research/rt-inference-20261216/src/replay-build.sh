#!/bin/bash
# Build only. Does not select a GPU or touch the stress job.
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p build
exec 8>build/run.lock
flock -n 8
python3 src/generate.py
inc=local/optix-dev-9.0.0/include
extra=()
case "${1:-}" in
  a|b)
    cp "src/shared-$1.h" build/shared.h
    cp "src/rays-$1.cu" build/rays.cu
    cp "src/test-$1.cu" build/test.cu ;;
  prof)
    cp src/profile-shared.h build/shared.h
    cp src/profile-rays.cu build/rays.cu
    cp src/profile.cu build/test.cu
    cp src/profile.h build/profile.h
    cpdir=$PWD/local/cupti/usr/local/cuda-13.0/targets/x86_64-linux
    extra=(-I"$cpdir/include" -L"$cpdir/lib" -Xlinker "-rpath=$cpdir/lib" -lcupti) ;;
  *) echo 'Select a, b or prof'; exit 1 ;;
esac
nvcc=/usr/local/cuda/bin/nvcc
"$nvcc" -std=c++17 -O3 -ptx -arch=compute_75 -I"$inc" build/rays.cu -o build/rays.ptx
"$nvcc" -std=c++17 -O3 -arch=sm_75 --cudart shared -I"$inc" -Ibuild build/test.cu -lcuda -ldl "${extra[@]}" -Xptxas=-v -o build/probe 2>build/compile.log || { head -32 build/compile.log; exit 1; }
