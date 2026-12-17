#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
export PATH=/opt/vllm-2080ti/venv/lib/python3.12/site-packages/nvidia/cu13/bin:$PATH
/usr/local/cuda/bin/nvcc -arch=sm_75 -std=c++17 -Xptxas=-v -O3 -c src/load.cu -o build/load.o 2>&1 |tee data/ptxas.log
/usr/local/cuda/bin/cuobjdump -sass build/load.o >data/load.sass
grep -c HMMA data/load.sass
for n in {0..11}; do
    glslc --target-env=vulkan1.2 -O -DMODE=$n src/query3.comp -o build/$n.spv
done
g++ -std=c++17 -O3 -Wall -Wextra -Wno-missing-field-initializers src/probe3.cpp build/load.o -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -lvulkan -o build/probe
