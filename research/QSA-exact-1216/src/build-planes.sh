#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
/usr/local/cuda/bin/nvcc -arch=sm_75 --cudart shared --shared -Xcompiler -fPIC -O3 -std=c++17 -Xptxas=-v src/planes.cu -o build/planes.so 2>build/planes.log
g++ -std=c++17 -O3 -Wall -I/usr/local/cuda/include src/planes.cpp -L/usr/local/cuda/lib64 -ldl -lcudart -o build/planes
