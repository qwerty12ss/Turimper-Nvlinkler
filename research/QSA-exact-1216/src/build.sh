#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p build
exec 8>build/compile.lock
flock -n 8
/usr/local/cuda/bin/nvcc -arch=sm_75 --cudart shared --shared -Xcompiler -fPIC -O3 -std=c++17 -Xptxas=-v src/select.cu -o build/exact.so 2>build/log || { head -30 build/log;exit 1; }
g++ -std=c++17 -O3 -Wextra -Wall -I/usr/local/cuda/include src/bench.cpp -L/usr/local/cuda/lib64 -ldl -lcudart -o build/bench
