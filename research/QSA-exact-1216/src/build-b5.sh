#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
python3 src/gen-b5.py
/usr/local/cuda/bin/nvcc -arch=sm_75 --cudart shared --shared -Xcompiler -fPIC -O3 -std=c++17 -Xptxas=-v src/b5.cu -o build/b5.so 2>build/log-b5
g++ -std=c++17 -O3 -Wextra -Wall -I/usr/local/cuda/include src/bench5.cpp -L/usr/local/cuda/lib64 -ldl -lcudart -o build/bench5
