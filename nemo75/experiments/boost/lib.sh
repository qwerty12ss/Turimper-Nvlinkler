#!/bin/bash
set -eu
cd "$(dirname "$0")"
d="${TURIMPER_STATE:-$HOME/.local/state/nemo75}/sprint"
/usr/local/cuda/bin/nvcc -arch=sm_75 -std=c++17 -O3 -Xptxas=-v --shared -Xcompiler=-fPIC "$1.cu" -o "$d/$1.tmp" >"$d/$1.log" 2>&1 || { head -30 "$d/$1.log";exit 1; }
mv "$d/$1.tmp" "$d/$1.so"
