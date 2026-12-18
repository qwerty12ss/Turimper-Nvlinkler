#!/bin/bash
set -eu
d="${TURIMPER_STATE:-$HOME/.local/state/nemo75}/sprint"
cd "$d/next"
name=${1:-next}
/usr/local/cuda/bin/nvcc -arch=sm_75 -std=c++17 -O3 --shared -Xcompiler=-fPIC -Xptxas=-v sm75.cu -o "../$name.so.tmp" >"../$name.log" 2>&1 || { head -30 "../$name.log";exit 1; }
mv "../$name.so.tmp" "../$name.so"
