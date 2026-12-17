#!/bin/bash
set -eu
cd "$(dirname "$0")"
name=$1
nvcc -I"$E/mixed75/h/h14/src/qsa" -arch=sm_75 -std=c++20 -O3 -Xcompiler -fPIC --shared --cudart shared -Xptxas=-v "$name.cu" -o "$B/$name.so" 2>"$name.build" || { cat "$name.build"; exit 1; }
cuobjdump -sass "$B/$name.so" > "$B/$name.sass"
grep -E 'Used|spill' "$name.build"
