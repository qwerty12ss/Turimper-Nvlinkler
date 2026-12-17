#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TMPDIR=/dev/shm
python3 -B "gen_$1.py" > "$1-compile.log"
nvcc=/usr/local/cuda-13.0/bin/nvcc
"$nvcc" -std=c++17 -arch=sm_75 -O3 --threads 2 --shared --cudart shared -Xcompiler -fPIC -Xptxas=-v "$1.cu" -o "$1.so.tmp" >> "$1-compile.log" 2>&1 || { tail -32 "$1-compile.log";exit 1; }
mv "$1.so.tmp" "$1.so"
grep -E 'spill|Used [0-9]+ registers' "$1-compile.log"|sed -n "1,42p"
sha256sum "$1.so"
