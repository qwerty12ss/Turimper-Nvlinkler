#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TMPDIR=/dev/shm
python3 -B gen_words.py >words-compile.log
nvcc=/usr/local/cuda-13.0/bin/nvcc
"$nvcc" -std=c++17 -arch=sm_75 -O3 --threads 2 --shared --cudart shared -Xcompiler -fPIC -Xptxas=-v words.cu -o words.so.tmp >>words-compile.log 2>&1 || { tail -14 words-compile.log; exit 1; }
mv words.so.tmp words.so
grep -E 'spill|Used [0-9]+ registers' words-compile.log|tail -10
sha256sum words.so
