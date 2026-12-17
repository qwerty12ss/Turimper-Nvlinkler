#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TMPDIR=/dev/shm
python3 -B gen_packed.py
nvcc=/usr/local/cuda-13.0/bin/nvcc
for tag in words_p stripes_p; do
    "$nvcc" -std=c++17 -arch=sm_75 -O3 --threads 2 --shared --cudart shared -Xcompiler -fPIC -Xptxas=-v "$tag.cu" -o "$tag.so.tmp" >"$tag-compile.log" 2>&1 || { tail -14 "$tag-compile.log";exit 1; }
    mv "$tag.so.tmp" "$tag.so"
    if grep -Eq '[1-9][0-9]* bytes spill' "$tag-compile.log"; then grep -B2 -E '[1-9][0-9]* bytes spill' "$tag-compile.log" |head -15; exit 1; fi
    sha256sum "$tag.so"
done
