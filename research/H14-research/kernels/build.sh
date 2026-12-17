#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TMPDIR="$PWD"
export PATH=/usr/local/cuda-13.0/bin:$PATH
source_cu="${1:?pass H12 R6 pairmix.cu}"
for v in fix32 pair16 w2addr fix32+w2addr pair16+w2addr;do
    python3 -B ../generate14.py "$source_cu" "$v" >"$v.cu"
    nvcc -std=c++17 -arch=sm_75 -O3 --threads 2 --shared --cudart shared -Xcompiler -fPIC -Xptxas=-v "$v.cu" -o "$v.so" >"$v.log" 2>&1 || { tail -18 "$v.log";exit 1; }
    echo "$v";grep -e "Used .* registers" "$v.log" |head -2 || true
done
sha256sum *.so >manifest.sha256
