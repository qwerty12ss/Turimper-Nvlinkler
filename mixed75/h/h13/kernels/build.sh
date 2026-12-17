#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
export PATH=/usr/local/cuda-13.0/bin:/opt/vllm-2080ti/venv/lib/python3.12/site-packages/nvidia/cu13/bin:$PATH
python3 -B generate.py
for item in qsa13:qsa/qsa12 bounded:reg64/h12_pairmix; do
    src="${item%%:*}"
    dst="${item#*:}"
    nvcc -std=c++17 -arch=sm_75 -O3 --threads 2 --shared --cudart shared -Xcompiler -fPIC -Xptxas=-v "$src.cu" -o "$dst.so.tmp" > "$src.log" 2>&1 || { tail -22 "$src.log"; exit 1; }
    mv "$dst.so.tmp" "$dst.so"
done
sed "s/_NEW_HASH_/$(sha256sum reg64/h12_pairmix.so | cut -d' ' -f1)/g" mixwrap.in > reg64/mixwrap.py
sha256sum qsa/*.{py,so} reg64/*.{py,so} > manifest.sha256
python3 -B verify.py
