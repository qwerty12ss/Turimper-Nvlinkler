#!/usr/bin/env bash
# Build inside the isolated G copy using the CUDA toolkit of the inference runtime.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d .hc-build-XXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
compiler=$(command -v nvcc)
base=$(dirname "$(dirname "$(realpath "$compiler")")")
if [[ -f "$base/lib/libcudart.so.13" ]];then
  ln -s "$base/lib/libcudart.so.13" "$tmp/libcudart.so"
fi
"$compiler" --cudart=shared -O3 -std=c++17 -arch=sm_75 -Xptxas=-v -Xcompiler -fPIC --shared -L"$tmp" hc75.cu -o "$tmp/hc75.so"
mv "$tmp/hc75.so" hc75.so
