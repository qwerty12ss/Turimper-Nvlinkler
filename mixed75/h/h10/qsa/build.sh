#!/usr/bin/env bash
# Build only offline device code. Pass an output directory or use ./build.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
out=$(realpath -m "${1:-"$here/build"}")
mkdir -p "$out"
cd "$here"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export CUDA_VISIBLE_DEVICES=
export TMPDIR="$out"
sha256sum --check sources.sha256
nvcc="$CUDA_HOME/bin/nvcc"
"$nvcc" --list-gpu-code | grep -Fx sm_75
"$nvcc" --threads 2 -arch=sm_75 -std=c++17 -O3 -Xptxas=-v -Xcompiler -fPIC \
   --shared --cudart=shared -L"$CUDA_HOME/lib64" -Xlinker -rpath -Xlinker "$CUDA_HOME/lib64" \
   p7.cu -o "$out/libp7.so.tmp"
mv "$out/libp7.so.tmp" "$out/libp7.so"
(cd "$out" && sha256sum libp7.so >libp7.so.sha256)
echo "Built $out/libp7.so"
