#!/bin/bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
inc=${1:?pass mixed75/h/h14/src/qsa}
out=${2:?pass new build directory}
mkdir "$out"
export TMPDIR="$out"
for name in scan index; do
    "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -arch=sm_75 -std=c++20 -O3 -Xcompiler -fPIC --shared --cudart shared -Xptxas=-v -I"$inc" "$here/$name.cu" -o "$out/pp17_$name.so"
done
