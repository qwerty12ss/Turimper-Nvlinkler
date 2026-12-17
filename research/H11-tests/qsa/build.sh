#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=
export CUDA_HOME=/usr/local/cuda-13.0
export TMPDIR=$(mktemp -d /dev/shm/qsa11-build.XXXXXXXX)
trap 'rm -rf -- "$TMPDIR"' EXIT
python3 -B make_retry.py
"$CUDA_HOME/bin/nvcc" --threads 2 -arch=sm_75 -std=c++17 -O3 -Xptxas=-v -Xcompiler -fPIC --shared --cudart=shared      -L"$CUDA_HOME/lib64" -Xlinker -rpath -Xlinker "$CUDA_HOME/lib64" retry11.cu -o libqsa11.so.new
mv libqsa11.so.new libqsa11.so
sha256sum libqsa11.so
bash audit-build.sh
bash tail-build.sh
