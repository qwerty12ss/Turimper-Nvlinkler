#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in scale11 far11 head11; do
  extra=()
  if [[ "$n" = scale11 ]];then extra+=(--ftz=false --fmad=false --prec-div=true);fi
  /usr/local/cuda-13.0/bin/nvcc -arch=sm_75 -std=c++17 -O3 -Xcompiler=-fPIC -shared --cudart shared --threads 2 -Xptxas=-v "$n.cu" -o "lib$n.so.new" "${extra[@]}"
  mv "lib$n.so.new" "lib$n.so"
done
g++ -std=c++17 -Wall -Wextra -march=native -ffp-contract=off -fno-strict-aliasing -O3 -fPIC -shared replay.cc -o replay.so.new
mv replay.so.new replay.so
python3 -B cpu_unit.py
python3 -B fit9.py

