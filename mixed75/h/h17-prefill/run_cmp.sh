#!/bin/bash
# New output directory only. Never write into the source lab.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
export X=${1:?pass stopped H15 path}
out=${2:?pass new output directory}
export CUDA_VISIBLE_DEVICES=${3:?pass CMP GPU UUID}
h=${4:-$(dirname "$here")}
test "$(nvidia-smi --query-gpu=name -i "$CUDA_VISIBLE_DEVICES" --format=csv,noheader)" = 'NVIDIA CMP 50HX'
test -f "$X/STOP"
test ! -e "$out"
mkdir -m 700 "$out"
out=$(cd "$out" && pwd -P)
export B="$out" TMPDIR="$out" CUDA_CACHE_PATH="$out/cache"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PATH=${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
export E=$(cd "$h/../.." && pwd -P)
V=${V:-/opt/vllm-2080ti/venv}
cd "$out"
python3 -B "$here/prepare.py" "$X" "$B/candidate" --h-root "$h" >candidate.build 2>&1
"$V/bin/python" -B "$here/final_test.py" >final.log 2>&1
"$V/bin/python" -B "$here/combined.py" >combined.log 2>&1
"$V/bin/python" -B "$here/stress.py" >stress.log 2>&1
"$V/bin/python" -B "$here/stages.py" >stages.log 2>&1
tail -1 final.log
tail -4 combined.log
tail -1 stress.log
tail -3 stages.log
