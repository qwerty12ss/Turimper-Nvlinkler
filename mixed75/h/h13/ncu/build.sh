#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
p=$(realpath ../../qwen4-35b-sm75-tp2-20261204/performance)
r="$p/tp2-H12-round6-engine-1216"
q=$(realpath "$p/tp2-ncu-5-1214/control")
PYTHONPATH=../kernels /opt/vllm-2080ti/venv/bin/python -B - <<'PY'
from routes import *
from generate import verify
verify()
for k,tag in tags.items():
 for r in (0,1):
  d,(plan,cnt,mp)=next(routes(k,r))
  assert np.array_equal(mp,np.fromfile(sample(k,r)/'3',dtype='i4'))
  plan.tofile(f'route-{tag}-{r}.plan')
  cnt.tofile(f'route-{tag}-{r}.cnt')
  print(d,r)
PY
cuda=/usr/local/cuda-13.0
g++ -std=c++17 -O2 -I"$cuda/include" -L"$cuda/lib64" -Wl,--disable-new-dtags,-rpath,"$cuda/lib64:/run/nvidia-compute-compat" -DHERE="\"$PWD\"" -DR6="\"$r\"" -DSAMPLES="\"$q\"" replay.cpp -lcudart -ldl -o replay
sha256sum replay route-* ../kernels/reg64/h12_pairmix.so "$r/h12_pairmix.so" > manifest.sha256
