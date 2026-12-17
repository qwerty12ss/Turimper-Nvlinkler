#!/bin/bash
# Laboratory sources, no weights. Compile only to a new scratch directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${BUILD14:?set BUILD14 to a new absolute scratch directory}"
: "${TORCHDIR:?set TORCHDIR to the torch folder of the serving Python installation}"
: "${CUDA_HOME:?set CUDA_HOME to the CUDA 13 toolkit path}"
[[ "$BUILD14" = /* && ! -e "$BUILD14" && -d "$TORCHDIR/include" ]]
mkdir "$BUILD14"
export TMPDIR="$BUILD14" CUDA_VISIBLE_DEVICES=''
nv="$CUDA_HOME/bin/nvcc"
cp *.py "$BUILD14/"
common=( -O3 -std=c++17 -arch=sm_75 --cudart shared --shared -Xcompiler -fPIC )
for src in route14 pair16;do "$nv" "${common[@]}" "$src.cu" -o "$BUILD14/$src.so";done
for v in 10 01 11;do
    "$nv" "${common[@]}" -DOMIT14=${v:0:1} -DPACK14=${v:1:1} qsa/retry14.cu -o "$BUILD14/qsa14_$v.so"
done
for mod in pipeline12c pipeline14;do
    "$nv" --threads 2 -DTORCH_EXTENSION_NAME="$mod" -DTORCH_API_INCLUDE_EXTENSION_H \
      -isystem "$TORCHDIR/include" -isystem "$TORCHDIR/include/torch/csrc/api/include" -isystem "$CUDA_HOME/include" -isystem "${PYINCLUDE:-/usr/include/python3.12}" \
      -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
      --expt-relaxed-constexpr -gencode=arch=compute_75,code=sm_75 --compiler-options '-fPIC' -O3 -DQWEN4_SM75_GDN_COLS=1 -std=c++20 \
      -c "$mod.cu" -o "$BUILD14/$mod.o"
    c++ -shared "$BUILD14/$mod.o" -L"$TORCHDIR/lib" -lc10 -lc10_cuda -ltorch_cpu -ltorch_cuda -ltorch -ltorch_python -L"$CUDA_HOME/lib64" -lcudart -o "$BUILD14/$mod.so"
done
# Optional CUPTI profiling, only needed for links14-prefixed trace runs.
if [[ -n "${CUPTI_LIB:-}" && -n "${CUPTI_INC:-}" ]];then
    c++ -std=c++17 -O3 -shared -fPIC -I"$CUPTI_INC" -I"$CUDA_HOME/include" -L"$CUPTI_LIB" trace14.cpp -l:libcupti.so.13 -pthread -o "$BUILD14/trace14.so"
fi
sha256sum "$BUILD14"/*.so
