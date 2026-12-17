#!/bin/bash
source "$(dirname "$0")"/runtime.sh
export CUDA_VISIBLE_DEVICES=''
python -B gen12c.py
torchdir=$site/torch
nvcc --threads 2 -DTORCH_EXTENSION_NAME=pipeline12c -DTORCH_API_INCLUDE_EXTENSION_H \
 -isystem "$torchdir/include" -isystem "$torchdir/include/torch/csrc/api/include" -isystem "$CUDA_HOME/include" -isystem /usr/include/python3.12 \
 -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
 --expt-relaxed-constexpr -gencode=arch=compute_75,code=sm_75 --compiler-options '-fPIC' -O3 -DQWEN4_SM75_GDN_COLS=1 -Xptxas=-v -std=c++20 \
 -c pipeline12c.cu -o "$TMPDIR/pipeline12c.cuda.o"
c++ -shared "$TMPDIR/pipeline12c.cuda.o" -L"$torchdir/lib" -lc10 -lc10_cuda -ltorch_cpu -ltorch_cuda -ltorch -ltorch_python -L"$CUDA_HOME/lib64" -lcudart -o pipeline12c.so.next
mv pipeline12c.so.next pipeline12c.so
sha256sum pipeline12c.cu pipeline12c.so
