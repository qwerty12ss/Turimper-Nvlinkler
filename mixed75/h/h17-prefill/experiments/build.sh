#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test "$(sha256sum "$Q" | cut -d' ' -f1)" = 38260297252e56ac4953f244e2b9be7233ac3b98d67f30a4328be31b211bcd8c
name=$1
{
sed '/void qsa_attn_wmma_launch(/,$d;/^#include <torch\|^#include <c10/d' "$Q"
if [[ $name == ref ]]; then
 echo '#define KERNEL qsa_sparse_paged_gqa_splitk_wmma_kernel<3,false>'
else
 cat "$B/$name.cuh"
fi
cat replay.inc
} > "$B/$name.cu"
flags=(-include cstdint -arch=sm_75 --use_fast_math -std=c++20 -O3 -Xptxas=-v -lineinfo)
nvcc "${flags[@]}" -Xcompiler -fPIC -c "$B/$name.cu" -o "$B/$name.o" 2>"$name.build" || { cat "$name.build"; exit 1; }
nvcc -arch=sm_75 "$B/$name.o" -o "$B/$name"
nvcc -arch=sm_75 --shared "$B/$name.o" -o "$B/$name.so"
cuobjdump -sass "$B/$name.so" > "$B/$name.sass"
tail -5 "$name.build"
