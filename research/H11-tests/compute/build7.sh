#!/bin/bash
source "$(dirname "$0")"/runtime.sh
export CUDA_VISIBLE_DEVICES=''
for v in exact fast;do
 args=()
 if [ "$v" = fast ];then args=(--use_fast_math);fi
 nvcc -std=c++17 -arch=sm_75 -O3 --threads 2 --shared --cudart shared -Xcompiler -fPIC -Xptxas=-v "${args[@]}" select7.cu -o "select7_$v.so.next"
 mv "select7_$v.so.next" "select7_$v.so"
done
sha256sum select7*so
