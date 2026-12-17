#!/bin/bash
source "$(dirname "$0")/../env.sh"
cd "$W/v2"
export PATH="$NV/bin:/opt/vllm-2080ti/venv/lib/python3.12/site-packages/triton/backends/nvidia/bin:$PATH"
"$NV/bin/nvcc" -Xcompiler -fPIC -O3 --shared --cudart=shared -std=c++17 -arch=sm_75 -Xptxas=-v src/h22.cu -o lab/h22.so
"$NV/bin/cuobjdump" --dump-sass lab/h22.so >lab/h22.sass
