#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
export ROOT11=$(cd ../../.. && pwd)
export PERF11=$ROOT11/reports/qwen4-35b-sm75-tp2-20261204/performance
export BASE11=$ROOT11/local-model-router/qwen4-mixed75-h10-apc
export HOME11=$PWD
ids11="${CUDA_VISIBLE_DEVICES:-3,4}"
source "$PERF11/kld-fp8-tp2-20261211/env.sh"
export CUDA_VISIBLE_DEVICES="$ids11"
export LD_LIBRARY_PATH="$base/driver/580.178.04:$LD_LIBRARY_PATH:$stock/nvidia/cusparselt/lib:$stock/nvidia/nvshmem/lib"
export PYTHONPATH="$BASE11/.build/site:$BASE11/rev2:$BASE11:$PYTHONPATH"
export TMPDIR=/dev/shm/tp2h11compute
export TORCH_EXTENSIONS_DIR="$TMPDIR/extensions" XDG_CACHE_HOME="$TMPDIR/cache" TRITON_CACHE_DIR="$TMPDIR/triton" VLLM_CACHE_ROOT="$TMPDIR/vllm" CUDA_CACHE_PATH="$TMPDIR/cuda-cache" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" FLASHINFER_WORKSPACE_BASE="$TMPDIR/flashinfer"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
export CCACHE_DISABLE=1 MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=7.5 VLLM_QWEN4_SM75_GDN_WARPS=2 VLLM_SM75_PREFER_HUMMING=1 VLLM_QWEN4_SM75_TUNING=1 VLLM_NO_USAGE_STATS=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
set -u
export HUMMING_CACHE_DIR="$TMPDIR/humming"
