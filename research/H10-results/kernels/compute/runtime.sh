#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
p=$(cd ../.. && pwd)
gpu_ids=${CUDA_VISIBLE_DEVICES:-3,4}
source "$p/kld-fp8-tp2-20261211/env.sh"
export CUDA_VISIBLE_DEVICES="$gpu_ids"
export LD_LIBRARY_PATH="$base/driver/580.178.04:$LD_LIBRARY_PATH"
export PYTHONPATH="$p/tp2-H9-final-1215/.build/site:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
set -u
