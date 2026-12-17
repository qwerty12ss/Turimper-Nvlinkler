#!/bin/bash
# Offline only. No device discovery or server start.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1
py=/opt/vllm-2080ti/venv/bin/python
for f in research summarize lab/profile lab/groups lab/results lab/recheck; do
    "$py" -B "$f.py"
done
