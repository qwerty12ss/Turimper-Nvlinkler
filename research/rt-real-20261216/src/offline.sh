#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
py=/opt/vllm-2080ti/venv/bin/python
"$py" -u src/stats.py >data/stats.log
"$py" -u src/inputs.py >data/inputs.log
