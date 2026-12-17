#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export L="$PWD/../H15-audit" h="$PWD/../../qwen4-fp8-sm75-tp2/mixed75/h"
export OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
PY=/opt/vllm-2080ti/venv/bin/python
test "$(find "$(cat root)" -name valid |wc -l)" = 6
for f in targets attribution correlation tree routes predictor funnel;do
   "$PY" -B "$f.py" > "$f.log"
done
"$PY" -B frontier.py
"$PY" -B verify.py > verify.log
