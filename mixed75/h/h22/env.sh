set -eu
umask 077
export W=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export BASE=$(cd "$W/../.." && pwd)
export h=$BASE/qwen4-fp8-sm75-tp2/mixed75/h
export F=$W X18=$W H=$BASE/reports/H13-lab T=$BASE/reports/H17-draft L=$BASE/reports/H15-audit
export PY=/opt/vllm-2080ti/venv/bin/python NV=/usr/local/cuda-13.0
export S=$BASE/reports/colorful-24h-20261216
export E=$BASE/reports/qwen4-35b-sm75-tp2-20261204/performance/tp2-H22-d2-1217
export Y=$E Z=$E eng=$E
export STOP_TIME=$(date -d '2026-12-17 06:07:42 +0300' +%s) LIMIT_TIME=$(date -d '2026-12-17 10:00:00 +0300' +%s)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
