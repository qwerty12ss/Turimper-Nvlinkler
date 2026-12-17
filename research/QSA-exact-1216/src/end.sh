#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
py=/opt/vllm-2080ti/venv/bin/python
export OPENBLAS_NUM_THREADS=2
test "$(grep -c '^all checks passed ' data/server-b.log)" = 5
TAG=b "$py" -B src/trace.py 512
"$py" -B src/clock_stats.py 64 128 512
"$py" -B src/validate.py all
"$py" -B src/final_report.py
python3 -B src/routing.py
python3 -B src/package.py
sha256sum --quiet -c CHECKSUMS.sha256
