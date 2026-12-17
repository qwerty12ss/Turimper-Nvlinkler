#!/bin/bash
source "$(dirname "$0")"/runtime.sh
case "$1" in
  6|7|10|12) test "$CUDA_VISIBLE_DEVICES" = 3,4 || { echo "Expected CUDA_VISIBLE_DEVICES=3,4" >&2; exit 2; };;
  *) exit 2;;
esac
test -e "bench$1.py"
if [[ -d "results$1" ]]; then mv "results$1" "previous-$1-$(date +%Y%m%d-%H%M%S)-$$"; fi
mkdir -p "results$1"
python -Bu "bench$1.py" 2>&1 | tee "results$1/run.log"
if [[ "$1" == 10 && -f "$PERF11/tp2-H11-tests-engine-1216/resident.py" ]]; then
 python -Bu audit10_gpu.py 2>&1 | tee "results10/static-alias.log"
fi
sha256sum core.py "bench$1.py" runtime.sh > "results$1/pass.sha256"
case "$1" in
 7) sha256sum top7.py select7_*.so >> "results$1/pass.sha256";;
 12) sha256sum pipeline12.so pipeline12b.so >> "results$1/pass.sha256";;
esac
