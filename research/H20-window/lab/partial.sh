#!/bin/bash
# Keep the leading control and both candidates only. The trailing control
# exceeds the sampling interval on at least one device. Allow 3 inputs, keeping all coverage checks.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
for k in 256 512;do
  tag=metricsb$k
  out="data/$tag/partial"
  mkdir -p "$out"
  src="results/$tag/results.jsonl"
  test "$(wc -l < "$src")" = 4
  head -n 3 "$src" > "$out/first-three.jsonl"
  raw=$(cat "data/$tag/ram.path")
  [[ "$raw" = "$(cat root)"/hw.* ]]
  H13_FREQ=$(cat "data/$tag/frequency") OPENBLAS_NUM_THREADS=1 /opt/vllm-2080ti/venv/bin/python -B lab/counters.py "$raw/parquet" "$out/first-three.jsonl" "$out" > "$out/recovery.log" 2>&1
  grep 'decode ms' "$out/recovery.log" |grep 'usable True' || true
done
