#!/bin/bash
# Launch only the isolated H25 benchmark, preserving previous result directories.
set -euo pipefail
umask 077
export F="$(cd "$(dirname "$0")" && pwd)"
export P="$(realpath "$F/../qwen4-35b-sm75-tp2-20261204/performance")"
export Y="$P/tp2-H25-1217" H="$(realpath "$F/../H13-lab")" L="$(realpath "$F/../H15-audit")"
export p="$P"
test ! -e "$F/results" || { echo "Existing results in $F. Use a fresh copy of the benchmark folder next to it."; exit 1; }
mkdir -p "$F"/{data,lab}
exec 6>"$P/.h25-benchmark.lock"
flock -n 6
if [[ ! -d "$Y" ]]; then python3 "$F/build.py"; fi
test -e "$Y/STOP"
raw=$(mktemp -d /dev/shm/tp225.XXXXXXXX)
printf '%s\n' "$raw" | tee "$F/trace-path" > "$Y/trace14dir"
echo "$Y/.build" > "$Y/runtime"
python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",18825))'
bash "$F/run.sh" >"$F/start.log" 2>&1 &
pid=$!
trap 'if kill -0 "$pid" 2>/dev/null; then touch "$Y/STOP"; wait "$pid" || true; fi' EXIT
while [[ -e "$Y/STOP" ]]; do kill -0 "$pid"; sleep 1; done
bash "$F/bench.sh" | tee "$F/six.log"
touch "$Y/STOP"
wait "$pid" || true
trap - EXIT
python3 "$F/quality.py"
python3 "$F/analyze.py"
