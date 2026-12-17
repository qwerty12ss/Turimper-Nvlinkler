#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
test -f ../qwen4-35b-sm75-tp2-20261204/performance/tp2-qexact-1216/STOP
test -s data/pauses.log
grep -q 'resumed' data/pauses.log
test -s private/64-9.npz
python3 -u src/reserve.py confirm |&tee data/confirm.log
python3 src/summary.py confirm64 confirm
python3 src/planes_summary.py planes64 planes2
python3 src/read_profile.py ncu1 64 128 256 512
