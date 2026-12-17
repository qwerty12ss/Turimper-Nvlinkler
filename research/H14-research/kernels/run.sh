#!/bin/bash
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$D/../../qwen4-35b-sm75-tp2-20261204/performance/tp2-H13-lab-engine-1216" && pwd)
cd "$X"
exec 7>"$D/../../H13-lab/cardlock"
flock -n 7 || { echo "H13 lab busy"; exit 1; }
test -f STOP
old="$D/last-stop-$$"
mv STOP "$old"
trap 'mv "$old" STOP' EXIT
bash lab.sh -B gate.py "$D/run.py" "$@"
