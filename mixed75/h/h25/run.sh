#!/bin/bash
set -euo pipefail
umask 077
cd "$Y"
test "${Y##*/}" = tp2-H25-1217
test -f STOP
exec 7>"$H/cardlock"
echo "queued $(date)"
flock 7
echo "acquired $(date)"
test -f STOP
test ! -f "$F/cancel"
bash "$F/init.sh"
if [[ -f engine.log ]];then mv engine.log "$F/lab/boot-$(date +%H%M%S).log";fi
trap 'touch STOP; rm -f state/key state/h14-signing-key; echo "released $(date)"' EXIT
rm STOP
export E="$Y" eng="$Y"
bash lab.sh -B gate.py serve.py >engine.log 2>&1
