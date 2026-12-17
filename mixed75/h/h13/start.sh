#!/bin/bash
set -euo pipefail
umask 077
cd "$X"
exec 7>"$H/cardlock"
flock -n 7
test -f STOP
if [ -e engine.log ];then mv engine.log "$H/boot-$(date +%H%M%S).log";fi
mv STOP "$H/last-stop"
trap 'touch STOP' EXIT
export E="$X" eng="$X"
bash lab.sh -B gate.py serve.py >engine.log 2>&1
