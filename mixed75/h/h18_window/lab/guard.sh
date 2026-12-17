#!/bin/bash
set -euo pipefail
umask 077
cd "$X"
exec 7>"$H/cardlock"
flock -n 7
test -f STOP
if [ -e engine.log ];then mv engine.log "$U/boot-$(date +%H%M%S).log";fi
mv STOP "$U/last-stop"
trap 'touch STOP' EXIT
export E="$X" eng="$X"
export PYTHONFAULTHANDLER=1
ln -s "$(cat "$U/root")/engine-$(date +%H%M%S).log" engine.log
bash lab.sh -B gate.py serve.py >engine.log 2>&1
