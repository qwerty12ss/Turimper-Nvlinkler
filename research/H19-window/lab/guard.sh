#!/bin/bash
set -euo pipefail
umask 077
cd "$X"
test -f STOP
if [ -L engine.log ] || [ -e engine.log ];then mv engine.log "$U/boot-$(date +%H%M%S).log";fi
mv STOP "$U/last-stop"
trap 'touch STOP' EXIT
export E="$X" eng="$X"
export PYTHONFAULTHANDLER=1
ln -s "$(cat "$U/root")/engine-$(date +%H%M%S).log" engine.log
bash lab.sh -B gate.py serve.py >engine.log 2>&1
