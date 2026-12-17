#!/bin/bash
set -euo pipefail
cd "$eng"
if test -s engine.log;then cp engine.log "$lab/run-$(date +%H%M%S).log";fi
if test -f STOP;then mv STOP "$lab/laststop";fi
date -Is
bash lab.sh gate.py serve.py >engine.log 2>&1
