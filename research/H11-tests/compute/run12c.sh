#!/bin/bash
source "$(dirname "$0")"/runtime.sh
test "$CUDA_VISIBLE_DEVICES" = 3,4
test -e pipeline12c.so
if [[ -d results12c ]];then mv results12c "previous-12c-$(date +%Y%m%d-%H%M%S)-$$";fi
mkdir results12c
python -Bu bench12c.py 2>&1 | tee results12c/run.log
sha256sum core.py bench12c.py runtime.sh pipeline12b.so pipeline12c.so >results12c/pass.sha256
