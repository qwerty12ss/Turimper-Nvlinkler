#!/bin/bash
set -euo pipefail
cd "$W"
[[ $(df -B1 --output=avail /dev/shm|tail -1) -gt 6000000000 ]]
export H22_BITS=7 H22_PERIOD=0 H22_SCOPE=single H22_SAMPLE=1
bash client.sh replay19 real1 trace WSP_11 >runs/shadow.log 2>&1
if grep -E 'KL_DIFF|OUTPUT_DIFF|APC_DIFF' runs/shadow.log;then exit 2;fi
touch lab/trace_ready
