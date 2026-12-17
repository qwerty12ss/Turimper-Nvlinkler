#!/bin/bash
set -eu
cd "$eng"
touch STOP
for i in {1..90};do
 if nvidia-smi --query-gpu=memory.used -i 3,4 --format=csv,noheader,nounits|awk '{if($1>=1200)bad=1}END {exit bad||NR!=2}';then
     sleep 3
     date -Is
     exit 0
 fi
 sleep 1
done
exit 1
