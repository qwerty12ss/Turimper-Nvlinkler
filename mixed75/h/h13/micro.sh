#!/bin/bash
set -euo pipefail
umask 077
cd "$X"
while [ ! -e "$H/long.ok" ];do
  test ! -f STOP
  sleep 2
done
test -e "$H/results/time512/done"
test ! -e "$X/.apc13-current"
touch STOP
( exec 7>"$H/cardlock";flock -w 150 7 )
date
bash "$H/kernels/run.sh" --rounds 31
touch "$H/micro.ok"
date
