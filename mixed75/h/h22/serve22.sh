#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
task=$1
cd "$E"
test "${E##*/}" = tp2-H22-d2-1217
test -f STOP
test ! -f "$W/cancel"
# The supervisor owns this independent engine only. STOP reaches gate.py even if the client hangs.
if [[ -f engine.log ]];then mv engine.log "$W/lab/boot-$(date +%H%M%S).log";fi
cleanup(){
  local rv=$?
  trap - EXIT INT TERM
  set +e
  touch "$E/STOP"
  if [[ -n ${watchdog:-} ]];then kill "$watchdog" 2>/dev/null;wait "$watchdog" 2>/dev/null;fi
  if [[ -n ${serverpid:-} ]];then wait "$serverpid";fi
  for key in state/h14-signing-key state/key;do if test -f "$E/$key";then unlink "$E/$key";fi;done
  echo "terminated $task $(date -Is) code $rv"
  exit "$rv"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
bash "$W/init.sh"
unlink STOP
now=$(date +%s)
end=$((STOP_TIME-80))
if [ -e "$W/last-phase" ];then end=$((LIMIT_TIME-120));fi
test "$end" -gt "$now"
(
  trap 'exit 0' TERM INT
  while [[ ! -e "$W/cancel" && ! -e STOP ]] && (( $(date +%s) < end ));do sleep 4;done
  touch STOP
) 8<&- 9<&- &
watchdog=$!
bash lab.sh -B gate.py serve.py >engine.log 2>&1 &
serverpid=$!
until grep -aq 'Application startup complete.' engine.log && test ! -f STOP;do
    kill -0 "$serverpid" 2>/dev/null || { tail -18 engine.log;exit 3; }
    test ! -f STOP
    if (( $(date +%s)-now > 2200 ));then exit 5;fi
    sleep 3
done
echo "ready $(date -Is)"
cd "$W"
timeout --signal=TERM --kill-after=20 "$((end-$(date +%s)))" bash "$W/$task.sh"
