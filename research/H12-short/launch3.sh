#!/bin/bash
set -euo pipefail
while ! grep -q '^CONTROL FINISHED' "$h12/control.log";do
  if grep -qE 'Error: |failed|Traceback' "$h12/control.log" || test -e "$h12/STOP" || [[ $(date +%s) -gt 1797384200 ]];then exit 2;fi
  sleep 3
done
date -Is
bash micro.sh raw kernels/stage3.py narrow > "$h12/narrow.log" 2>&1 || tail -5 "$h12/narrow.log"
if [[ -f "$home12/extra3.sh" ]];then source "$home12/extra3.sh";fi
exec bash drive.sh round3 r3.sh
