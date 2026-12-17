#!/bin/bash
set -euo pipefail
while ! grep -q '^SLOT5 FIN' "$h12/slot5.log";do
  if grep -Eq 'Traceback|CalledProcessError|failed|Error: |yielding' "$h12/round5.log" || test -e "$h12/STOP" || [[ $(date +%s) -gt 1797392460 ]];then exit 2;fi
  sleep 4
done
[[ -e "$er5/STOP" && -e "$er9/STOP" && ! -e "$h12/STOP" ]]
bash drive.sh round9 h10-short.sh >"$h12/round9.log" 2>&1
