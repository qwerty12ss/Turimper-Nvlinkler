#!/bin/bash
set -euo pipefail
cd "$home12"
while ! grep -q '^round9 COMPLETE' "$h12/round9.log";do
 if grep -Eq 'Error: |failed|Traceback' "$h12/round9.log" || test -e "$h12/STOP" || [[ $(date +%s) -gt 1797392000 ]];then exit 2;fi
 sleep 3
done
[[ -e "$er9/STOP" && -e "$er6/STOP" && ! -e "$h12/STOP" ]]
echo "BEGIN FC17 $(date -Is)"
bash micro.sh raw draftmath/fc17/benchfc17.py > draftmath/fc17/bench.log 2>&1 || { tail -5 draftmath/fc17/bench.log|cut -c1-143;echo 'REVIEW FC17';}
echo "END FC17 $(date -Is)"
if [[ -f "$eng/STOP" && -f "$er6/STOP" && ! -e "$h12/STOP" ]];then
 bash drive.sh round6 r6.sh > "$h12/round6.log" 2>&1
fi
