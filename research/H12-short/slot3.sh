#!/bin/bash
set -euo pipefail
cd "$home12"
while ! grep -q '^round3 COMPLETE' "$h12/round3.log";do
  if grep -Eq 'Traceback|CalledProcessError|failed|Error: |yielding' "$h12/round3.log" || test -e "$h12/STOP" || [[ $(date +%s) -gt 1797395840 ]];then exit 2;fi
  sleep 5
done
[[ -f "$er3/STOP" ]]
one(){
    log=$1;shift
    echo "BEGIN $* $(date -Is)"
    bash micro.sh "$@" > "$log" 2>&1 || { tail -5 "$log"|cut -c1-153;echo "REVIEW $log";return 1; }
    echo "END $* $(date -Is)"
}
one policy/witness/shift/bench.log raw policy/benchs.py || true
if one hc/fixed/first.log hc/fixed/bench.py first && grep -q '[0-9]' hc/fixed/selection.json;then
   one hc/fixed/verify.log hc/fixed/bench.py verify || true
fi
if [[ -f "$home12/slot3-extra.sh" ]];then source "$home12/slot3-extra.sh";fi
echo "SLOT3 FIN $(date -Is)"
