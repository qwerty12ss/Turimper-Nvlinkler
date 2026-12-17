#!/bin/bash
set -euo pipefail
cd "$home12"
while ! grep -q '^round5 COMPLETE' "$h12/round5.log";do
  if grep -Eq 'Traceback|CalledProcessError|failed|Error: |yielding' "$h12/round5.log" || test -e "$h12/STOP" || [[ $(date +%s) -gt 1797395840 ]];then exit 2;fi
  sleep 5
done
[[ -f "$er5/STOP" ]]
one(){
    log=$1;shift
    echo "BEGIN $* $(date -Is)"
    bash micro.sh "$@" > "$log" 2>&1 || { tail -5 "$log"|cut -c1-153;echo "REVIEW $log";return 1; }
    echo "END $* $(date -Is)"
}
if one "$h12/words.log" raw kernels/stage5.py words;then 
   one "$h12/stripes.log" raw kernels/stage5.py stripes || true
fi
one draftmath/lens15/bench.log raw draftmath/lens15/benchlens.py || true
if [[ -f "$home12/slot5-extra.sh" ]];then source "$home12/slot5-extra.sh";fi
echo "SLOT5 FIN $(date -Is)"
