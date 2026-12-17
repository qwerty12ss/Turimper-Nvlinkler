#!/bin/bash
set -euo pipefail
cd "$home12"
while ! grep -q '^round4 COMPLETE' "$h12/round4.log";do
  if grep -Eq 'Traceback|CalledProcessError|failed|Error: |yielding' "$h12/round4.log" || test -e "$h12/STOP" || [[ $(date +%s) -gt 1797395840 ]];then exit 2;fi
  sleep 5
done
[[ -f "$er4/STOP" ]]
one(){
    log=$1;shift
    echo "BEGIN $* $(date -Is)"
    bash micro.sh "$@" > "$log" 2>&1 || { tail -5 "$log"|cut -c1-153;echo "REVIEW $log";return 1; }
    echo "END $* $(date -Is)"
}
one draftmath/ctx14/bench.log raw draftmath/ctx14/benchctx.py || true
one "$h12/pairmix.log" raw kernels/stage4.py pairmix || true
one "$h12/stride13.log" raw kernels/stage4.py stride13 || true
if [[ -f "$home12/slot4-extra.sh" ]];then source "$home12/slot4-extra.sh";fi
echo "SLOT4 FIN $(date -Is)"
