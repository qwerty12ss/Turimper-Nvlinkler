#!/bin/bash
set -euo pipefail
umask 077
cd "$Z"
test "${Z##*/}" = tp2-window21-aux-1217
test -e STOP
test ! -e "$F/ABORT"
export FAST_PLAN=1 GDN14=packed Q14=01 HC14=0 DUO14=1
py=/opt/vllm-2080ti/venv/bin/python
bash "$F/lab/start.sh" >"$F/boot.log" 2>&1 &
server=$!
end(){
 trap - EXIT INT TERM
 touch STOP
 wait "$server" || true
 rm -f state/key state/h14-signing-key
}
trap end EXIT
trap 'exit 130' INT TERM
for ((i=0;i<900;i++)); do
 sleep 1
 test ! -f "$F/ABORT"
 kill -0 "$server" || exit 3
 if [ ! -f STOP ] && test -f engine.log && grep -q 'Application startup complete.' engine.log;then break;fi
done
grep -q 'Application startup complete.' engine.log
grep -aE '^Window18 |via SHM|^H14 capture|FUSED_K7_ACTIVE' engine.log > "$F/data/model-capture.log"
grep -q 'via SHM' "$F/data/model-capture.log"
test "$(grep -c "^Window18 [UV] .*'route21': 38" "$F/data/model-capture.log")" -eq 4
echo "online $(date -Is)"
for k in 128 256 512;do
 test ! -f "$F/ABORT";test ! -f STOP
 echo "baseline $k $(date -Is)"
 bash lab.sh -B "$F/lab/collect.py" "basec$k" "$k" '18:live2:fox,18:live2:fox,18:live2:fox' --new
 echo "audit $k $(date -Is)"
 bash lab.sh -B "$F/lab/collect.py" "auditc$k" "$k" '18:live2audit:fox,18:live1audit:fox,18:jointaudit:fox,18:live2audit:fox'
 "$py" -B "$F/lab/analyze.py" c "$k" audit
 echo "clean $k $(date -Is)"
 test ! -f "$F/ABORT"
 plan=$("$py" -B "$F/lab/analyze.py" c "$k" order)
 bash lab.sh -B "$F/lab/collect.py" "speedc$k" "$k" "$plan"
 "$py" -B "$F/lab/analyze.py" c "$k" clean
done
echo "checked $(date -Is)"
