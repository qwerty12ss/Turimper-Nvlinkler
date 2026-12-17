#!/bin/bash
# Called only from aux.sh full
set -euo pipefail
umask 077
cd "$Z"
test "${Z##*/}" = tp2-qexact-1216
test -e STOP
test ! -e "$W/ABORT"
export FAST_PLAN=1 GDN14=packed Q14=01 HC14=0 DUO14=1
tag=${1:-a}
exec 6>"$W/server.lock"
flock -n 6
bash "$W/lab/start.sh" >"$W/boot-$tag.log" 2>&1 &
server=$!
end(){
 trap - EXIT INT TERM
 touch STOP
 if [ -n "${mon:-}" ]; then kill "$mon" 2>/dev/null || true; wait "$mon" || true;fi
 wait "$server" || true
 rm -f state/key state/h14-signing-key
}
trap end EXIT
trap 'exit 130' INT TERM
for ((i=0;i<720;i++)); do
 sleep 1
 kill -0 "$server" || exit 3
 if [ ! -f STOP ] && grep -q 'Application startup complete.' engine.log;then break;fi
done
grep -q 'Application startup complete.' engine.log
grep -m2 'via SHM' engine.log || true
test ! -e STOP
py=/opt/vllm-2080ti/venv/bin/python
grep '^Window18 ' engine.log > "$W/data/graphs-$tag.log"
for arm in b s;do
 test "$(grep -c "^Window18 $arm .*'exact512': 10.*'jointclear': 10" "$W/data/graphs-$tag.log")" -eq 2
done
for arm in B S;do
 test "$(grep -c "^Window18 $arm .*'qsa19': 10" "$W/data/graphs-$tag.log")" -eq 2
done
for k in 64 128 256 512 255;do
 test ! -f "$W/ABORT"
 printf '%s start %s\n' "$(date -Is)" "$k"
 bash lab.sh -B "$W/lab/collect.py" "base${tag}${k}" "$k" '18:joint:fox,18:joint:fox' --new
 if [[ "$k" = 64 ]];then
  (cd "$W";"$py" -B src/pack.py 64)
 fi
 bash lab.sh -B "$W/lab/collect.py" "audit${tag}${k}" "$k" '18:jointaudit:fox,18:live2audit:fox,18:live1audit:fox,18:live1audit:fox'
 "$py" -B "$W/lab/report.py" "$tag" "$k" audit
 plan=$("$py" -B "$W/lab/report.py" "$tag" "$k" order)
 bash lab.sh -B "$W/lab/collect.py" "speed${tag}${k}" "$k" "$plan"
 "$py" -B "$W/lab/report.py" "$tag" "$k" speed
done
