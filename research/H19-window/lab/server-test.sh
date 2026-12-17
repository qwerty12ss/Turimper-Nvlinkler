#!/bin/bash
# Called only from aux.sh full
set -euo pipefail
umask 077
cd "$Z"
test "${Z##*/}" = tp2-window19-aux-1216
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
for k in ${TEST_K:-128 256 512}; do
 test ! -f "$W/ABORT"
 printf '%s start %s\n' "$(date -Is)" "$k"
 bash lab.sh -B "$W/lab/collect.py" "base${tag}${k}" "$k" '18:live2:fox,18:live2:fox,18:live2:fox' --new
 /opt/vllm-2080ti/venv/bin/python -B "$W/lab/telemetry.py" > "$W/data/telemetry-${tag}${k}.csv" &
 mon=$!
 bash lab.sh -B "$W/lab/collect.py" "trace${tag}${k}" "$k" '18:live2trace:fox'
 kill "$mon" || true; wait "$mon" || true; unset mon
 bash lab.sh -B "$W/lab/collect.py" "ab${tag}${k}" "$k" '18:dense:fox,18:live1:fox,18:live2:fox,18:live1:fox,18:dense:fox,18:live2:fox,18:dense:fox,18:live1:fox,18:live2:fox,18:live2audit:fox,18:denseaudit:fox,18:live1audit:fox,18:live2audit:fox'
 bash lab.sh -B "$W/lab/eval.py" "$tag" "$k"
done
