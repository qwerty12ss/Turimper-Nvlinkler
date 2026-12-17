#!/bin/bash
set -euo pipefail
umask 077
cd "$N"
test -f STOP
test "${N##*/}" = tp2-window20-nv-1216
tag=$1
export FAST_PLAN=1 GDN14=packed Q14=01 HC14=2 DUO14=1
raw="$(cat "$R/root")"
py=/opt/vllm-2080ti/venv/bin/python
test -d "$raw" && test "${raw%/*}" = /dev/shm
test -z "$(ls -A "$R/results" |grep "base${tag}128$" || true)"
test ! -e "$R/ABORT"
# Own only the lab port. The global cardlock is inherited from queue.sh.
python3 -B - <<'PY'
import socket
with socket.socket() as s:s.bind(('127.0.0.1',18789))
PY
{
 date -Is
 nvidia-smi topo -m
 for g in 3 4;do nvidia-smi nvlink -i "$g" -s; nvidia-smi nvlink -i "$g" -gt d || true;done
 nvidia-smi -i 3,4 --query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,clocks.sm,clocks.mem,power.limit,temperature.gpu --format=csv
} >"$R/data/host-$tag.txt"
startserver(){
 local seq=$1
 if test -L engine.log;then unlink engine.log;fi
 bash "$R/lab/start.sh" >"$R/boot-$tag-$seq.log" 2>&1 &
 proc=$!
 for ((i=0;i<2700;i++)); do
    sleep 1
    test ! -f "$R/ABORT" || exit 5
    kill -0 "$proc" 2>/dev/null || return 1
    if test ! -f STOP && test -f engine.log && grep -aq 'Application startup complete.' engine.log; then return 0;fi
 done
 return 1
}
close(){
 touch STOP
 if test -n "${proc:-}"; then wait "$proc" || true;unset proc;fi
 rm -f state/key state/h14-signing-key
}
trap close EXIT
trap 'exit 130' INT TERM
echo "boot $(date -Is)"
if ! startserver 1;then
 close
 if grep -Eq 'nv20.py|conv19.py|Jstage|Jadd|Jdown|K4|mixwrap.py|nv20_layer|gdn_conv.py' engine.log; then
    echo "secondary capture failed, preserve original H18 and H19 C $(date -Is)"
    export NV20_NO_JOIN=1 NV20_NO_K4=1
    touch "$R/fallback-$tag"
    startserver 2
 else exit 3;fi
fi
echo "online $(date -Is)"
grep -aE '^Window18 |^H14 capture|FUSED_K7_ACTIVE' engine.log >"$R/data/capture-$tag.log"
for k in 128 256 512;do
    test ! -f "$R/ABORT" && test ! -f STOP
    echo "baseline $k $(date -Is)"
    bash lab.sh -B "$R/lab/collect.py" "base${tag}$k" "$k" '18:live2:fox,18:live2:fox,18:live2:fox' --new
    echo "profile $k $(date -Is)"
    bash lab.sh -B "$R/lab/collect.py" "trace${tag}$k" "$k" '18:live2trace:fox'
    bash "$R/lab/metrics.sh" "$N" "$R" "$k" "metrics${tag}$k" >"$R/metrics${tag}$k.log" 2>&1 || echo "hardware metrics unavailable $k rc=$?"
    test ! -f "$R/ABORT" && test ! -f STOP
    echo "audit $k $(date -Is)"
    bash lab.sh -B "$R/lab/collect.py" "audit${tag}$k" "$k" '18:live2audit:fox,18:live1audit:fox,18:jointaudit:fox,18:live2audit:fox'
    "$py" -B "$R/lab/analyze.py" "$tag" "$k" audit
    bash lab.sh -B "$R/lab/collect.py" "candidate${tag}$k" "$k" '18:live1trace:fox'
    bash lab.sh -B "$R/lab/collect.py" "enhanced${tag}$k" "$k" '18:jointtrace:fox'
    echo "clean $k $(date -Is)"
    plan=$("$py" -B "$R/lab/analyze.py" "$tag" "$k" order)
    bash lab.sh -B "$R/lab/collect.py" "speed${tag}$k" "$k" "$plan"
    "$py" -B "$R/lab/analyze.py" "$tag" "$k" clean
done
winner=$("$py" -B "$R/lab/qualify.py" "$tag")
if test -n "$winner";then
 echo "preliminary target $winner, six full requests plus controls $(date -Is)"
 bash lab.sh -B "$R/lab/six.py" "$winner"
fi
close
trap - EXIT INT TERM
echo "engine closed $(date -Is)"
"$py" -B "$R/lab/report.py" "$tag"
echo "done $(date -Is)"
