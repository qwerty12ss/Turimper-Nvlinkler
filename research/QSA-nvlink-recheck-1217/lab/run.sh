#!/bin/bash
set -euo pipefail
umask 077
cd "$N"
test -f STOP
test "${N##*/}" = tp2-qnv2-1217
tag=$1
export FAST_PLAN=1 GDN14=packed Q14=01 HC14=2 DUO14=1 QNV_DEVICES="$CUDA_VISIBLE_DEVICES"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
raw="$(cat "$R/root")"
py=/opt/vllm-2080ti/venv/bin/python
test -d "$raw" && test "${raw%/*}" = /dev/shm
test ! -e "$R/ABORT"
sha256sum -c "$R/data/binaries.sha256"
sha256sum -c "$R/data/build.sha256"
python3 -B - <<'PY'
import socket
with socket.socket() as s:s.bind(('127.0.0.1',18808))
PY
{
 date -Is
 nvidia-smi topo -m
 for g in 3 4;do nvidia-smi nvlink -i "$g" -s; nvidia-smi nvlink -i "$g" -gt d || true;done
 nvidia-smi -i 3,4 --query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,clocks.sm,clocks.mem,power.limit,temperature.gpu --format=csv
} >"$R/data/host-$tag.txt"
startserver(){
 if test -L engine.log;then unlink engine.log;fi
 bash "$R/lab/start.sh" >"$R/boot-$tag.log" 2>&1 &
 proc=$!
 for ((i=0;i<1800;i++)); do
    sleep 1
    test ! -f "$R/ABORT" || exit 5
    kill -0 "$proc" 2>/dev/null || return 1
    if test ! -f STOP && test -f engine.log && grep -aq 'Application startup complete.' engine.log; then return 0;fi
 done
 return 1
}
close(){
 if test -n "${watch:-}";then kill "$watch" 2>/dev/null || true; wait "$watch" || true;unset watch;fi
 touch STOP
 if test -n "${proc:-}"; then wait "$proc" || true;unset proc;fi
 for f in state/key state/h14-signing-key; do if test -f "$f";then unlink "$f";fi;done
}
trap close EXIT
trap 'exit 130' INT TERM
(while (( $(date +%s)<FINISH ));do sleep 4;done;touch "$N/STOP" "$R/ABORT") 7>&- 8>&- & watch=$!
echo "boot $(date -Is)"
startserver
echo "online $(date -Is)"
grep -aE 'Window18 |H14 capture|FUSED_K7_ACTIVE|H11 QSA9 captured|H10 QSA TP2 symmetric buffers|GPU KV cache size' engine.log >"$R/data/capture-$tag.log"
for g in B S;do
 test "$(grep -acE "Window18 $g .*'qsa19': 10" "$R/data/capture-$tag.log")" -eq 2
done
for g in b s;do
 test "$(grep -acE "Window18 $g .*'exact512': 10.*'jointclear': 10" "$R/data/capture-$tag.log")" -eq 2
done
step(){
 while ! "$@"; do
   echo "FAILED $* $(date -Is)"
   test ! -e STOP && test ! -f "$R/ABORT" || return 1
   for ((i=0;i<150;i++)); do
       if test -f "$R/RETRY";then unlink "$R/RETRY";break;fi
       test ! -e STOP && test ! -f "$R/ABORT" || return 1
       sleep 2
   done
   test "$i" -lt 150 || return 1
 done
}
enough(){ (( $(date +%s)+$1 < FINISH )); }
# Preserve four balanced groups if the queue leaves too little time for 16.
remaining=$((FINISH-$(date +%s)))
export QNV_GROUPS=16
if (( remaining < 1600 ));then QNV_GROUPS=12;fi
if (( remaining < 1200 ));then QNV_GROUPS=8;fi
if (( remaining < 940 ));then QNV_GROUPS=4;fi
echo "Short groups $QNV_GROUPS, available seconds $remaining"
for k in 128 64 512 256;do
 test ! -f "$R/ABORT" && test ! -f STOP
 estimate=$((95+QNV_GROUPS*9))
 if (( k==512 ));then estimate=$((220+QNV_GROUPS*15));elif (( k==256 ));then estimate=$((165+QNV_GROUPS*12));fi
 if ! enough "$estimate";then continue;fi
 if ! test -e "$R/done-fox$k";then
  echo "short $k $(date -Is)"
  step "$py" -B "$R/lab/repeat.py" "$k" fox
 fi
 if ! test -d "$R/data/metrics$tag$k" && (( remaining>=1590 || (remaining>=1250 && k==64) )); then
  echo "counters $k $(date -Is)"
  bash "$R/lab/metrics.sh" "$N" "$R" "$k" "metrics$tag$k" >"$R/metrics$tag$k.log" 2>&1 || echo "hardware metrics unavailable $k rc=$?"
 fi
done
for k in 64 128;do
 if ! enough 720;then break;fi
 if ! test -e "$R/done-cards$k";then step "$py" -B "$R/lab/repeat.py" "$k" cards;fi
done
for k in 96 80 112 384;do
 if ! enough 330;then break;fi
 if ! test -e "$R/done-fox$k";then step "$py" -B "$R/lab/repeat.py" "$k" fox;fi
done
if test -f "$R/lab/extend.sh" && enough 340; then step bash "$R/lab/extend.sh";fi
close
trap - EXIT INT TERM
echo "closed $(date -Is)"
