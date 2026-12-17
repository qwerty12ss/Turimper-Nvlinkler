#!/bin/bash
set -euo pipefail
umask 077
cd "$N"
test -f STOP
test "${N##*/}" = tp2-qnv-1217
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
with socket.socket() as s:s.bind(('127.0.0.1',18807))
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
 touch STOP
 if test -n "${proc:-}"; then wait "$proc" || true;unset proc;fi
 for f in state/key state/h14-signing-key; do if test -f "$f";then unlink "$f";fi;done
}
trap close EXIT
trap 'exit 130' INT TERM
echo "boot $(date -Is)"
startserver
echo "online $(date -Is)"
grep -aE 'Window18 |H14 capture|FUSED_K7_ACTIVE|H11 QSA9 captured|H10 QSA TP2 symmetric buffers|GPU KV cache size' engine.log >"$R/data/capture-$tag.log"
for g in B S s b;do
 test "$(grep -acE "Window18 $g .*'qsa19': 10" "$R/data/capture-$tag.log")" -eq 2
done
# A recoverable client error may be fixed while the benchmark still owns the model.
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
for k in 64 128 256 512;do
 test ! -f "$R/ABORT" && test ! -f STOP
 if ! test -f "$R/short-$tag$k";then
   echo "short $k $(date -Is)"
   step "$py" -B "$R/lab/short.py" "$k" "$tag"
 fi
 if ! test -d "$R/data/metrics$tag$k";then
   echo "counters $k $(date -Is)"
   bash "$R/lab/metrics.sh" "$N" "$R" "$k" "metrics$tag$k" >"$R/metrics$tag$k.log" 2>&1 || echo "hardware metrics unavailable $k rc=$?"
 fi
done
echo "suite $(date -Is)"
step bash lab.sh -B "$R/lab/six.py"
close
trap - EXIT INT TERM
echo "closed $(date -Is)"
