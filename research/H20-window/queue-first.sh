#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export R="$PWD" W="$PWD/../H19-window" U="$PWD" T="$PWD" H="$PWD/../H13-lab" L="$PWD/../H15-audit"
export p="$PWD/../qwen4-35b-sm75-tp2-20261204/performance"
export N="$(realpath -m "$p/tp2-window20-nv-1216")" B="$(realpath -m "$p/tp2-window-1216")"
export Z="$N" X="$N" E="$N" eng="$N"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-PAIR-A0,GPU-PAIR-A1
exec 8>"$R/queue.lock";flock -n 8
exec 7>"$H/cardlock"
echo "queued $(date -Is) $1"
flock 7
echo "acquired $(date -Is)"
trap 'echo "released $(date -Is)"' EXIT
for ((i=0;i<240;i++)); do
  test ! -e ABORT
  if test -f READY && awk '/MemAvailable:/{exit ($2<90*1048576)}' /proc/meminfo;then break;fi
  sleep 2
done
test -f READY && test ! -f ABORT
test "$(nvidia-smi -i 3,4 --query-gpu=uuid --format=csv,noheader|paste -sd ,)" = "$CUDA_VISIBLE_DEVICES"
nvidia-smi topo -m | grep -Eq '^GPU3.*NV2'
test -f "$N/STOP"
bash lab/run.sh "$1"
