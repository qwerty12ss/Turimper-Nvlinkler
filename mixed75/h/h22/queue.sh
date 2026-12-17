#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$W"
name=$1
[[ $name =~ ^[a-zA-Z0-9_-]+$ ]]
test -e "$E/STOP"
exec 9>"$W/lab/one.lock"
flock -n 9
exec 8<"$H/cardlock"
echo "queued $name $(date -Is)"
left=$((STOP_TIME-$(date +%s)-300))
test "$left" -gt 0
flock -w "$left" 8
echo "acquired $name $(date -Is)"
trap 'echo released "$name" "$(date -Is)"' EXIT
test -e "$W/READY" && test -f "$W/$name.sh" || { echo "not ready yet, release";exit 75; }
test ! -e cancel && test -e "$E/STOP"
test "$(nvidia-smi -i 3,4 --query-gpu=uuid --format=csv,noheader|paste -sd ,)" = "GPU-PAIR-A0,GPU-PAIR-A1"
nvidia-smi topo -m |awk '$1=="GPU3" && $6=="NV2" {a=1} $1=="GPU4" && $5=="NV2"{b=1} END{exit !(a&&b)}'
for _ in {1..120};do
 if awk '/MemAvailable:/{exit ($2<90*1048576)}' /proc/meminfo;then break;fi
 test ! -f cancel; sleep 2
done
awk '/MemAvailable:/{exit ($2<90*1048576)}' /proc/meminfo
test $(date +%s) -lt "$STOP_TIME"
bash serve22.sh "$name"
