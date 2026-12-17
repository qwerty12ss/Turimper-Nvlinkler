#!/bin/bash
# Called only from aux.sh full
set -euo pipefail
umask 077
cd "$Z"
test "${Z##*/}" = tp2-rtreal-1216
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
for k in 128 256 512;do
 printf '%s start %s\n' "$(date -Is)" "$k"
 bash lab.sh -B "$W/lab/collect.py" "real${tag}${k}" "$k" '18:live2:fox,18:live2:fox' --new
 /usr/bin/python3 - "$RAW_RT" "$k" <<'PY'
import os,sys,struct
for rank in [0,1]:
 f=open(sys.argv[1]+'/tp%d.buf'%rank,'rb')
 n=[128,256,512].index(int(sys.argv[2]))
 for j in range(10):
  f.seek((10*n+j)*44*1024*1024)
  print('captured',rank,n,j,struct.unpack('i',f.read(4))[0],end=' ')
  f.seek((10*n+j)*44*1024*1024+4096)
  print(struct.unpack('8i',f.read(32)))
PY
done
