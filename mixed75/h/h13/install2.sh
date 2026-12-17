#!/bin/bash
set -euo pipefail
umask 077
cd "$X"
test -f STOP
test "$X" != "$er6"
test "$(basename "$X")" = tp2-H13-lab-engine-1216
test ! -e .apc13-current
test ! -e "$X/apc13-mode"
for f in scheduler13 scope13;do patch -p1 --dry-run < "$H/apc/$f.patch";done
for f in scheduler13 scope13;do patch -p1 < "$H/apc/$f.patch";done
cp "$H"/resident/{resident13.py,plan13.py,libplan13.so,libresident13.so} .
cp "$H"/apc/{apc13.py,apc13_sched.py} .
cp "$H"/{h13.py,h13hc.py,numa13.py} .
echo 2 > apc13-mode
echo '{"mode":0,"trace":true,"name":"apccheck"}' > mode13
echo B > state/mode
echo B > which6
echo 138 > policy12
echo '{"mode":"L","meter":false,"audit":false,"path":"'"$(cat "$H/trace-path")"'"}' > active7.json
echo "apc" > job
if [[ "${TRY_QSA:-0}" == 1 ]];then
    cp "$H"/kernels/qsa/{qsa12.so,h11qsa.py} .
fi
if [[ "${TRY_W13:-0}" == 1 ]];then
    cp "$H"/kernels/reg64/{h12_pairmix.so,mixwrap.py} .
fi
python3 -B - <<'PY'
import ast
for f in ['apc13_sched.py','h13.py','h13hc.py','h11qsa.py','mixwrap.py','.build/site/vllm/v1/request.py','.build/site/vllm/v1/core/kv_cache_utils.py','.build/site/vllm/v1/core/sched/scheduler.py']:ast.parse(open(f).read())
PY
date
