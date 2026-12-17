#!/bin/bash
set -euo pipefail
cd "$er"
for i in {1..540};do
 if grep -q 'Application startup complete' engine.log;then break;fi
 if grep -Eq 'Traceback|Error: |yielding|RAM below|Application startup failed' engine.log || [[ -e STOP ]];then echo "failed";exit 2;fi
 sleep 2
done
grep -q 'Application startup complete' engine.log
run() {
 echo "BEGIN $* $(date -Is)"
 bash lab.sh -B "$home12/brief.py" "$@" > "$h12/$1.log" 2>&1 || { tail -5 "$h12/$1.log"|cut -c1-178;exit 3; }
 python3 "$home12/stats.py" "$1" |grep '^ALL '
 echo "END $* $(date -Is)"
}
run 'r1-equal' all base,p1,p3 1
run 'r1-ablation' cost,color,sql,trail,text,artword,hash,review p1,p2,p4,p5,p6,p7,p3 1
bash lab.sh -B "$home12/control12.py" > "$h12/direct12.log" 2>&1 || tail -4 "$h12/direct12.log"|cut -c1-140
run 'r1-events' color,pylist,trail,review base_meter,p3_meter 1
echo "ROUND ONE COMPLETE $(date -Is)"
