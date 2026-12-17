#!/bin/bash
set -euo pipefail
cd "$home12"
for i in {1..1200};do
 if grep -q '^SLOT2 FIN' "$h12/slot2.log";then break;fi
 if test -f "$h12/STOP";then exit 2;fi
 sleep 3
done
grep -q '^SLOT2 FIN' "$h12/slot2.log"
date
bash server.sh round2 > "$h12/control-boot.log" 2>&1 & owner=$!
sleep 2
cd "$er2"
trap 'touch STOP' EXIT
for i in {1..450};do
 if grep -q 'Application startup complete' engine.log;then break;fi
 if grep -Eq 'Traceback|Error: |yielding|RAM below|Application startup failed' engine.log || [[ -e STOP ]];then echo "failed";exit 2;fi
 sleep 2
done
grep -q 'Application startup complete' engine.log
for f in tree7.so h11qsa.py hcfast.py d7.py .build/site/vllm/v1/attention/ops/triton_unified_attention.py;do cmp "$ek/$f" "$f";done
date
bash lab.sh -B "$home12/reference.py" h11k-all all base 2 > "$h12/h11k-all.log" 2>&1
bash lab.sh -B "$home12/reference.py" h11k-extra awk,clip,fields,count,css,merge,lens,metric,http,normalize,compare,order,sort,day,short,table,autocomplete,palette,unit,pair,compact,phone,guard,pattern base 1 > "$h12/h11k-extra.log" 2>&1
date
touch STOP
wait "$owner"
echo "CONTROL FINISHED $(date -Is)"
