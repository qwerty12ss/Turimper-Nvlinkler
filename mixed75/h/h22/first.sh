#!/bin/bash
set -euo pipefail
cd "$W"
echo "short checks $(date -Is)"
for k in 128 256 512;do
    [[ ! -e "results/s$k/done" ]] || continue
    plan='18:clean:fox,18:live311carrywin:fox,18:live311carrywindeep1:fox,18:live311carrywindeep2:fox,18:live311carrywindeep4:fox,18:live311carrywindeep6:fox,18:live311carrywindeep7:fox,18:live311carrywindeep7:fox,18:audit:fox'
    for m in 1 2 4 6 7 7;do plan+=",18:live311carrywindeep${m}audit:fox";done
    bash client.sh short19 "s$k" "$k" "$plan" --new >"runs/short$k.log" 2>&1
    python3 -B check_short.py s
done
echo "agent fresh collection $(date -Is)"
for t in real1 code1; do
    if [[ ! -e "$(cat root)/$t/done" ]];then
        op=live18
        if [[ "$t" = code1 ]];then op=holdout;fi
        bash client.sh "$op" "$t" >"runs/$t.log" 2>&1
    fi
done
if [[ ! -e lab/trace_ready ]];then bash shadow.sh;fi
bash compare.sh
