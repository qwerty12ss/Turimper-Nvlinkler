#!/bin/bash
set -euo pipefail
cd "$W"
probe(){
 local config=$1 tag=$2
 IFS='-' read -r name bits loss rate delay <<<"$config"
 local suffix="$name${tag:0:1}"
 local path="runs/$suffix-trial.log"
 [[ ! -e cancel && ! -e "$E/STOP" ]] || exit 4
 if [[ -f "$path" ]] && grep -q '^END .*WSP_11' "$path";then return;fi
 echo "Trial $name $tag $(date -Is)"
 if [[ $bits = 0 ]];then
    bash client.sh replay19 "$tag" "$suffix" H15,WSP_11 >"$path" 2>&1
 else
    H22_DEFER="$delay" H22_BITS="$bits" H22_LOSS="$loss" H22_RATE="$rate" H22_PERIOD=128 bash client.sh replay19 "$tag" "$suffix" WSP_11 >"$path" 2>&1
 fi
 if grep -E 'KL_DIFF|OUTPUT_DIFF|APC_DIFF' "$path";then exit 2;fi
 python3 -B - "$tag" "$suffix" <<'PY'
from summary import *
rows=validated(sys.argv[1],sys.argv[2]+'WSP_11')
x=agg(rows,sys.argv[2],sys.argv[1])
print('done',sys.argv[2],*[round(x[k],3) for k in ('rate','ms','pct','windows','wall','wait_ms','wait_slots')])
PY
}
arms=(cN-64-edge-0.5-1 cT-128-edge-0.5-1 cG-256-edge-0.5-1 cNTG-448-edge-0.5-1 cEdge-7-edge-1-1 cFull-511-edge-0.5-1)
probe cCtrl-0-soft-1-0 real1
for cfg in "${arms[@]}";do probe "$cfg" real1;done
for ((i=${#arms[@]}-1;i>=0;i--));do probe "${arms[i]}" code1;done
probe cCtrl-0-soft-1-0 code1
echo "audit c $(date -Is)"
H22_BITS=511 H22_PERIOD=128 H22_RATE=0.5 H22_DEFER=1 H22_LOSS=edge bash audit.sh CAudit
