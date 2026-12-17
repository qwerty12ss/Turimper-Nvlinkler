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
arms=(bP-1-soft-1-1 bD-8-edge-0.5-1 bI-16-edge-0.5-1 bJ-32-edge-0.5-1 bDIJ-56-edge-0.5-1 bCAB-6-edge-0.5-1 bFull-63-edge-0.5-1)
probe bCtrl-0-soft-1-0 real1
for cfg in "${arms[@]}";do probe "$cfg" real1;done
probe bSync-63-edge-0.5-0 real1
for ((i=${#arms[@]}-1;i>=0;i--));do probe "${arms[i]}" code1;done
probe bCtrl-0-soft-1-0 code1
echo "audit start $(date -Is)"
H22_BITS=63 H22_PERIOD=128 H22_RATE=0.5 H22_DEFER=1 H22_LOSS=edge bash audit.sh FullAudit
