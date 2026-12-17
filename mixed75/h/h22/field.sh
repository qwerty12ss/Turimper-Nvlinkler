#!/bin/bash
set -euo pipefail
cd "$W"
export H22_PERIOD=128 H22_RATE=${H22_RATE:-.5} H22_LOSS=${H22_LOSS:-edge}
full=${H22_BITS:-511}
if [[ ! -e "$(cat root)/field1/done" ]];then
    echo "new field tasks $(date -Is)"
    H22_BITS=0 H19_ARM=H15 bash client.sh field field1 >runs/field1.log 2>&1
fi
echo "historical agents complete $(date -Is)"
for spec in h:H15:0 u:H17:0 w:WSP_11:0 f:WSP_11:1 x:WSP_11:$full;do
    IFS=: read -r arm mode mask <<<"$spec"
    [[ ! -f cancel && ! -f "$E/STOP" ]] || exit 4
    log="runs/field-$arm.log"
    if [[ -e "$log" ]] && grep -q '^END ' "$log";then continue;fi
    rate=$H22_RATE;loss=$H22_LOSS
    if [[ $mask = 1 ]];then rate=1;loss=soft;fi
    echo "field $mode $mask $(date -Is)"
    H22_DEFER=1 H22_RATE="$rate" H22_LOSS="$loss" H22_BITS="$mask" bash client.sh replay19 field1 "field$arm" "$mode" >"$log" 2>&1
    if grep -E 'KL_DIFF|OUTPUT_DIFF|APC_DIFF' "$log";then exit 2;fi
    python3 -B field_results.py
done
if [[ -f lab/scopes-ready && ! -f lab/scopes-finished ]];then
    bash scopes.sh
fi
