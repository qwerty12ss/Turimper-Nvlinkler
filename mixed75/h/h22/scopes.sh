#!/bin/bash
set -euo pipefail
cd "$W"
probe_scope(){
    local arm=$1 scope=$2 tag=$3 bits rate loss suffix log
    if [[ $arm = P ]];then bits=1;rate=1;loss=soft;else bits=511;rate=0.5;loss=edge;fi
    suffix=m$arm$scope${tag:0:1}
    log="runs/$suffix.log"
    test ! -f cancel
    test ! -f "$E/STOP"
    if [[ ! -e "$log" ]] || ! grep -q '^END ' "$log";then
        echo "scope $arm $scope $tag $(date -Is)"
        H22_SCOPE=$scope H22_PERIOD=128 H22_DEFER=1 H22_RATE=$rate H22_LOSS=$loss H22_BITS=$bits bash client.sh replay19 "$tag" "$suffix" WSP_11 >"$log" 2>&1
    fi
    if grep -E 'KL_DIFF|OUTPUT_DIFF|APC_DIFF' "$log";then exit 2;fi
    python3 -B scopes.py
}
probe_scope Full single real1
probe_scope Full session real1
probe_scope P session real1
probe_scope P single real1
probe_scope P single code1
probe_scope P session code1
probe_scope Full session code1
probe_scope Full single code1
touch lab/scopes-finished
