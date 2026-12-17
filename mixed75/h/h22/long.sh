#!/bin/bash
set -euo pipefail
cd "$W"
export H19_MASK=11 N20=0
export H22_BITS=${H22_BITS:-511} H22_LOSS=${H22_LOSS:-edge} H22_RATE=${H22_RATE:-.5}
[[ ! -f cancel ]] || exit 4
if [[ ! -f finished-six ]];then bash client.sh historical >runs/history.log 2>&1;fi
[[ -f finished-six ]]
echo "historical finished $(date -Is)"
python3 -B sumsix.py
if [[ -f lab/field-ready && ! -f lab/field-finished ]];then
    echo "field begin $(date -Is)"
    bash field.sh
    touch lab/field-finished
fi
