#!/bin/bash
set -euo pipefail
cd "$W"
name=$1
for k in 128 256 512;do
    [[ ! -e "results/$name$k/done" ]] || continue
    plan='18:clean:fox,18:live311carrywin:fox'
    for m in 64 128 256 448 511 511;do plan+=",18:live311carrywindeep${m}:fox";done
    plan+=',18:audit:fox'
    for m in 64 128 256 448 511 511;do plan+=",18:live311carrywindeep${m}audit:fox";done
    H22_PERIOD=128 bash client.sh short19 "$name$k" "$k" "$plan" --new >"runs/$name-short$k.log" 2>&1
    python3 -B check_short.py "$name"
done
