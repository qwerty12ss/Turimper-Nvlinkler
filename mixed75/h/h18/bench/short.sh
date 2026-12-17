#!/bin/bash
set -euo pipefail
export FAST_PLAN=1 GDN14=packed Q14=01 HC14=2 DUO14=1
cd "$Z"
until grep -q 'Application startup complete.' engine.log;do test ! -f STOP;sleep 2;done
for k in 128 256 512;do
   test ! -f "$X18/results/s$k/done" || continue
   bash lab.sh -B "$X18/short.py" "s$k" "$k" '18:clean:fox,18:live0:fox,18:live3:fox,18:live3carry:fox,18:live3carry:fox,18:audit:fox,18:live3audit:fox,18:live3carryaudit:fox' --new
   bash lab.sh -B "$X18/checkshort.py"
done
