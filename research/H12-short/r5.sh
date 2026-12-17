#!/bin/bash
set -euo pipefail
[[ "$PWD" == "$er5" ]]
lim=$(grep -oE '0<=arm12<=[0-9]+' d7.py|head -1|cut -d= -f3)
[[ "$lim" =~ ^(47|63|71)$ ]]
bash lab.sh -B "$home12/fifth.py" r5 "$lim" | tee "$h12/phase-r5.log"
bash lab.sh -B "$home12/brief.py" r5-events color,pylist,trail,review base_meter,p38_meter 1 > "$h12/r5-events.log" 2>&1
python3 "$home12/stats.py" r5-events|grep '^ALL '
echo "R5 EXPERIMENTS COMPLETE $(date -Is)"
