#!/bin/bash
set -euo pipefail
[[ "$PWD" == "$er4" ]]
lim=$(grep -oE '0<=arm12<=[0-9]+' d7.py|head -1|cut -d= -f3)
[[ "$lim" =~ ^(47|39|29)$ ]]
for s in primary design transfer;do
   bash lab.sh -B "$home12/advance.py" "$s" r4 "$lim" | tee "$h12/phase-r4-$s.log"
done
bash lab.sh -B "$home12/brief.py" r4-events color,pylist,trail,review base_meter,p3_meter 1 > "$h12/r4-events.log" 2>&1
python3 "$home12/stats.py" r4-events|grep '^ALL '
echo "R4 EXPERIMENTS COMPLETE $(date -Is)"
