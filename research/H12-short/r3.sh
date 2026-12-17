#!/bin/bash
set -euo pipefail
[[ "$PWD" == "$er3" ]]
for s in tree fit;do
    bash lab.sh -B "$home12/search.py" "$s" r3 "$(cat "$home12/r3-opt")" | tee "$h12/phase-r3-$s.log"
done
bash lab.sh -B "$home12/brief.py" r3-events color,pylist,trail,review base_meter,p3_meter 1 > "$h12/r3-events.log" 2>&1
python3 "$home12/stats.py" r3-events|grep '^ALL '
echo "R3 EXPERIMENTS COMPLETE $(date -Is)"
