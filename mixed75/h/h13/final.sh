#!/bin/bash
set -euo pipefail
umask 077
cd "$X"
export FAST_PLAN=1
# Paired controls and acceptance checks on fixed APC histories. Each salt remains local.
bash "$H/apcrun.sh" 2 AB fixedAB 0
bash "$H/apcrun.sh" 2 BA fixedBA 4
for k in 128 256 512;do
    bash "$H/ready.sh" "$H/cases.py" "final$k" "$k" '4:cold:fox,0:audit:fox,4:warm:fox,4:verify:fox,4:audit:fox,4:time:fields,4:time:fox,4:time:text,4:clean:fox,4:clean:fields,4:clean:text,0:clean:text,0:clean:fields,0:clean:fox' --new 2>&1 |tee "$H/final$k.log"
    if test "$k" = 128;then
        bash "$H/metrics/run.sh" "$X" "$H" 4 met128 > "$H/metrics128.log" 2>&1 || { tail -5 "$H/metrics128.log";touch "$H/metrics.failed"; }
    fi
done
touch "$H/final.ok"
