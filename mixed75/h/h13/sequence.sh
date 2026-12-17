#!/bin/bash
set -euo pipefail
cd "$X"
while [ ! -f "$H/results/time128/done" ];do test ! -f STOP; sleep 2;done
test ! -f STOP
test ! -f .apc13-current
bash "$H/ready.sh" "$H/cases.py" clean128 128 '0:clean:fox,0:clean:fields,0:clean:text,3:clean:text,3:clean:fields,3:clean:fox,0:clean:fox' 2>&1 |tee "$H/clean128.log"
bash "$H/ready.sh" "$H/apc/probe.py" --order C --marker "$X/.apc13-current" --out "$H/apc/baseC" 2>&1 |tee "$H/baseC.log"
for k in 256 512;do
  bash "$H/ready.sh" "$H/cases.py" time$k "$k" '0:cold:fox,0:audit:fox,1:verify:fox,1:audit:fox,2:verify:fox,2:audit:fox,3:verify:fox,3:audit:fox,4:warm:fox,4:verify:fox,4:audit:fox,0:time:fox,0:time:fields,0:time:text,1:time:fields,1:time:text,1:time:fox,2:time:text,2:time:fox,2:time:fields,3:time:fox,3:time:fields,3:time:text,4:warm:fox,4:time:fields,4:time:text,4:time:fox,3:clean:fox,3:clean:fields,3:clean:text,0:clean:fox,0:clean:fields,0:clean:text' --new 2>&1|tee "$H/time$k.log"
done
touch "$H/long.ok"
