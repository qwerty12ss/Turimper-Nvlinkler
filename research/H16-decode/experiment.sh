#!/bin/bash
set -euo pipefail
cd "$Z"
export FAST_PLAN=1 GDN14=packed Q14=01 HC14=2 DUO14=1
while ! grep -qa 'Application startup complete' engine.log;do test ! -f STOP; sleep 2;done
for k in 128 256 512;do
   test ! -e "$D/results/t16$k/done" || continue
   bash lab.sh -B "$D"/short16.py "t16$k" "$k" '18:clean:fox,18:clean:fox' --new
done
bash lab.sh -B "$D/run.py" 256-guide 256-print 256-scene 512-guide 512-print 512-scene
