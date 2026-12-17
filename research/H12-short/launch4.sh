#!/bin/bash
set -euo pipefail
cd "$home12"
while ! grep -q '^SLOT3 FIN' "$h12/slot3.log";do
  if test -e "$h12/STOP" || [[ $(date +%s) -gt 1797388500 ]];then exit 2;fi
  sleep 3
done
date -Is
bash micro.sh hc/fixed/roundtrip.py >hc/fixed/roundtrip.log 2>&1 || { tail -5 hc/fixed/roundtrip.log;exit 3; }
grep -q 'HC exact 1 ' hc/fixed/roundtrip.log
grep -q 'HC exact 0 ' hc/fixed/roundtrip.log
if grep -q '^POLICY18 PASS' policy/witness/recent/bench.log;then
    python3 -B policy/witness/recent/install.py "$er4"
    sed -i -E 's/0<=arm<=[0-9]+/0<=arm<=47/' configure.py
else
    grep -q '^POLICY17 PASS' policy/witness/shift/bench.log
    python3 -B policy/witness/shift/install.py "$er4"
    sed -i -E 's/0<=arm<=[0-9]+/0<=arm<=39/' configure.py
fi
printf '1\n' > "$er4/option13"
python3 -B draftmath/p13/install.py "$er4" --fc --head
exec bash drive.sh round4 r4.sh
