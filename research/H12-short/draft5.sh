#!/bin/bash
set -euo pipefail
dst="$p/tp2-H12-$1-engine-1216"
[[ "$1" =~ ^round[5-9]$ && -e "$dst/STOP" ]]
if grep -q '^POLICY20 PASS' policy/witness/span/bench.log;then
    python3 -B policy/witness/span/install.py "$dst"
    sed -i -E 's/0<=arm<=[0-9]+/0<=arm<=71/' configure.py
elif grep -q '^POLICY19 PASS' policy/witness/next/bench.log;then
    python3 -B policy/witness/next/install.py "$dst"
    sed -i -E 's/0<=arm<=[0-9]+/0<=arm<=63/' configure.py
else
    python3 -B policy/witness/recent/install.py "$dst"
fi
printf '1\n' > "$dst/option13"
python3 -B draftmath/p13/install.py "$dst" --fc --head
python3 -B draftmath/split/install.py "$dst"
python3 -B draftmath/alias14/install.py "$dst"
python3 -B draftmath/lane14/install.py "$dst"
