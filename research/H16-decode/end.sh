#!/bin/bash
set -euo pipefail
cd "$D"
test "$(find "$(cat root)" -name valid |wc -l)" = 6
cmp "$L/src/active15final.py" <(sed '/    global watch16/,+1d;/    if watch16 is not None:/,+1d;/^def attach16/,$d' "$Z/active14.py"|head -n -1)
cp "$L/src/active15final.py" "$Z/active16.tmp"
mv "$Z/active16.tmp" "$Z/active14.py"
touch "$Z/STOP"
