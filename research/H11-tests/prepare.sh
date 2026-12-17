#!/bin/bash
set -euo pipefail
cd "$tst"
tag=$1
case "$tag" in H11K|H11F|H11M|H11T) ;;*)exit 2;; esac
target="$p/tp2-H11-$tag-engine-1216"
[[ ! -e "$target" ]]
mkdir -m 700 "$target"
src=$eng10
for f in "$src"/*;do
   case $(basename "$f") in STOP|state|engine.log|*.log|*.bin.bak) continue;;esac
   cp -a "$f" "$target/"
done
cp -al "$src/.build" "$target/.build"
touch "$target/STOP"
mkdir "$target/state"
echo "$target"
if [ "$tag" = H11K ];then
 python3 -B draft/patchscale.py "$target" 256
 for n in 6 7 10 12;do bash compute/install.sh "$target" "$n";done
 python3 -B qsa/install.py "$target" --enable 8 9 11 --width 49152
elif [ "$tag" = H11F ];then
 python3 -B draft/patchfar.py "$target"
 python3 -B draft/patchrank.py "$target"
elif [ "$tag" = H11T ];then
 python3 -B draft/capture.py "$target" --tag TRACE --dest "$(cat "$lab/trace_path")"
fi
