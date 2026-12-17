#!/bin/bash
set -euo pipefail
cd "$eng"
[[ "$eng" == */tp2-H11-H11K-engine-1216 ]]
if test -e "$lab/endwatch";then mv "$lab/endwatch" "$lab/watch-finished-H11K-"+$(date +%s);fi
"$py" "$lab/watch.py" > "$lab/watch-H11K-ext.log" 2>&1 & watcher=$!
trap 'touch "$lab/endwatch"; wait "$watcher" || true' EXIT
for pair in 128-jsonedit 256-scene 512-guide;do
   cmp "$lab/results/H11K/$pair/logit.sha256rows" "$lab10/results/H10/$pair/logit.sha256rows"
done
for i in 1 2;do
    order="128-jsonedit 256-scene 512-guide"
    if test "$i" = 2;then order="256-scene 512-guide 128-jsonedit";fi
    for pair in $order;do
        k=${pair%-*};t=${pair#*-}
        bash lab.sh "$lab/run.py" H11K "$k" "$t" "$i"
        cmp "$lab/results/H11K/$pair/cold$i/$t.hashes" "$lab10/results/H10/$pair/cold1/$t.hashes"
    done
done
cp "$lab/qsa11-default.json" h11qsa.json
echo "K-REPEAT DONE $(date -Is)"
if [[ -f "$tst/k-apc.sh" ]];then bash "$tst/k-apc.sh" >"$lab/K-apc.log" 2>&1;fi
cp engine.log "$lab/H11K.engine"
cp state/{mem*.jsonl,inventory-graphs-*.json} "$lab/H11K-mem/"
bash "$lab/stop.sh"
