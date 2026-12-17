#!/bin/bash
set -euo pipefail
tag=$1
cd "$eng"
echo "waiting $tag $(date -Is)"
for i in {1..600};do
 if grep -q 'Application startup complete' engine.log;then break;fi
 if grep -Eq 'Engine core initialization failed|yielding|Application startup failed|RuntimeError:|NameError:|Traceback \(most recent call last\)|RAM below|AssertionError:|ValueError:|OutOfMemoryError' engine.log || test -e STOP;then tail -6 engine.log|cut -c1-144;exit 1;fi
 sleep 2
done
grep -q 'Application startup complete' engine.log
if [[ "$tag" == A* ]];then grep -q "H11 scales alias ready" engine.log;fi
if [[ "$tag" == A* ]];then [[ "$(grep -c "H11 static FP8 resident" engine.log)" -ge 2 ]];fi
if test -e "$lab/endwatch";then mv "$lab/endwatch" "$lab/watch-finished-$tag";fi
"$py" "$lab/watch.py" > "$lab/watch-$tag.log" 2>&1 & watcher=$!
trap 'touch "$lab/endwatch"; wait "$watcher" || true' EXIT
for pair in ${PAIRS:-512-guide 128-jsonedit 256-scene};do
    k=${pair%-*};t=${pair#*-};base="$lab10/results/H10/$pair";dest="$lab/results/$tag/$pair"
    echo "$(date -Is) $tag $pair"
    bash lab.sh "$lab/run.py" "$tag" "$k" "$t" 3
    if ! cmp "$dest/cold3/$t.hashes" "$base/cold1/$t.hashes";then echo "ID DIFFER $tag $pair";fi
    (cd "$lab" && "$py" check.py "$tag" "$k" "$t")
    if ! cmp "$dest/logit.sha256rows" "$base/logit.sha256rows";then echo "LOGIT DIFF $pair";fi
done
echo "DONE $tag $(date -Is)"
cp "$eng"/engine.log "$lab/$tag.engine"
mkdir -p "$lab/$tag-mem"
cp "$eng/state"/{mem*.jsonl,inventory-graphs-*.json} "$lab/$tag-mem/"
if [[ -z "${STAY:-}" ]];then bash "$lab/stop.sh";fi
