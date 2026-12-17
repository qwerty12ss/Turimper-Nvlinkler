#!/bin/bash
set -euo pipefail
cd "$tst"
name=$1
export eng="$p/tp2-H11-$name-engine-1216"
export E="$eng"
[[ "$name" == H11K || "$name" == H11F || "$name" == H11T ]]
[[ -f "$eng/STOP" ]]
while [[ "$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)" -lt 90 ]];do sleep 3;done
echo "start $name $(date -Is)"
bash "$lab/start.sh" >"$lab/$name.boot" 2>&1 & owner=$!
sleep 2
if [[ "$name" == H11K ]];then
    STAY=1 bash series.sh H11K > "$lab/H11K.log" 2>&1 || { tail -5 "$lab/H11K.log";exit 1; }
    bash "$tst/k-extend.sh" >"$lab/K-repeat.log" 2>&1
else
    cd "$eng"
    for i in {1..600};do
       if grep -q 'Application startup complete' engine.log;then break;fi
       if grep -Eq 'Engine core initialization failed|yielding|Application startup failed|RuntimeError:|NameError:|Traceback \(most recent call last\)|RAM below|AssertionError:|ValueError:|OutOfMemoryError' engine.log || test -e STOP;then tail -6 engine.log|cut -c1-144;exit 1;fi
       sleep 2
    done
    grep -q 'Application startup complete' engine.log
    if test -e "$lab/endwatch";then mv "$lab/endwatch" "$lab/watch-finished-$name";fi
    "$py" "$lab/watch.py" > "$lab/watch-$name.log" 2>&1 & watcher=$!
    trap 'touch "$lab/endwatch";wait "$watcher" || true' EXIT
    if [[ "$name" == H11F ]];then
        bash "$tst/far.sh" >"$lab/H11F.log" 2>&1
    else
        for pair in 128-seo 128-jsonedit 256-scene 512-guide;do
           k=${pair%-*};t=${pair#*-}
           bash lab.sh "$lab/run.py" TRACE "$k" "$t" 1
           cmp "$lab/results/TRACE/$pair/cold1/$t.hashes" "$lab10/results/H10/$pair/cold1/$t.hashes"
        done
    fi
    cp "$eng/engine.log" "$lab/$name.engine"
    bash "$lab/stop.sh"
fi
wait "$owner" || true
echo "finish $name $(date -Is)"
