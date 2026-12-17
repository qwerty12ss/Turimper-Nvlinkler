#!/bin/bash
set -euo pipefail
cd "$eng"
[[ "$eng" == */tp2-H11-H11F-engine-1216 ]]
TRACE=$(cat "$lab/trace_path")
run_window_test() {
    local tag=$1 mode=$2 pair=$3 verify=$4
    local k=${pair%-*} t=${pair#*-}
    echo "$mode" >far11.mode
    local pos=$(stat -c%s engine.log)
    date -Is
    bash lab.sh "$lab/run.py" "$tag" "$k" "$t" "$verify"
    tail -c+$((pos+1)) engine.log | grep -E 'H11 active selector|H11 far mode|H11 far status' | tail -12
    local f="$lab/results/$tag/$pair"
    if ! cmp "$f/cold$verify/$t.hashes" "$lab10/results/H10/$pair/cold1/$t.hashes";then echo "ID DIFFER $tag $pair";fi
    if [[ "$verify" == 3 ]];then
        (cd "$lab" && "$py" check.py "$tag" "$k" "$t")
    fi
}
[[ ! -e rank11.f16 ]]
for pair in 128-jsonedit 256-scene 512-guide;do
    run_window_test F0 0 "$pair" 1
    run_window_test F1 1 "$pair" 3
    if [[ "$pair" == 128-jsonedit ]];then run_window_test F2 2 "$pair" 1;run_window_test F4 5 "$pair" 1;fi
done
if [[ -f "$TRACE/rank11.f16" ]];then
    cp "$TRACE/rank11.f16" rank11.f16
    for pair in 128-jsonedit 512-guide 256-scene;do
        run_window_test R4 0 "$pair" 3
    done
fi
echo "FAR DONE $(date -Is)"
echo 0 > far11.mode
if test -e rank11.f16;then
    cmp "$TRACE/rank11.f16" rank11.f16
    mv rank11.f16 "$TRACE/rank11.used"
fi
if grep -q -e '--f0' "$tst/apc/client.py";then
    bash "$tst/f-apc.sh" > "$lab/F-apc.log" 2>&1
    grep 'H11 active selector' engine.log|tail -2
fi
echo "F-APC COMPLETE $(date -Is)"
