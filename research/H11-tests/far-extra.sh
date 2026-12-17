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
run_window_test F1 1 128-jsonedit 2
run_window_test F0 0 128-jsonedit 2
run_window_test F4 5 256-scene 1
run_window_test F2 2 256-scene 1
run_window_test F2 2 512-guide 1
run_window_test F4 5 512-guide 1
echo 0 > far11.mode
echo "F-EXTRA DONE $(date -Is)"
