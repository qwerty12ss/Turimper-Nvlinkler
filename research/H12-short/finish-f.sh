#!/bin/bash
set -eu
cd "$ef"
[[ "$ef" == */tp2-H11-H11F-engine-1216 ]]
for i in {1..380};do
 if [[ -f "$home12/runs/short-rank/done" ]];then break;fi
 if grep -q 'Error:' "$h12/short-rank.log";then exit 2;fi
 sleep 1
done
test -f "$home12/runs/short-rank/done"
sleep 2
trap 'touch STOP; touch "$lab/endwatch"' EXIT
[[ ! -e STOP && ! -e rank11.f16 ]]
if test -e "$lab/endwatch";then mv "$lab/endwatch" "$h12/F-previous";fi
export eng="$ef"
"$py" "$tst/watch.py" > "$h12/watch-f.log" 2>&1 &
date
bash lab.sh -B "$home12/brief.py" far-small color,review base,fg4,fg8,fg16 1 > "$h12/far-small.log" 2>&1
date
echo 0 > far11.mode
bash lab.sh -B "$tst/apc/client.py" --f0 > "$h12/apc.log" 2>&1
bash lab.sh -B "$tst/apc/controls.py" > "$h12/direct.log" 2>&1
date
