set -euo pipefail
cd "$W"
bash redo.sh
for tag in real1 code1; do
    echo "full trajectory replay $tag $(date -Is)"
    bash client.sh replay19 "$tag" "control${tag:0:1}" H15,WSP_11 >"runs/base-$tag.log" 2>&1
    order="1 2 4 6 7"
    if test "$tag" = code1;then order="7 6 4 2 1";fi
    for m in $order;do
        [[ ! -e cancel && ! -e "$E/STOP" ]] || exit 4
        H22_BITS=$m H22_PERIOD=128 bash client.sh replay19 "$tag" "d${m}${tag:0:1}" WSP_11 >"runs/d$m-$tag.log" 2>&1
        if grep -E 'KL_DIFF|OUTPUT_DIFF|APC_DIFF' "runs/d$m-$tag.log";then exit 2;fi
    done
done
