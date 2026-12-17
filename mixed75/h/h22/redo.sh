set -euo pipefail
cd "$W"
for file in data/short*.csv;do cp -n "$file" "data/v1-${file##*/}";done
for k in 128 256 512;do
    [[ ! -e "results/v$k/done" ]] || continue
    plan='18:clean:fox,18:live311carrywin:fox,18:live311carrywindeep1:fox,18:live311carrywindeep2:fox,18:live311carrywindeep4:fox,18:live311carrywindeep6:fox,18:live311carrywindeep7:fox,18:live311carrywindeep7:fox,18:audit:fox'
    for m in 1 2 4 6 7 7;do plan+=",18:live311carrywindeep${m}audit:fox";done
    bash client.sh short19 "v$k" "$k" "$plan" --new >"runs/repeat$k.log" 2>&1
    python3 -B check_short.py v
done
