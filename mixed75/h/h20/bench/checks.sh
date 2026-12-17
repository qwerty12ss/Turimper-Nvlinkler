set -eu
cd "$F"
for k in 128 256 512;do
    test ! -f "results/s$k/done" || continue
    plan='18:clean:fox,18:live000:fox,18:live311carrywin:fox'
    for m in 2 4 8 16 32 2 8;do plan+=",18:live311carrywinpool${m}:fox";done
    plan+=',18:audit:fox'
    for m in 2 4 8 16 32;do plan+=",18:live311carrywinpool${m}audit:fox";done
    bash client.sh short19 "s$k" "$k" "$plan" --new
    python3 -B validate.py
done
bash client.sh live18 real1 >real1.log 2>&1
bash client.sh holdout code1 >code1.log 2>&1
bash agents.sh
