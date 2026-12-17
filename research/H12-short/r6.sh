#!/bin/bash
set -euo pipefail
[[ "$PWD" == "$er6" || "$PWD" == "$er7" || "$PWD" == "$er8" ]]
tag=r6
for mode in screen tune safety;do
   echo "$mode $(date -Is)"
   bash lab.sh -B "$home12/sixth.py" "$mode" "$tag"
done
bash lab.sh -B "$home12/check6.py" "$tag"
echo "LOCKED $(date -Is)"
if [[ -f "$home12/prehold.sh" && $(date +%s) -lt 1797395650 ]];then bash "$home12/prehold.sh";fi
echo "HOLDOUT $(date -Is)"
bash lab.sh -B "$home12/sixth.py" hold "$tag"
echo "HOLDOUT COMPLETE $(date -Is)"
if [[ -f "$home12/endurance.sh" ]];then bash "$home12/endurance.sh";fi
echo "R6 EXPERIMENTS COMPLETE $(date -Is)"
