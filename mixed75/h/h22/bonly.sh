#!/bin/bash
set -euo pipefail
cd "$W"
echo "H22b short $(date -Is)"
bash shortb.sh b
echo "H22b data $(date -Is)"
if [[ ! -e lab/traceb_ready ]];then
H22_BITS=56 H22_PERIOD=0 H22_SCOPE=single H22_SAMPLE=1 bash client.sh replay19 real1 traceb WSP_11 >runs/shadowb.log 2>&1
if grep -E 'KL_DIFF|OUTPUT_DIFF|APC_DIFF' runs/shadowb.log;then exit 2;fi
touch lab/traceb_ready
fi
bash rounds.sh
echo "profile b $(date -Is)"
bash client.sh profile_agents b 63 >runs/profileb.log 2>&1
