#!/bin/bash
set -euo pipefail
[[ "$PWD" == "$er9" && -e "$eng10/STOP" ]]
for f in tree7.so hcfast.py d7.py .build/site/vllm/v1/attention/ops/triton_unified_attention.py;do cmp "$eng10/$f" "$f";done
names=$(cd "$home12";python3 -B -c "from jobs import *; from diverse import mixed; print(','.join(list(extra) + list(more) + list(edits) + list(mixed)))")
bash lab.sh -B "$home12/h10-short.py" h10-short "sql,artword,color,trail,review,hash,pylist,text,cost,graph,html,log,$names" base 1 > "$h12/h10-short.log" 2>&1
echo "H10 SHORT done $(date -Is)"
bash lab.sh -B "$home12/h10-short.py" h10-events color,pylist,trail,review base_meter 1 > "$h12/h10-events.log" 2>&1
echo "H10 CUDA EVENTS done $(date -Is)"
