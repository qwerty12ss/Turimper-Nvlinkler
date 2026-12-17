#!/bin/bash
set -euo pipefail
cd "$W"
echo "H22c short $(date -Is)"
bash shortc.sh c
echo "H22c agents $(date -Is)"
bash roundsc.sh
echo "profile c $(date -Is)"
bash client.sh profile_agents c 511 >runs/profilec.log 2>&1
