#!/bin/bash
set -euo pipefail
cd "$home12"
[[ "$1" =~ ^round[6-9]$ ]]
d="$p/tp2-H12-$1-engine-1216"
bash base5.sh "$1"
python3 -B draftmath/ctx14/install.py "$d"
python3 -B kernels/stage4_install.py "$d" --stage pairmix
python3 -B hc/next/install.py "$d"
bash draft5.sh "$1"
python3 -B kernels/stage4_install.py "$d" --stage keep8
[[ -f "$d/STOP" ]]
echo "Prepared $d"
