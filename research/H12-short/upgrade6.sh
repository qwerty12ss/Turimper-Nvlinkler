#!/bin/bash
set -euo pipefail
cd "$home12"
[[ "$1" =~ ^round[6-8]$ ]]
d="$p/tp2-H12-$1-engine-1216"
[[ -e "$d/STOP" && -e "$er5/STOP" && -f "$d/hcfast.py" ]]
python3 -B policy/final/install21.py "$d"
python3 -B kernels/slot5_install.py "$d"
python3 -B draftmath/lens15/install.py "$d"
python3 -B draftmath/static15/install.py "$d"
if [[ "$2" = scale ]];then python3 -B draftmath/scale16/install.py "$d";fi
echo "Upgraded $d"
