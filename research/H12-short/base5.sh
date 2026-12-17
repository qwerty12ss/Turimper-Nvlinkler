#!/bin/bash
set -euo pipefail
dst="$p/tp2-H12-$1-engine-1216"
[[ "$1" =~ ^round[5-9]$ && ! -e "$dst" ]]
bash build-next.sh "$1" r4 later
python3 -B draftmath/installtransport.py "$dst" --undo
python3 -B draftmath/compact/installtransport.py "$dst"
python3 -B hc/fixed/install.py "$dst"
python3 -B kernels/stage3_install.py "$dst" --stage combine
echo "Ready for selected enhancements $1"
