#!/bin/bash
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")" && pwd)
cd "$D"
: "${X:?private lab required}"
: "${H:?private lab required}"
CUDA=${CUDA:-/usr/local/cuda-13.0}
python3 -B schedule.py "$X"
g++ -O3 -std=c++17 -fopenmp -Wall -Wextra -Werror -I"$CUDA/include" traffic.cpp -L"$CUDA/lib64" -Wl,-rpath,"$CUDA/lib64" -lcudart -o traffic
cd "$X"
exec 7>"$H/cardlock"
flock -n 7
test -f STOP
old="$D/last-stop-$$"
mv STOP "$old"
trap 'mv "$old" STOP' EXIT
bash lab.sh -B gate.py "$D/run_traffic.py"
