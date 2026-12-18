#!/bin/bash
# Run only with an already warmed local Nano service. No weight resets between requests.
set -eu
cd "$(dirname "$0")/../.."
state=${TURIMPER_STATE:-$HOME/.local/state/nemo75}
test "$(../turimper status nano | python3 -c 'import json,sys; print(json.load(sys.stdin)["state"])')" = ready
echo "checking 262143+1 and reset $(date +%T)"
python3 test_live.py > results/live_final.json
echo "checking CPU and target $(date +%T)"
../turimper bench nano > results/bench_final.json
cp "$state/benchmark_tp2.json" results/benchmark_final.json
echo "long questions $(date +%T)"
./env.sh experiments/profile/live.py cli_full 258048 130304 32000 3328 --full
echo "matrix $(date +%T)"
./env.sh experiments/profile/live.py cli_matrix 256 1024 1337 2048 3840
python3 experiments/profile/summary_live.py experiments/profile/{cli_full,cli_matrix}.json
