#!/bin/bash
# Paired controls and reverse ordering for the two Turing cards.
# Run from nemo75 on an idle server started with --mtp-depth 5.
set -eu
dir="${TURIMPER_STATE:-$HOME/.local/state/nemo75}/schedule"
mkdir -p "$dir"
run_schedule_case() {
    local tag=$1
    ./env.sh experiments/draft/schedule.py "$@" >"$dir/$tag.log" 2>&1 || { tail -12 "$dir/$tag.log"; return 1; }
    tail -3 "$dir/$tag.log"
}
if [ "${1:-}" != --after-calibration ]; then
    run_schedule_case profile_short 3840 384 --ids 1 4 7 --caps 2 5 --profile
    run_schedule_case profile_jumbo 520192 512 --ids 3 --sweep
fi
caps=(2 3 4 5 -2 -3 -4 -5)
run_schedule_case schedule_python 520192 4096 --ids 3 --cached --caps "${caps[@]}"
run_schedule_case schedule_edits 520192 1024 --ids 5 4 --edited --caps "${caps[@]}"
run_schedule_case schedule_short 3840 512 --caps "${caps[@]}"
python3 experiments/draft/schedule_report.py schedule_python schedule_edits schedule_short
