#!/bin/bash
set -euo pipefail
cd "$eng"
[[ "$eng" == */tp2-H11-tests-engine-1216 ]]
[[ -e STOP && ! -e "$h12/STOP" ]]
[[ $(date +%s) -lt 1797396870 ]]
exec 7>"$h12/cardlock"
flock -n 7
mv STOP "$h12/stop-micro"
trap 'touch STOP' EXIT
if [[ "$1" = raw ]];then shift;tool="$1";shift;[[ "$tool" =~ ^[a-z0-9_]+/([a-z0-9_]+/)?[a-z_0-9]+.py$ ]];bash lab.sh gate.py "$home12/$tool" "$@";else bash lab.sh gate.py "$home12/microrun.py" "$@";fi
