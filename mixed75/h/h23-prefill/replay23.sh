#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${Y:?new empty private build directory}" "${E:?repository}" "${Z:?stopped H17 lab}"
test -d "$Y" && test -z "$(ls -A "$Y")"
test ! -e "$Z/../tp2-prefill23-1217"
python=/opt/vllm-2080ti/venv/bin/python
bash rebuild.sh
"$python" -B tests/fresh23.py
"$python" -B tests/policy23.py
"$python" -B stage.py
mkdir "$Y/tasks"
echo "exec(compile((F/'campaign.py').read_text(),'campaign.py','exec'),globals())" >"$Y/tasks/01.task"
echo end >"$Y/tasks/99.task"
"$python" -u -B runner.py initial.py >"$Y/server.log" 2>&1
grep -q 'success 01.started' "$Y/server.log"
"$python" -B diagnose.py
"$python" -B results23.py
"$python" -B hw_report.py
