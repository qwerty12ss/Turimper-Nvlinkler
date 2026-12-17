#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${Y:?new empty private build directory}" "${E:?repository}" "${Z:?stopped H17 lab}"
test -d "$Y" && test -z "$(ls -A "$Y")"
test ! -e "$Z/../tp2-moe24-1217"
python=/opt/vllm-2080ti/venv/bin/python
bash rebuild.sh
bash build24.sh
"$python" -B tests/fresh23.py
"$python" -B tests/policy24.py
"$python" -B stage.py
mkdir "$Y/tasks"
cat >"$Y/tasks/01.task" <<'PY'
for test in ('pilot24','trial24','dualtrial','inspect24','eventtrial'):
    file=F/(test+'.py')
    exec(compile(file.read_text(),str(file),'exec'),globals())
# Reproduce the fixed mode of the archived independent series.
finish24(24001)
PY
echo end >"$Y/tasks/99.task"
"$python" -u -B runner.py initial.py >"$Y/server.log" 2>&1
grep -q 'success 01.started' "$Y/server.log"
"$python" -B diagnose.py
"$python" -B results24.py
"$python" -B crit24.py >data/crit24.log
"$python" -B hw_report.py
