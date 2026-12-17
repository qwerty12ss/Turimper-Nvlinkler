#!/bin/bash
set -euo pipefail
umask 077
cd "$Z"
test -e STOP
test "${Z##*/}" = tp2-H14-accept-engine-1216
exec 8>"$L/start.lock"
flock -n 8
python3 -B - <<'PY'
import os,secrets,json
from pathlib import Path
p=Path('state')/'h14-signing-key'
tmp=p.with_suffix('.next')
with tmp.open('xb') as f:f.write(secrets.token_bytes(32))
tmp.chmod(0o600)
tmp.replace(p)
Path('mode13').write_text(json.dumps(dict(mode=2,variant=10,quick=True,duo=True,fast_plan=True,trace=False,verify=False,q14='01',hc14=2,gdn14='packed')))
Path('active7.json').write_text(json.dumps(dict(mode='L',meter=False,audit=False)))
for k,v in {'draft_mode':'3','draft_diag':'0','which6':'V','job':'h14-init','policy12':'138','audit_path':'','state/mode':'B'}.items():Path(k).write_text(v)
PY
if [[ -f engine.log ]];then mv engine.log "$L/boot-$(date +%H%M%S).log";fi
X="$Z" bash "$H/start.sh"
