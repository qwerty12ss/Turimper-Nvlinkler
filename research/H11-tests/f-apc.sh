#!/bin/bash
set -euo pipefail
cd "$eng"
[[ "$eng" == */tp2-H11-H11F-engine-1216 ]]
[[ ! -e STOP ]]
bash "$tst/far-extra.sh" > "$lab/F-extra.log" 2>&1
python3 - <<'PY'
from pathlib import Path
import json,tempfile,os
p=Path((Path(os.environ['lab'])/'private_path').read_text().strip())
assert p.parent==Path('/dev/shm') and p.name.startswith('tp2h11-') and p.is_dir()
d=tempfile.mkdtemp(dir=p,prefix='apc-')
for f,v in {'draft_mode':'3','draft_diag':'0','which6':'B','state/mode':'B','active7.json':json.dumps(dict(mode='L',meter=False,audit=False,path=d)),'audit_path':'','ceiling':'32','job':'apctest'}.items():Path(f).write_text(v)
PY
bash lab.sh -B "$tst/apc/client.py" --f0
echo "APC DONE $(date -Is)"
bash lab.sh -B "$tst/apc/controls.py" > "$lab/F-direct.log" 2>&1
