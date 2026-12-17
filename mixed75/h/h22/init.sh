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
# The previous TP2 process can take a few seconds to release pinned pages.
for attempt in $(seq 1 30);do
    if test "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 90;then break;fi
    sleep 1
done
