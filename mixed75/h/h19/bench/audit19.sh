set -eu
cd "$F"
export H19_MASK="$1"
bash client.sh monitor19 >profile.log 2>&1
for cohort in real1 code1; do
    suffix=au
    test "$cohort" = real1 || suffix=ac
    bash client.sh replay19 "$cohort" "$suffix" "H15,WSP_$1,WSP_63" audit
    python3 -B - "$suffix" "$1" <<'PY'
import os,json,sys
from pathlib import Path
suffix=sys.argv[1]
F=Path.cwd()
tmp=Path((F/'root').read_text().strip())
assert tmp.parent==Path('/dev/shm') and tmp.name.startswith('tp219.')
for arm in ['H15','WSP_'+sys.argv[2],'WSP_63']:
    name=suffix+arm
    rs=(F/'results'/(name+'.jsonl')).read_text().splitlines()
    if arm!='H15':
        audits=list(map(json.loads,(F/'results'/(name+'.kl')).read_text().splitlines()))
        assert len(audits)==len(rs)
        assert all(r['same_bits']==r['positions']==r['n']==r['m']==r['common'] and not r['bad_argmax'] and not r['max'] for r in audits)
        print('ALL EXACT',name,len(audits),sum(r['positions'] for r in audits))
for arm in ['H15','WSP_'+sys.argv[2],'WSP_63']:
    for path in tmp.glob(suffix+arm+'-[0-9][0-9][0-9]'):
        for i in [0,1]:(path/f'{i}.raw').unlink(missing_ok=True)
PY
done
