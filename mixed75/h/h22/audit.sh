#!/bin/bash
# Paired full-vocabulary H15 vs trained agent. Clean the raw control only after exact KL and token match.
set -euo pipefail
cd "$W"
prefix=$1
for tag in real1 code1; do
    suffix="${prefix}${tag:0:1}"
    test ! -f "$E/STOP"
    test ! -f cancel
    [[ $(df -B1 --output=avail /dev/shm|tail -1) -gt 22000000000 ]]
    bash client.sh replay19 "$tag" "$suffix" H15,WSP_11 audit >"runs/$suffix-accuracy.log" 2>&1
    if grep -E 'KL_DIFF|OUTPUT_DIFF|APC_DIFF' "runs/$suffix-accuracy.log";then exit 2;fi
    python3 -B - "$suffix" "$tag" <<'PY'
from summary import *
prefix,trace=sys.argv[1:3]
ctrl=validated(trace,prefix+'H15')
trained=validated(trace,prefix+'WSP_11')
raw=Path(Path('root').read_text().strip())
assert raw.resolve()==raw and raw.parent==Path('/dev/shm') and raw.name.startswith('tp222.')
checks=[json.loads(line) for line in open(D/'results'/(prefix+'WSP_11.kl'))]
assert len(checks)==len(ctrl)==len(trained)
for x,y,c in zip(ctrl,trained,checks):
    assert x['tag']==c['ref'] and y['tag']==c['variant']
    assert c['n']==c['m']==c['common']==c['positions']==c['same_bits']==x['generated'] and not c['bad_argmax'] and not c['max']
write(prefix+'-agent-kl.csv',checks)
for x in ctrl:
    for name in ('0.raw','1.raw'):
        path=raw/x['tag']/name
        assert path.resolve()==path and path.parent.parent==raw
        path.unlink()
print('agent verified',prefix,len(ctrl),sum(c['positions']for c in checks))
PY
done
