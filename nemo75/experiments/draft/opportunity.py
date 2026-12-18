"""Upper bound from recovering the next-best block, before paying for an extra row."""
from pathlib import Path
from statistics import mean
import json
d=json.loads(Path(__file__).with_suffix('.json').read_text())
for name,rows in [('0',d[:1]),('all',d)]:
    obs=[o for r in rows for o in r['obs']]
    print(name,len(obs),[round(mean(r[4] for r in obs if r[2]==depth),3) for depth in (1,2)])
    for lo,hi in zip([0,.25,.5,1,1.5,2,2.5,4,8],[.25,.5,1,1.5,2,2.5,4,8,1e10]):
        g=[r for r in obs if lo<=r[0]<hi]
        if not g:continue
        print(lo,len(g),round(mean(r[1]>=1 for r in g),3),round(mean(r[3] for r in g),3))
