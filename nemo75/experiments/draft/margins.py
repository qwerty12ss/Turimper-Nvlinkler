"""Estimate a usable expansion threshold from calibration tasks only."""
import json
from pathlib import Path
import math
rows=json.loads(Path(__file__).with_name('gap_train.json').read_text())
obs=[(m[0],n) for r in rows for m,n in r["features"]]
print(len(obs))
for l,r in zip([0,.25,.5,1,1.5,2,2.5,3,4,6,8,12],[.25,.5,1,1.5,2,2.5,3,4,6,8,12,math.inf]):
    g=[x for m,x in obs if l<=m<r]
    if g:print(l,len(g),round(sum(x>=2 for x in g)/len(g),3),round(sum(x>=3 for x in g)/len(g),3))
