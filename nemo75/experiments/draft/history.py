"""Estimate candidate recall using only language-independent ID statistics."""
from pathlib import Path
import numpy as np
import json
root=Path.home()/'.local/state/nemo75/prof'
out=[]
train=np.load(root/'probe_train.npy')
test=np.load(root/'probe_eval.npy')
h=np.bincount(train[:,4].astype(int),minlength=262144)
print('train distinct',np.count_nonzero(h))
for depth in (0,1):
    m=test[test[:,2]==depth]
    labels=m[:,4]
    ids,score,prior,*choices=np.split(m[:,12:],8,axis=1)
    ids=ids.astype(int)
    matched=ids==labels[:,None]
    history=np.zeros_like(ids,dtype=bool)
    for j,(row,cand) in enumerate(zip(m,ids)):
        prev=test[(test[:,0]==row[0])&(test[:,1]<row[1])]
        history[j]=np.isin(cand,np.r_[prev[:,4],prev[:,3],row[3]])
    def rate(accept):
        s=np.where(accept,score,-np.inf)
        tops=matched[np.arange(len(m)),np.argmax(s,axis=1)]&np.isfinite(s.max(1))
        return round(float(tops.mean()),5)
    for width,allowed in zip((8192,16384,32768),choices):
        for size in (0,4096,8192,16384):
            plain=(allowed>0)|(ids<size)
            row=dict(depth=depth,width=width,size=size,
                     static=rate(plain),past=rate(plain|history),
                     train=rate(plain|(h[ids]>0)),both=rate(plain|history|(h[ids]>0)))
            out.append(row)
            print(*row.values())
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2))
