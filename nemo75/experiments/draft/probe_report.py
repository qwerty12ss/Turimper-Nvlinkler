"""Estimate local next-ID hit rate at a fixed prefix, not tokens per second."""
from pathlib import Path
import numpy as np
import json
root=Path.home()/'.local/state/nemo75/prof'
out=[]
for split in ('train','eval'):
    if not (root/('probe_'+split+'.npy')).exists():continue
    data=np.load(root/('probe_'+split+'.npy'))
    for depth in (0,1):
        m=data[data[:,2]==depth]
        labels=m[:,4]
        ids,score,prior,*choices=np.split(m[:,12:],8,axis=1)
        matched=ids==labels[:,None]
        assert np.isfinite(m).all()
        def rate(score):
            return round(float(matched[np.arange(len(m)),np.argmax(score,axis=1)].mean()),5)
        plain=rate(score)
        row=dict(split=split,depth=depth,n=len(m),actual=round(float(m[:,5].mean()),5),
            top1=plain,oracle_top2=round(float(matched[:,:2].any(1).mean()),5),
            oracle_top64=round(float(matched.any(1).mean()),5))
        print(split,depth,len(m),plain)
        row['policy']={}
        for width,allowed in zip((8192,16384,32768,65536,131072,262144),choices+[np.ones_like(score)]):
            masked=np.where(allowed,score,-np.inf)
            scale=[-.4,-.2,-.12,-.08,-.05,-.03,-.01,0,.01,.03,.05,.08,.12,.2,.4]
            values=[rate(masked+a*prior) for a in scale]
            row['policy'][width]=dict(bias=scale,rate=values,empty=int((~allowed.astype(bool).any(1)).sum()))
            print(width,values[7],max(values),scale[np.argmax(values)])
        out.append(row)
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2))
