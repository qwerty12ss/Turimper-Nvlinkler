"""Simulate union of common IDs and dynamic candidates at equal and unequal cost."""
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
        def rate(score):
            tops=matched[np.arange(len(m)),np.argmax(score,axis=1)]&np.isfinite(score.max(1))
            return round(float(tops.mean()),5)
        plain=rate(score)
        print(split,depth,len(m),plain)
        for width,allowed in zip((8192,16384,32768,65536),choices):
            for cut in (0,4096,8192,12288,16384,24576,32768):
                accept=(allowed>0)|(ids<cut)
                masked=np.where(accept,score,-np.inf)
                scale=[-.15,-.1,-.05,0,.05,.1]
                values=[rate(masked+a*prior) for a in scale]
                row=dict(split=split,depth=depth,n=len(m),top1=plain,width=width,common=cut,bias=scale,rate=values,
                         empty=int((~accept.any(1)).sum()))
                if width in (16384,32768) and cut in (0,8192,16384,32768):
                    print(width,cut,values[3],max(values),scale[np.argmax(values)])
                out.append(row)
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2))
