"""Accounting on a frozen tree, no training or inference. Only one replacement at equal K."""
import os,numpy as np,csv,json
from pathlib import Path
from collections import Counter,defaultdict
r=Path(os.environ['R'])
res=defaultdict(Counter)
for fn in sorted(r.glob('*-*-*-18/r0.npz')):
    split,_,task,_=fn.parent.name.split('-')
    if task in ('fox','ledger'):continue
    z=np.array(json.loads((fn.parent/'ids.json').read_text()),dtype=np.int32)
    raw=np.load(fn)
    t,c,p,score,ids,goals=[raw[k] for k in ('tree','count','path','scores','candidates','target')]
    c=c[:,0];off=c.cumsum()-c
    ix=np.flatnonzero(off+7<len(z));j=c[ix]-1;u=p[ix,j]
    assert np.all(t[ix,u,9]==j)
    assert np.all(t[ix,7,12]==0)
    assert np.all((u==7)==np.any((p[ix]==7)&(np.arange(8)<c[ix,None]),axis=1))
    seen=u==7
    mask=(u!=7)&(t[ix,u,12]==0)&(j<7)
    assert np.all(j[mask]>0)
    rr=ix[mask];jj=j[mask];uu=u[mask]
    k=t[rr,uu,11]
    sub=ids[rr,jj-1,k]!=t[rr,uu,10]
    pred=score[rr,jj,np.where(sub,0,k)].argmax(1)
    target=goals[rr,uu]
    assert np.all(target==z[off[rr]+jj+1])
    top1=np.zeros(len(ix),bool);top1[mask]=ids[rr,jj,pred]==target
    inside=np.zeros(len(ix),bool);inside[mask]=(ids[rr,jj]==target[:,None]).any(axis=1)
    for col,name in [(None,'all'),(None,split),(None,task),(9,'depth'),(13,'ordinal')]:
        for v in ([None] if col is None else np.unique(t[ix,7,col])):
            select=np.ones(len(ix),bool) if col is None else t[ix,7,col]==v
            b=res[name if col is None else name+str(v)]
            for label,x in [('count',select),('loss',seen),('leaf',mask),('possible_raw1',top1),('possible_16',inside)]:
                b[label]+=int((select&x).sum())
with open('data/last_slot.csv','w') as f:
    cols=['group','count','loss','leaf','possible_raw1','possible_16','net1_cap','net16_cap']
    writer=csv.DictWriter(f,fieldnames=cols,lineterminator='\n');writer.writeheader()
    for k,b in res.items():writer.writerow(dict(group=k,**b,net1_cap=b['possible_raw1']-b['loss'],net16_cap=b['possible_16']-b['loss']))
assert res['all']['possible_raw1']==1498 and res['all']['possible_16']==3008 and res['all']['count']==18737
