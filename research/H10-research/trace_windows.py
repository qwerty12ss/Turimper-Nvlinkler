"""CPU, time intervals for full physical ticks. Use a copy of the archived H9 common.py."""
from pathlib import Path
import os,sys,csv
import numpy as np
root=Path(os.environ["TRACE9"]).resolve()
os.environ.update(lab=str(root),f=str(root),tmp=str(root),src=str(root.parent))
sys.path.insert(0,str(root))
from common import get,save,stage_map,labels
def union(a,b):
    if not len(a):return 0
    return (b-np.maximum(a,np.r_[a[0],np.maximum.accumulate(b)[:-1]])).clip(min=0).sum()
def summary(x):
    return [round(float(y),6) for y in (np.mean(x),np.median(x),np.percentile(x,95))]
stats=[];windows=[]
for k in (128,256,512):
 for r in range(2):
    _,info,_,_,names,ids,a,b,tags,ticks,h,m=get(k,r)
    assert 'dropped=0 invalid=0' in info and 'alloc_fail_process=0' in info
    raw=np.flatnonzero(tags>=0)
    assert len(ticks)==len(h)+1 and np.array_equal(tags[raw],m[:,1])
    stages=stage_map(tags[raw])
    stage=stages[np.searchsorted(raw,np.arange(len(ids)),side='right')-1]
    verify=stage==labels.index("verify")
    def select(fn):
        test=np.zeros(max(names)+1,dtype=bool)
        for i,name in names.items():test[i]=fn(name)
        return test[ids]
    sets={'lm':verify & select(lambda s:'cutlass' in s and 'gemm' in s),
          'reduce':verify & select(lambda s:s in ('reduce1','reduce2')),
          'pair_ag':verify & select(lambda s:'AllGather' in s),
          'finish':verify & select(lambda s:s=='finishDelta'),
          'nccl':select(lambda s:'ncclDevKernel' in s)}
    sets.update({s:stage==labels.index(s) for s in ('GDN','QSA','DFlash','HC','TP','MoE','cache','PLE','verify','setup','commit','candidates','tail')})
    pp=int(h[:,0].sum())
    for ph,lo,hi in [('pp',0,pp),('dec',pp,len(h))]:
        batch=[]
        for wi in range(lo,hi):
            i,j=ticks[wi:wi+2]
            # Detect any activity from previous tick crossing this tick and handle it.
            left=i
            if i and b[max(0,i-5000):i].max(initial=0)>a[i]:
                left=int(np.flatnonzero(b[:i]>a[i]).min())
            aa=a[left:j].clip(min=a[i]);bb=b[left:j].clip(min=a[i],max=a[j])
            active=(tags[left:j]<0)&(bb>aa)
            A,B=aa[active],bb[active]
            U=union(A,B)
            row=dict(k=k,gpu=r+3,phase=ph,step=wi-lo,ms=(a[j]-a[i])/1e6,busy_no_tags=U/1e6)
            for key,sel in sets.items():
                inc=sel[left:j][active]
                if ph=='dec' and key=='lm':assert inc.sum()==1
                ns=(B[inc]-A[inc]).sum()
                x=U-union(A[~inc],B[~inc]) if ns else 0
                assert 0<=x<=ns
                row[key+'_sum']=ns/1e6
                row[key+'_solo']=x/1e6
            batch.append(row)
        windows+=batch
        for key in sets:
            su=[q[key+'_sum'] for q in batch];so=[q[key+'_solo'] for q in batch]
            if not max(su):continue
            stats.append(dict(k=k,gpu=3+r,phase=ph,group=key,n=len(batch),sum_ms=summary(su)[0],solo_ms=summary(so)[0],p50_solo=summary(so)[1],p95_solo=summary(so)[2]))
        print(k,r,ph,len(batch),flush=True)
save('intervals.csv',stats)
save('interval_steps.csv',windows)
