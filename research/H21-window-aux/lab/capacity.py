from pathlib import Path
import numpy as np,sys,os,csv
F=Path(os.environ['F'])
sys.path.insert(0,os.environ['K'])
import cache_cpu as C
seed0=[list(i) for i in C.SEED]
def setup(n):
 for i in range(1,39):
    extra=sorted(set(np.flatnonzero(C.FMTS[i]<0).tolist())-set(seed0[i]))
    C.SEED[i]=seed0[i]+extra[:n]
    C.SLOTS[i]=len(C.SEED[i])
 assert np.all(((C.SLOTS+63)//64)*64==C.ROUND)
 return int(C.SLOTS.sum())-6912
def walk(x):
 meta=C.seed();s=meta.copy();m=[];p=[]
 for a in x:
    u,y=C.step(meta,a);m.append(u);p.append(y)
 return s,meta,np.array(m),np.array(p)
if __name__=='__main__':
 rows=[]
 for k in (128,256,512):
    seq=np.load(C.PERF/f'tp2-sm75-1213/T{k}/routes.npy').astype('i4')
    for n in (0,2,4,6):
        extra=setup(n)
        _,_,a,_=walk(seq)
        vals=a[:,1:39].sum(1)
        if not n:base=vals.copy()
        if n==6:assert not vals.any()
        rec=dict(k=k,windows=len(seq),extra=extra,mib=1.5*extra,misses=int(vals.sum()),nonzero=int((vals>0).sum()),first16=int(vals[:16].sum()),last16=int(vals[-16:].sum()),mean_misses=round(float(vals.mean()),5),delta_mib=round((base.sum()-vals.sum())*1.5234375/len(seq),5))
        rows.append(rec);print(rec,flush=True)
 with open(F/'data/capacity-cpu.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
