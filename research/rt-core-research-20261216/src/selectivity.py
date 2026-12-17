"""Offline diagnostic only. Reads ephemeral traces. Does not output states or token IDs."""
import csv, json
from pathlib import Path
import numpy as np

repo = Path(__file__).resolve().parents[1]
root = Path((repo.parent/'H17-draft/root').read_text().strip())
def save(name, rows):
    with (repo/'data'/name).open('w') as f:
        w=csv.DictWriter(f, fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def check(path):
    d=np.load(path/'r0.npz')
    out=np.asarray(json.loads((path/'ids.json').read_text()))
    pos=d['path']
    mask=np.arange(8)<d['count']
    assert np.array_equal(np.take_along_axis(d['ids'],pos,1)[mask][:len(out)],out)
    assert np.array_equal(np.take_along_axis(d['target'],pos,1)[mask][:len(out)-1],out[1:])
    x=d['hidden'][:,0].astype('d')
    assert x.shape==(len(pos),2048) and np.isfinite(x).all()
    return x, len(out)

short=[]
for k in (128,256,512):
    a,b=sorted(root.glob(f'f{k}-*-fox-18'))
    x,n=check(a)
    y,m=check(b)
    assert n==m
    short.append(dict(k=k,windows=len(x),tokens=n,ids_repeat=(a/'ids.json').read_bytes()==(b/'ids.json').read_bytes(),
                      hidden0_repeat=x.tobytes()==y.tobytes()))
save('checks.csv',short)

rows=[]
for group in ('train','test','hold'):
    for path in sorted(root.glob(group+'-*-*-18')):
        x,n=check(path)
        # Exclude last extra launch and tail, where replay may not have 7 targets.
        d=np.load(path/'r0.npz')
        c=d['count'].ravel()
        x=x[np.cumsum(c)-c+7<n]
        if len(x)<=512:
            print('too short',path.name,len(x))
            continue
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        a=x[:512]-x[:512].mean(0)
        var=(a*a).sum(0)
        _,u=np.linalg.eigh(a@a.T)
        q=np.linalg.qr(a.T@u[:,-32:][:,::-1])[0]
        ys={'var3':x[:,var.argsort()[-3:]],'pc3':x@q[:,:3],'pc32':x@q}
        # Causal earlier 512. The 4th neighbour radius is privileged, never used for drafting.
        ids=np.arange(512,len(x))
        rad=[]
        for start in range(512,len(x),128):
            b=x[start:start+128]
            mat=b@x[start-512:start+len(b)].T
            sims=mat[np.arange(len(b))[:,None],np.arange(len(b))[:,None]+np.arange(512)]
            rad.extend(np.maximum(0,2-2*np.partition(sims,-4)[:,-4]))
        rad=np.asarray(rad)
        for label,y in ys.items():
            kept=np.zeros(3,np.int64)
            recall=0
            rv=np.sqrt(np.maximum(0,1-(y*y).sum(1)))
            for i in range(0,len(ids),64):
                t=ids[i:i+64]
                prev=t[:,None]-np.arange(1,513)
                diff=y[t,None]-y[prev]
                box=np.max(np.abs(diff),axis=2)**2
                ball=np.einsum('ijk,ijk->ij',diff,diff)
                ub=ball+(rv[t,None]-rv[prev])**2
                lim=rad[i:i+64,None]+1.e-10
                kept+=np.array([(s<=lim).sum() for s in (box,ball,ub)])
                assert np.all((ub<=lim).sum(1)>=4)
            rows.append(dict(group=group,case=path.name.split('-')[2],method=label,queries=len(ids),pairs=512*len(ids),
                        mean_cos4=round(1-rad.mean()/2,6),box=int(kept[0]),ball=int(kept[1]),residual=int(kept[2])))
            print(rows[-1],flush=True)
save('selectivity.csv',rows)
