"""Independent old H9 held-out check of local boundary fitting. Fixed reachable parents only."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np,sys,json,csv,hashlib
D=Path(__file__).parent.resolve()
B=D.parents[1]/'qwen4-35b-sm75-tp2-20261204/performance/tp2-H10-lab-1215/draft'
sys.path.insert(0,str(B))
import fit as legacy

def boundary(blocks):
    # For each true edge, compare with the n-th strongest *other* edge.
    # This is the alternative that exchanges places at fixed child quota n.
    x=np.concatenate(blocks)
    result=legacy.estimate(blocks)[0]
    weight=np.concatenate([np.full(len(b),min(1.0,2048./len(b))) for b in blocks])
    for side in range(2):
        take=(x[:,1]>=0)&(x[:,2]>=1)&((x[:,0].astype(int)//4)%2==side)
        t=x[take];y=t[:,1].astype(int);n=t[:,2].astype(int)
        data=np.stack([t[:,4:20],t[:,20:36]],2)
        ix=np.arange(len(t));w=weight[take]
        coef=np.zeros(2,dtype='f8')
        for _ in range(10):
            # Piecewise boundary recomputed after each update.
            logits=data@([1.,0.]+coef)
            logits[ix,y]=-np.inf
            competitor=np.argsort(-logits,axis=1,kind='stable')[ix,n-1]
            d=data[ix,y]-data[ix,competitor]
            margin=d@([1.,0.]+coef)
            prob=1/(1+np.exp(np.clip(margin,-80,80)))
            score=d.T@(prob*w)-48*coef
            H=(d.T*(w*prob*(1-prob)))@d+48*np.eye(2)
            coef=np.clip(coef+.5*np.linalg.solve(H,score),-.25,.25)
        result[56+2*side:58+2*side]=.5*coef
    return result
def test(t,b):
    y,n,a=t[:,1:4].astype(int).T
    c=b[56:].reshape(2,2)[t[:,0].astype(int)//4%2]
    s=t[:,4:20]*(1+c[:,0,None])+t[:,20:36]*c[:,1,None]
    z=s[np.arange(len(y)),y][:,None]
    rank=((s>z)|((s==z)&(np.arange(16)[None]<y[:,None]))).sum(1)
    verdict=((rank<n)&(y>=0)).astype(int)
    return dict(rows=len(y),previous=int(a.sum()),new=int(verdict.sum()),gain=int((verdict>a).sum()),
                lost=int((verdict<a).sum()),net=int(verdict.sum()-a.sum()))
if __name__=='__main__':
    data={n:legacy.read(B/(n+'.npy')) for n in ('128-art','128-guide','256-print')}
    rows=[]
    for hold in data:
        train=[v for k,v in data.items() if k!=hold]
        row=data[hold]
        variants={'original':np.zeros(60),'localCE':legacy.estimate(train)[0],'boundary':boundary(train)}
        for name,f in variants.items():
            score=test(row,f)
            if name=='original':assert score['gain']==score['lost']==0
            rows.append(dict(hold=hold,method=name,**score))
    with (D/'h9-heldout.csv').open('w',newline='') as fp:
        out=csv.DictWriter(fp,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    b=boundary(list(data.values()))
    assert np.isfinite(b).all()
    b.tofile(D/'boundary-legacy.bin')
    print(hashlib.sha256(b.tobytes()).hexdigest())

