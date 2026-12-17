"""CPU: equivalence of top-k ordering on finite nonnegative scores. No GPU timing."""
import numpy as np
from pathlib import Path
import csv
K=512

def keys(x):
    assert x.dtype==np.float32 and np.isfinite(x).all() and (x>=0).all()
    # Canonicalize signed zero as in pre9.cu
    h=np.where(x>0,x,np.float32(0)).view(np.uint32).astype(np.uint64)
    return (h<<32)|(0xffffffff-np.arange(len(x),dtype=np.uint64))

def top(p):
    if len(p)<=K:return p
    return np.partition(p, len(p)-K)[-K:]

def decode(p):
    out=np.full(K,-1,np.int32)
    out[:len(p)]=np.sort((0xffffffff-(p&0xffffffff)).astype(np.int32))
    return out

def gold(x):
    ids=np.arange(len(x),dtype=np.int32)
    idx=np.lexsort((ids,-x))[:K]
    return np.pad(np.sort(idx),(0,K-len(idx)),constant_values=-1)

def check(x):
    baseline=gold(x)
    p=keys(x)
    for width in (576,4096,8192):
        running=np.empty(0,np.uint64)
        for start in range(0,len(p),width):
            running=top(np.r_[running,top(p[start:start+width])])
        np.testing.assert_array_equal(baseline,decode(running))
    odd=(np.arange(len(p))//576)%2==1
    np.testing.assert_array_equal(baseline,decode(top(np.r_[top(p[odd]),top(p[~odd])])))
    # Exercise exact sampled lower bound, boundary ties, insufficient and excess candidates
    subset=p[::max(1,len(x)//2048)]
    bound=top(subset).min() if len(subset)>=K else np.uint64(0)
    outcomes=[]
    for cut in [bound, np.uint64(0),np.uint64(2**64-1),np.uint64((int(bound)>>32)<<32)]:
        pool=p[p>=cut]
        if len(p)<=K: tag='small'
        elif len(pool)<K:tag='under'
        elif len(pool)>2048:tag='over'
        else:tag='ok'
        result=decode(top(pool if tag=='ok' else p))
        np.testing.assert_array_equal(result,baseline)
        outcomes.append(tag)
    return outcomes

if __name__=='__main__':
    rng=np.random.default_rng(20261215)
    records=[]
    for n in (0,1,5,511,512,513,575,576,577,2047,2048,2049,4095,4096,4097,32768,65536,131072,131073):
        for kind,x in enumerate((np.zeros(n,np.float32),np.ones(n,np.float32),
            rng.integers(0,20,size=n).astype(np.float32),rng.random(n,dtype=np.float32),
            np.arange(n,dtype=np.float32),np.arange(n,dtype=np.float32)[::-1],
            np.resize(np.array([-0.,0.,1.,np.nextafter(np.float32(1.),np.float32(2.)),2.],np.float32),n))):
            a,b,c,d=check(x)
            records.append(dict(n=n,kind=kind,subset=a,low=b,high=c,cut_tie=d))
    with open(Path(__file__).with_suffix('.csv'),'w') as f:
        out=csv.DictWriter(f, fieldnames=records[0].keys());out.writeheader();out.writerows(records)
    print(f'{len(records)} rows x 8 tests, all indices and order matched')
