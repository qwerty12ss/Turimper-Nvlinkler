"""Compare first logits and K7-committed logits on the same token prefix. No artificial truncation in generation."""
import numpy as np,sys,json,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
raw=Path((H.parent/'root').read_text().strip())
def exact(a,b):
    return a.dtype==b.dtype and np.array_equal(a.view(np.uint8),b.view(np.uint8))
def load(folder):
    ids=np.array(json.loads((folder/'ids.json').read_text()),dtype=np.int32)
    first=np.load(folder/'first.npy').reshape(1,-1)
    assert first.shape[1]==248320
    a,b=[np.memmap(folder/f'{i}.raw',dtype=np.float16,mode='r').reshape(-1,124160) for i in [0,1]]
    assert len(a)==len(b) and (folder/'0.lengths').read_bytes()==(folder/'1.lengths').read_bytes()
    assert sum((folder/'0.lengths').read_bytes())==len(a)
    return ids,first,a,b
def compare(ref,cur):
    x,p,a,b=load(raw/ref); y,q,c,d=load(raw/cur)
    n=min(len(x),len(y))
    common=next((i for i in range(n) if x[i]!=y[i]),n)
    limit=min(n,common+1,len(a)+1,len(c)+1)
    kl=[];bad=0;bits=0;diff=0;absmax=0.0;argchange=0
    def add(t,u,ix):
        nonlocal bits,bad,diff,absmax,argchange
        assert t.shape==u.shape
        # Exact argmax is preserved by widening finite FP16 to FP32.
        # Avoid iterating the entire vocabulary twice if bytes coincide.
        same=exact(t,u)
        f=t.astype(np.float32,copy=False)
        assert np.isfinite(f).all()
        left=f.argmax(1)
        if same:
            right=left
        else:
            g=u.astype(np.float32,copy=False)
            assert np.isfinite(g).all()
            right=g.argmax(1)
        bad+=int(np.sum(left!=x[ix:ix+len(t)]))+int(np.sum(right!=y[ix:ix+len(t)]))
        argchange+=int(np.sum(left!=right))
        if same:
            bits+=len(t);kl.extend([0.0]*len(t));return
        for l,r in zip(t,u):
            if exact(l,r):
                bits+=1;kl.append(0.0);continue
            diff+=int(np.sum(l!=r))
            l=l.astype('f8');r=r.astype('f8')
            absmax=max(absmax,float(np.abs(l-r).max()))
            def norm(z):
                z=z-z.max();return z-np.log(np.exp(z).sum())
            j,k=norm(l),norm(r)
            kl.append(max(0.,float(np.sum(np.exp(j)*(j-k)))))
    add(p,q,0)
    for i in range(0,limit-1,16):
        s=slice(i,min(i+16,limit-1))
        add(np.hstack((a[s],b[s])),np.hstack((c[s],d[s])),i+1)
    return dict(ref=ref,variant=cur,n=len(x),m=len(y),common=common,positions=len(kl),same_bits=bits,bad_argmax=bad,changed_ids=argchange,changed_logits=diff,max_abs=absmax,mean=float(np.mean(kl)),p95=float(np.percentile(kl,95)),max=max(kl))
if __name__=='__main__':
    refs={}
    for name in sys.argv[1:]:
        for row in map(json.loads,(H/'results'/name/'results.jsonl').read_text().splitlines()):
            if row['phase']!='audit':continue
            t=row['tag']
            k=row['k'],row['case'],row['cached']
            ref=refs.setdefault(k,t)
            print(json.dumps(compare(ref,t)),flush=True)
