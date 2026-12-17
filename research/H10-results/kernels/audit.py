from pathlib import Path
import numpy as np,json,hashlib,sys,csv
import os
tmp=Path(Path('private_path').read_text().strip())
def setup(k,arm,d='audit'):
    rel=Path(d)/f'{k}-core-{arm}'
    folder=Path('results')/rel
    data=json.loads((folder/'verified.json').read_text())
    sha=(folder/(data['task']+'.hashes')).read_bytes()
    m=json.loads((folder/(data['task']+'.json')).read_text())
    loc=tmp/rel
    sizes=[(loc/f'{i}.lengths').read_bytes() for i in [0,1]]
    assert sizes[0]==sizes[1]
    n=sum(sizes[0])
    rows=[np.memmap(loc/f'{i}.raw',dtype='<f2',mode='r').reshape(-1,124160) for i in [0,1]]
    assert all(len(a)==n for a in rows)
    assert n>=len(sha)//16-1 and n<len(sha)//16+10,(n,len(sha)//16,m['windows'],len(sizes[0]))
    return rows,sha,n,len(sizes[0])
def match(p,q):
    n=min(len(p),len(q))//16
    return next((i for i in range(n) if p[i*16:i*16+16]!=q[i*16:i*16+16]),n)
def read(rank,j,m):
    r=np.hstack([i[j:m] for i in rank])
    assert np.isfinite(r.view(np.uint16)&31744).all()
    assert ((r.view(np.uint16)&31744)!=31744).all()
    return r
def sha(x):return hashlib.sha256(str(x).encode()).digest()[:16]
def tops(arr,ref,j):
    t=arr.argmax(axis=1)
    return sum(sha(x)!=ref[(j+i+1)*16:(j+i+2)*16] for i,x in enumerate(t))
def logp(x):
    y=x.astype('d')
    y-=y.max(1,keepdims=True)
    return y-np.log(np.exp(y).sum(1,keepdims=True))
def compare(k,arm,d="audit"):
    r,ra,n,nw=setup(k,"L","auditH9")
    t,ta,o,ow=setup(k,arm,d)
    same=match(ra,ta)
    count=min(len(ra)//16-1,len(ta)//16-1,same)
    mismatch=ma=mb=0;worst=0.;kld=[];diff=0
    for j in range(0,count,8):
        m=min(count,j+8)
        x=read(r,j,m);y=read(t,j,m)
        ma+=tops(x,ra,j);mb+=tops(y,ta,j)
        ds=(x.view('H')!=y.view('H'))
        mismatch+=int(ds.sum());sel=ds.any(axis=1)
        if sel.any():
            diff+=int(sel.sum())
            a=x[sel].astype('d');b=y[sel].astype('d')
            worst=max(worst,float(abs(a-b).max()))
            a=logp(a);b=logp(b)
            kld.extend((np.exp(a)*(a-b)).sum(1).tolist())
    got=Path('results')/d/f'{k}-core-{arm}'
    cold=got.parent.parent/('cold'+d[5:])/got.name
    task=json.loads((got/'verified.json').read_text())['task']
    on_cold=(cold/(task+'.hashes')).read_bytes()==ta if cold.exists() else None
    row=dict(k=k,arm=arm,cold_matches_audit=on_cold,common=same,match=ra==ta,positions=count,ref_n=n,arm_n=o,ref_windows=nw,arm_windows=ow,ref_top1_errors=ma,arm_top1_errors=mb,logits=count*248320,bitdiff=mismatch,changed_positions=diff,mean_kl=sum(kld)/count,max_kl=max(kld+[0.]),max_logit=worst)
    print(row,flush=True)
    Path(f'results/{d}-{k}-{arm}.json').write_text(json.dumps(row,indent=2))
if __name__=='__main__':
    for k in sys.argv[1:]:
        for arm in 'PFT':compare(int(k),arm)
