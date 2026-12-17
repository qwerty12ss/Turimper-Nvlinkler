import os
os.environ["NUMPY_MADVISE_HUGEPAGE"]="0"
os.sched_setaffinity(0,{1,2,3,4})
from pathlib import Path
import numpy as np,json,hashlib,os,sys,shutil
root=Path(__file__).parent.resolve()
ram=Path((root/'private_path').read_text().strip())
assert ram.parent==Path('/dev/shm') and ram.resolve()==ram and ram.name.startswith('tp2h11-')
def hids(s):return hashlib.sha256(str(int(s)).encode()).digest()[:16]
def first_difference(x,y):
 return next((i//16 for i in range(0,min(len(x),len(y)),16) if x[i:i+16]!=y[i:i+16]),min(len(x),len(y))//16)
def logp(y):
 z=y.astype('d')
 z-=z.max(1,keepdims=True)
 return z-np.log(np.exp(z).sum(1,keepdims=True))
def check(tag,k,t):
 name=f'{k}-{t}'
 dest=root/'results'/tag/name
 summary=dest/'audit.json'
 if summary.exists() and not os.getenv('RECHECK'):return
 hashes=[(dest/path/(t+'.hashes')).read_bytes() for path in ('cold3','audit3')]
 current=hashes[-1];n=len(current)//16
 h9=Path(os.environ['lab10'])/'results'/'H10'/name
 ref=(h9/'audit3'/(t+'.hashes')).read_bytes()
 p=first_difference(ref,current)
 count=min(n-1,len(ref)//16-1,p)
 assert count>0
 location=ram/tag/name/'audit3'
 prev=ram/'A2'/name/'audit3'
 lengths=[(location/f'{i}.lengths').read_bytes() for i in (0,1)]
 assert lengths[0]==lengths[1] and n-1<=sum(lengths[0])<n+10
 def load(folder):
    return [np.memmap(folder/f'{i}.raw',dtype='<f2',mode='r').reshape(-1,124160) for i in (0,1)]
 ranks=load(location)
 assert len(ranks[0])==len(ranks[1])==sum(lengths[0])
 held=root/'results'/'A2'/name/'logit.sha256rows'
 direct=tag!='A2' and held.exists() and held.read_bytes()==(h9/'logit.sha256rows').read_bytes() and (prev/'0.raw').is_file()
 old=load(prev) if direct else None
 dig=bytearray();top=0;bad=0;diff=0;kls=[];missing=0
 if tag!='H9':oldbytes=(h9/'logit.sha256rows').read_bytes()
 for j in range(0,n-1,16):
    e=min(n-1,j+16)
    y=np.hstack([i[j:e] for i in ranks])
    assert ((y.view(np.uint16)&31744)!=31744).all()
    ids=y.astype('f').argmax(1)
    top+=sum(hids(v)!=current[(j+r+1)*16:(j+r+2)*16] for r,v in enumerate(ids))
    for row in y:dig.extend(hashlib.sha256(row).digest())
    if tag=='H9' or j>=count:continue
    m=min(count,e)
    matched=dig[32*j:32*m]==oldbytes[32*j:32*m]
    if not direct:
        if not matched:missing+=1
        continue
    a=np.hstack([i[j:m] for i in old]);b=y[:m-j]
    mask=a.view('u2')!=b.view('u2')
    assert (not mask.any())==matched
    if not mask.any():continue
    sel=mask.any(1);diff+=int(sel.sum());bad+=int(mask.sum())
    la=logp(a[sel]);lb=logp(b[sel]);kls.extend((np.exp(la)*(la-lb)).sum(1).tolist())
 (dest/'logit.sha256rows').write_bytes(dig)
 res=dict(k=int(k),task=t,tag=tag,ids=n,common=p,same_ids=ref==current,cold_repeat=None,audit_cold=current==hashes[0],
   windows=len(lengths[0]),positions=count,logits=count*248320,top1_errors=top,
   method='reference' if tag=='H9' else 'full+sha256' if direct else 'sha256-by-row',
   bitdiff=None if missing else bad,changed=None if missing else diff,mean_kl=None if missing else sum(kls)/count,max_kl=None if missing else max([0.]+kls),unresolved=missing)
 summary.write_text(json.dumps(res,indent=2))
 print('CHECK',res,flush=True)
 assert not top
 if missing or tag=='A2':return
 for base in [location]:
    if tag=='H9' and shutil.disk_usage(ram).used < 15*2**30:continue
    for i in range(2):
        f=base/f'{i}.raw'
        if f.is_file() and f.resolve()==f and f.is_relative_to(ram) and f.stat().st_nlink==1:f.unlink()
if __name__=='__main__':check(*sys.argv[1:])
