from pathlib import Path
import numpy as np,csv,os,sys
os.umask(0o077)
root=Path(Path('root').read_text().strip())
def record(k,l):
 path=Path('private') if k==64 else Path('../rt-real-20261216/private')
 return dict(np.load(path/f'{k}-{l}.npz'))
def pack(k):
 for l in range(10):
  a=record(k,l)
  n=k*256;wc=int(a['cold'])
  assert a['meta'][0,0]==k*1024 and len(a['K'])==n
  assert np.all(a['K'][-16:]==a['extra'][:,:16])
  with open(root/f'k{k}-{l}.bin','wb') as f:
   np.array([k,l,wc,n],dtype='i').tofile(f)
   for name in ['K','z','meta','q','tail','extra']:
    (a[name] if name in ('K','z') else a[name][:wc]).tofile(f)
def split(k):
 # Worst possible score error from symmetrically centered FP16 prefix approximation.
 N=k*256
 with open(f'data/split{k}.csv','w') as stream:
  w=csv.writer(stream);w.writerow('k layer window H group skip n bytesfrac radius avg_lower'.split())
  for l in range(10):
   d=record(k,l);x=d['K']
   u=x.view('u2')
   wc=int(d['cold'])
   q=d['q'][:wc].astype('f')
   norm=np.linalg.norm(q,axis=-1)
   for H in (8,10,11,12,13):
    low=16-H;head=u>>low;bits=u&((1<<low)-1)
    assert np.array_equal((head<<low)|bits,u)
    proxy=((head<<low)|(1<<(low-1))).view('e').astype('f')
    rad=np.linalg.norm(x.astype('d')-proxy,axis=1)
    half=rad.astype('e')
    rad=np.where(half<rad,np.nextafter(half,np.float16(np.inf)),half).astype('f')
    for start in range(0,wc,4):
     end=min(start+4,wc);a=(q[start:end].reshape(-1,128)@proxy.T).reshape(-1,8,4,N)
     for i in range(start,end):
      eps=norm[i,:,:,None]*rad
      lower=np.maximum(0,a[i-start]-eps).sum(1)-.002
      upper=np.maximum(0,a[i-start]+eps).sum(1)+.002
      if not i:assert np.all((d['z']>=lower)&(d['z']<=upper))
      t=np.empty((2,8),'f')
      for rank in range(1 if k<=128 else 2):
       y=lower if k<=128 else lower[:,(np.arange(N)//576)%2==rank].copy()
       t[rank]=np.partition(y,-512,axis=1)[:,-512]
      for g in (16,4,1):
       owner=0 if k<=128 else (np.arange(N//g)*g//576)%2
       lim=t[0] if k<=128 else t[owner]
       skip=(upper.reshape(8,N//g,g).max(2).T<lim).all(1)
       w.writerow([k,4*l+3,i,H,g,skip.sum(),len(skip),1-skip.mean()*low/16+2/256,rad.mean(),lim.mean()])
   stream.flush();print('split',k,l,flush=True)
if __name__=='__main__':
 for k in map(int,sys.argv[1:]):pack(k);split(k)
