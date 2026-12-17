from stats import *
k=int(sys.argv[1])
N=k*256
with open(f'data/interval{k}.csv','w') as f:
 out=csv.writer(f)
 out.writerow('k layer window g bits blocks skip exact_threshold_skip bytes_ratio misses max_violation mean_radius mean_tau mean_lower'.split())
 for l in range(10):
  d=dict(np.load(f'private/{k}-{l}.npz'))
  wc=int(d['cold'])
  z=np.memmap(root/f'{k}-{l}.f32',mode='r',dtype='f').reshape(-1,8,N+64)[:wc,:,:N]
  x=d['K'].astype('f')
  q=d['q'][:wc].astype('f')
  norm=np.linalg.norm(q,axis=-1)
  for bits in (4,6,8):
   L=(1<<(bits-1))-1
   scale=(np.abs(x).max(1)/L).astype('e').astype('f')[:,None]
   assert (scale>0).all()
   proxy=(np.rint(x/scale).clip(-L,L)*scale).astype('e').astype('f')
   rad=np.linalg.norm(x.astype('d')-proxy,axis=1)
   half=rad.astype('e')
   rad=np.where(half<rad,np.nextafter(half,np.float16(np.inf)),half).astype('f')
   for start in range(0,wc,4):
    stop=min(start+4,wc)
    approx=(q[start:stop].reshape(-1,128)@proxy.T).reshape(-1,8,4,N)
    for i in range(start,stop):
     score=approx[i-start]
     eps=norm[i,:,:,None]*rad
     lower=np.maximum(0,score-eps).sum(1)-.002
     upper=np.maximum(0,score+eps).sum(1)+.002
     v=max(float(np.max(lower-z[i])),float(np.max(z[i]-upper)))
     assert v<=0,v
     thresholds=np.zeros((2,8,2),'f')
     for rank in range(1 if k==128 else 2):
      ids=np.arange(N) if k==128 else np.flatnonzero((np.arange(N)//576)%2==rank)
      thresholds[rank,:,0]=np.partition(lower[:,ids].copy(),-512,axis=1)[:,-512]
      thresholds[rank,:,1]=np.partition(z[i][:,ids].copy(),-512,axis=1)[:,-512]
     for g in [16,64]:
      B=N//g
      ids=np.zeros(B,'i') if k==128 else (np.arange(B)*g//576)%2
      t=thresholds[ids]
      u=upper.reshape(8,B,g).max(2).T
      skip=(u<t[:,:,0]).all(1);true=(u<t[:,:,1]).all(1)
      miss=(skip & (z[i].reshape(8,B,g).max(2).T>=t[:,:,1]).any(1)).sum()
      assert not miss
      out.writerow([k,4*l+3,i,g,bits,B,skip.sum(),true.sum(),(bits*16+4)/256+1-float(skip.mean()),miss,v,rad.mean(),t[:,:,1].mean(),t[:,:,0].mean()])
  f.flush();print(k,l,flush=True)
