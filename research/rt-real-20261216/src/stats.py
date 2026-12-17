import os,csv,pathlib as pl,sys,numpy as np
os.umask(0o077)
root=pl.Path(pl.Path('root').read_text().strip())
sub=((np.arange(1,16)[:,None]>>np.arange(4))%2).astype('d')
def basis(K):
 mu=K.mean(0);x=K-mu
 val,V=np.linalg.eigh(x.T@x)
 V=np.ascontiguousarray(V[:,::-1])
 return mu,V,np.cumsum(val[::-1])/val.sum(),x@V
def analyze(k,l,out,quality,smoke):
 d=dict(np.load(f'private/{k}-{l}.npz'))
 N=k*256;wc=int(d['cold'])
 assert len(d['K'])==N
 K=d['K'].astype('d');q=d['q'][:wc].astype('d')
 if smoke:z=d['z'][None];wc=1
 else:z=np.memmap(root/f'{k}-{l}.f32',mode='r',dtype='f').reshape(-1,8,N+64)[:wc]
 mu,V,ratio,x=basis(K)
 ss=(sub@q[:wc]).reshape(-1,128)
 proj=(ss@V).reshape(wc,120,128)
 intercept=(ss@mu).reshape(wc,120)
 part=np.arange(N)//576%2
 # Threshold from all visible keys, from previous winners rescored, or from a first-window seed.
 tau=np.zeros((3,wc,8));seed=tau.copy();cost=np.zeros((3,wc),int)
 for j in range(1 if k==128 else 3):
  prev=None
  for i,scores in enumerate(z):
   vis=d['meta'][i,8:16]
   ids=np.arange(min(scores.shape[1],int(vis.max())))
   if j:ids=ids[ids//576%2==j-1]
   a=np.ascontiguousarray(scores[:,ids]);a[ids[None,:]>=vis[:,None]]=-np.inf
   top=np.argpartition(a,-512,axis=1)[:,-512:]
   tau[j,i]=np.take_along_axis(a,top,axis=1).min(1)
   if prev is None: prev=np.broadcast_to(np.arange(512),(8,512))
   pool=np.unique(prev)
   if np.isfinite(a[:,pool]).sum(1).min()<512:pool=np.union1d(pool,np.arange(512))
   seed[j,i]=np.partition(a[:,pool],-512,axis=1)[:,-512]
   cost[j,i]=len(pool)
   prev=top
   assert np.all(tau[j,i]>=seed[j,i]) and np.isfinite(seed[j,i]).all()
 # empirical guard for comparison to score12, measured on the whole history
 for g in (16,64):
  B=N//g;ar=np.arange(B);owner=part[::g]+1 if k>128 else np.zeros(B,dtype=int)
  maxz=z[:,:,:N].reshape(wc,8,B,g).max(3).transpose(0,2,1)
  tg=np.broadcast_to(tau[0,:,None,:],(wc,B,8))
  tl=tau[owner].transpose(1,0,2)
  ts=seed[owner].transpose(1,0,2)
  for i in range(wc):
   m=maxz[i]
   out.writerow([k,4*l+3,i,g,B,int((m<tg[i]).all(1).sum()),int((m<tl[i]).all(1).sum()),int((m<ts[i]).all(1).sum()),int((m<=tg[i]).all(1).sum()),int((m<tg[i]).sum()),int(cost[1:,i].sum() if k>128 else cost[0,i]),float(np.mean(tl[i])),float(np.mean(ts[i]))])
  for D in [16,32,64]:
   xp=x[:,:D]
   rem=np.linalg.norm(x[:,D:],axis=1)
   X=xp.reshape(B,g,D)
   centers=X.mean(1)
   r=np.linalg.norm(X-centers[:,None],axis=-1).max(1)
   R=rem.reshape(B,g).max(1)
   s=np.ascontiguousarray(proj[:,:,:D])
   h=np.linalg.norm(proj[:,:,D:],axis=-1);p=np.linalg.norm(s,axis=-1)
   best=worst=1e9
   for i in range(wc):
    # First try the 8 all-head directions at a single key. A single high upper bound suffices to rule out skipping.
    bias=intercept[i]+0.002
    test=centers@s[i].T+bias+r[:,None]*p[i]+R[:,None]*h[i]
    ub=test.reshape(B,8,15).max(-1)
    margin=(ub-maxz[i]).min()
    best=(ub-tg[i]).max(1).min()
    assert margin>=0
    ball=[int((ub<t).all(1).sum()) for t in (tg[i],tl[i],ts[i])]
    # Per-key bound in fp64. Exact early exits preserve the skip count.
    a=s[i,14::15];b=bias[14::15];c=h[i,14::15]
    cand=np.flatnonzero((X[:,0]@a.T+b+rem[::g,None]*c<tg[i]).all(1))
    stronger=np.zeros(3,dtype=int)
    for start in range(0,len(cand),128):
     ids=cand[start:start+128];u=X[ids].reshape(-1,D)@s[i].T+bias+rem.reshape(B,g)[ids].reshape(-1,1)*h[i]
     upper=u.reshape(len(ids),g,8,15).max((1,3))
     assert (upper>=maxz[i,ids]).all()
     for j,t in enumerate([tg[i],tl[i],ts[i]]):stronger[j]+=(upper<t[ids]).all(1).sum()
    assert np.all(stronger>=ball)
    quality.writerow([k,4*l+3,i,g,D,B,*ball,*stronger,ratio[D-1],margin,best,len(cand)])
    if smoke:print(k,l,g,D,'blocks',B,'ideal',int((maxz[i]<tg[i]).all(1).sum()),'ball',ball[0],'perkey',stronger[0],'best',round(best,2))
 if not smoke:np.savez(root/f'{k}-{l}-p.npz',tau=tau,mu=mu,V=V,x=x)
if __name__=='__main__':
 smoke=len(sys.argv)>1
 with open('data/'+('smoke' if smoke else 'oracle')+'.csv','w') as f,open('data/'+('smoke-d' if smoke else 'bounds')+'.csv','w') as w:
  out=csv.writer(f);quality=csv.writer(w)
  out.writerow('k layer window g blocks global_skip local_skip seed_skip loose_skip row_skip seed_cost avg_tau avg_seed'.split())
  quality.writerow('k layer window g D blocks ball_global ball_local ball_seed key_global key_local key_seed energy margin finest_gap candidates'.split())
  for k in ([int(sys.argv[1])] if smoke else [128,256,512]):
   for l in range(10):
    analyze(k,l,out,quality,smoke);f.flush();w.flush()
    if not smoke:print(k,l,flush=True)
