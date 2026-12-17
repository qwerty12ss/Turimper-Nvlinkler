"""CPU oracle. No model calls. All dimensions other than QSA test cases are synthetic."""
import math,csv,itertools,numpy as np
from pathlib import Path
out=Path('data')
with open(out/'uniform.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['context_K','keys','block','independent_queries','empty_pct'])
 for k in (128,256,512):
  N=k*1024//4
  for B in (16,64):
   for rows in (1,4,8,32):
    p=math.exp(rows*sum(math.log1p(-B/(N-i)) for i in range(512)))
    w.writerow([k,N,B,rows,100*p])
rng=np.random.default_rng(20261216)
N=131072;D=128;Q=8;H=4
sets=np.array(list(itertools.product([0.,1.],repeat=H))[1:])
def unit(x):
 return x/np.linalg.norm(x,axis=-1,keepdims=True)
def planar(n,spread):
 base=rng.uniform(-np.pi,np.pi,size=n//64)
 angles=np.repeat(base,64)+rng.uniform(-spread,spread,n)
 return np.stack((np.cos(angles),np.sin(angles)),axis=1)
with open(out/'qsa-oracle.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['case','seed_index','energy_2d','spread_rad','block','oracle_empty_pct','ray_bound_skip_pct','ray_bound_equal','false_skip','median_R','median_theta'])
 for case,e,spread in [('random',None,None),('planar_scattered',.999,np.pi),('cluster50',.5,.01),('cluster90',.90,.01),('cluster99',.99,.01),('cluster999',.999,.01),('cluster9999',.9999,.001)]:
  for seed in range(4):
   if e is None:
    K=unit(rng.standard_normal((N,D)));q=unit(rng.standard_normal((Q,H,D)))
   else:
    # Each CTA is a cluster of 64 keys. Q heads have independent directions.
    K=np.hstack((np.sqrt(e)*planar(N,spread),np.sqrt(1-e)*unit(rng.standard_normal((N,D-2)))))
    q=np.concatenate((np.sqrt(e)*unit(rng.standard_normal((Q,H,2))),np.sqrt(1-e)*unit(rng.standard_normal((Q,H,D-2)))),axis=2)
   scores=np.maximum(K@q.reshape(-1,D).T,0).reshape(N,Q,H).sum(axis=2)
   tau=np.partition(scores,-512,axis=0)[-512];assert np.all(tau>0)
   s=(sets@q).reshape(Q*15,D);mag=np.linalg.norm(s,axis=1)
   den=np.repeat(tau,15)/mag;dirs=s[:,:2]/mag[:,None]
   for B in (64,16):
    c=K[:,:2].reshape(-1,B,2).mean(axis=1)
    delta=K.copy();delta[:,:2]-=np.repeat(c,B,axis=0)
    R=np.linalg.norm(delta,axis=1).reshape(-1,B).max(axis=1)
    Z=den[None,:]-c@dirs.T
    skip=R<Z.min(axis=1)
    equivalent=np.all(c@s[:,:2].T+R[:,None]*mag<np.repeat(tau,15),axis=1)
    empty=np.all((scores<tau).reshape(-1,B*Q),axis=1)
    bad=int(np.sum(skip&~empty));same=int(np.all(skip==equivalent))
    assert same and not bad
    w.writerow([case,seed,e,spread,B,empty.mean()*100,skip.mean()*100,same,bad,np.median(R),np.median(tau)])
   f.flush()
