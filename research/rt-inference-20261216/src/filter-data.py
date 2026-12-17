import numpy as np,itertools
from pathlib import Path
rng=np.random.default_rng(162026)
N=131072;D=128;Q=8;H=4
sets=np.array(list(itertools.product([0.,1.],repeat=H))[1:])
def unit(x):
 return x/np.linalg.norm(x,axis=-1,keepdims=True)
for label in ['random','cluster']:
 if label=='random':
  K=unit(rng.standard_normal((N,D)));q=unit(rng.standard_normal((Q,H,D)))
 else:
  angles=np.repeat(rng.uniform(-np.pi,np.pi,N//64),64)+rng.uniform(-.01,.01,N)
  K=np.hstack((np.sqrt(.99)*np.stack((np.cos(angles),np.sin(angles)),axis=1),.1*unit(rng.standard_normal((N,D-2)))))
  q=np.concatenate((np.sqrt(.99)*unit(rng.standard_normal((Q,H,2))),.1*unit(rng.standard_normal((Q,H,D-2)))),axis=2)
 scores=np.maximum(K@q.reshape(-1,D).T,0).reshape(N,Q,H).sum(axis=2)
 tau=np.partition(scores,-512,axis=0)[-512];assert np.all(tau>0)
 s=(sets@q).reshape(120,D);beta=.125
 mag=np.sqrt((s[:,:2]**2).sum(axis=1)+(s[:,2:]**2).sum(axis=1)/beta**2)
 planes=np.column_stack((-s[:,:2]/mag[:,None],2.+np.repeat(tau,15)/mag,np.zeros(120)))
 for B in (64,16):
  c=K[:,:2].reshape(-1,B,2).mean(axis=1)
  delta=K.copy();delta[:,:2]-=np.repeat(c,B,axis=0);delta[:,2:]*=beta
  r=np.linalg.norm(delta,axis=1).reshape(-1,B).max(axis=1)
  mask=np.arange(N//B)*B//576%2==0
  gap=(c@planes[:,:2].T+planes[:,2]).min(axis=1)-(2.+r)
  skip=gap>0
  empty=np.all((scores<tau).reshape(-1,B*Q),axis=1)
  assert not (skip&~empty).any()
  rows=np.column_stack((c,2.+r,gap))[mask]
  print(label,B,rows.shape,skip[mask].sum(),empty[mask].sum())
  with open('build/'+label+str(B)+'.dat','wb') as f:
   planes.astype('f4').tofile(f);rows.astype('f4').tofile(f)
   np.column_stack((skip,empty))[mask].astype('i4').tofile(f)
