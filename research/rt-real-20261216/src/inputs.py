from stats import *
for k in (128,256,512):
 for l in range(10):
  d=dict(np.load(f'private/{k}-{l}.npz'))
  N=k*256;K=d['K'];meta=d['meta'][0];q=d['q'][0]
  P=np.load(root/f'{k}-{l}-p.npz')
  V=P['V'];mu=P['mu'];x=P['x'];tau=P['tau'][int(k!=128),0]
  assert (tau>0).all()
  s=(sub@q.astype('d')).reshape(120,128)
  proj=s@V
  select=(np.arange(N//64)//9%2==0) if k!=128 else np.ones(N//64,bool)
  maximum=d['z'].reshape(8,-1,64).max(2).T[select]
  mask=(maximum>=tau).any(1).astype('u4')
  B=len(mask);pad=(-B)%16
  with open(root/f'{k}-{l}.bin','wb') as f:
   for item in [np.array([k,l,B],dtype='i'),meta,K,q,d['tail'][0],mask,tau.astype('f')]:item.tofile(f)
   for D in [16,32,64]:
    xp=x[:,:D].reshape(-1,64,D)[select]
    rem=np.linalg.norm(x[:,D:],axis=1).reshape(-1,64)[select].max(1)
    centers=xp.mean(1)
    r=np.linalg.norm(xp-centers[:,None],axis=-1).max(1)
    p=np.linalg.norm(proj[:,:D],axis=-1);assert p.min()>1e-5
    h=np.linalg.norm(proj[:,D:],axis=-1)
    a=proj[:,:D]/p[:,None]
    t=np.stack([h/p,(s@mu-np.repeat(tau,15)+.002)/p],1)
    rr=np.stack([r,rem],1)
    test=centers@a.T+rr[:,1:2]*t[:,0]+rr[:,:1]+t[:,1]
    expected=(test>=0).any(1).astype('u4')
    assert np.all(expected>=mask)
    np.pad(centers.astype('e'),((0,pad),(0,0))).tofile(f)
    np.pad(a.astype('e'),((0,8),(0,0))).tofile(f)
    rr.astype('f').tofile(f);t.astype('f').tofile(f)
    expected.tofile(f)
    test.astype('f').tofile(f)
  print(k,l,B,mask.sum(),flush=True)
