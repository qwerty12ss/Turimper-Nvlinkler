from stats import *
for k in (128,256,512):
 for l in range(10):
  d=dict(np.load(f'private/{k}-{l}.npz'))
  keep=np.ones(len(d['K']),bool) if k==128 else np.arange(len(d['K']))//576%2==0
  x=d['K'][keep].astype('f')
  q=d['q'][0].astype('f')
  norm=np.linalg.norm(q,axis=-1)
  scale=(np.abs(x).max(1)/127).astype('e')
  codes=np.rint(x/scale.astype('f')[:,None]).clip(-127,127).astype('i1')
  proxy=(codes*scale[:,None]).astype('f')
  rad=np.linalg.norm(x.astype('d')-proxy,axis=1)
  half=rad.astype('e')
  half=np.where(half<rad,np.nextafter(half,np.float16(np.inf)),half).astype('e')
  score=q@proxy.T
  lower=np.maximum(0,score-norm[:,:,None]*half.astype('f')).sum(1)-.002
  lo=np.partition(lower,-512,axis=1)[:,-512]
  hi=np.maximum(0,score+norm[:,:,None]*half.astype('f')).sum(1)+.002
  mask=(hi>=lo[:,None]).reshape(8,-1,16).any((0,2)).astype('u4')
  with open(root/f'{k}-{l}.q8','wb') as f:
   for item in (codes,np.stack([scale,half],1),norm,lo,mask):item.tofile(f)
