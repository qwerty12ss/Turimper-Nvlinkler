from pathlib import Path
import numpy as np
rng=np.random.default_rng(2026121620)
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
for ctx in (128,256,512):
 N=ctx*256
 # rank zero receives full alternating pages, plus any trailing partial page of rank zero
 n=(N//1152)*576+min(576,N%1152)
 assert n%64==0
 for name,f in [('flat',.99),('medium',.90),('random',0),('tight',.9999)]:
  if ctx!=512 and name not in ('flat','random'):continue
  if f:
   a=np.repeat(rng.uniform(-np.pi,np.pi,n//64),64)+rng.uniform(-.01,.01,n)
   k=np.hstack((np.sqrt(f)*np.stack((np.cos(a),np.sin(a)),axis=1),np.sqrt(1-f)*unit(rng.standard_normal((n,126)))))
   q=np.concatenate((np.sqrt(f)*unit(rng.standard_normal((8,4,2))),np.sqrt(1-f)*unit(rng.standard_normal((8,4,126)))),axis=2)
  else:
   k=unit(rng.standard_normal((n,128)));q=unit(rng.standard_normal((8,4,128)))
  k=k.astype('f2').astype('f8');q=q.astype('f2')
  xy=k[:,:2].reshape(-1,64,2);c=xy.mean(axis=1).astype('f4').astype('f8')
  rad=np.linalg.norm(xy-c[:,None,:],axis=2).max(axis=1)
  tail=np.linalg.norm(k[:,2:],axis=1).reshape(-1,64).max(axis=1)
  meta=np.column_stack([c,np.nextafter(rad.astype('f4'),np.float32(np.inf)),np.nextafter(tail.astype('f4'),np.float32(np.inf))]).astype('f4')
  angle=(np.arange(256)+.5)*(2*np.pi/256)-np.pi
  m=c@np.stack([np.cos(angle),np.sin(angle)])-rad[:,None]
  seeds=np.argpartition(m,-8,axis=0)[-8:].T.copy().astype('i4')
  assert np.all(np.diff(np.sort(seeds,axis=-1),axis=-1)>0)
  with open('build/'+str(ctx)+name+'.bin','wb') as file:
   np.array([ctx,n],dtype='i4').tofile(file);q.tofile(file);k.astype('f2').tofile(file);meta.tofile(file);seeds.tofile(file)
  print(ctx,name,n,n//64,round(float(np.max(rad)),6),round(float(np.max(tail)),6))
