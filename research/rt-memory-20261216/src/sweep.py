import numpy as np
rng=np.random.default_rng(3122026)
def unit(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
for inp,frac in [('flat',.99),('medium',.9),('tight',.9999),('random',0)]:
 blob=open('build/512'+inp+'.bin','rb').read()
 src=np.frombuffer(blob,'f2',4096,offset=8).astype('f8').reshape(8,4,128)
 for pct in [50,90,99]:
  c=pct/100
  merged=c*src[0:1]+np.sqrt(1-c*c)*src
  if frac:
   q=np.concatenate([np.sqrt(frac)*unit(merged[:,:,:2]),np.sqrt(1-frac)*unit(merged[:,:,2:])],axis=2)
  else:q=unit(merged)
  with open('build/512'+inp+str(pct)+'.bin','wb') as f:f.write(blob[:8]+q.astype('f2').tobytes()+blob[8200:])
