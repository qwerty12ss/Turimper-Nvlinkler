import os,sys,numpy as np, pathlib as pl,hashlib,csv
os.umask(0o077)
root=pl.Path(pl.Path("root").read_text().strip())
raw=[np.memmap(root/f'tp{j}.buf',dtype='u1',mode='r') for j in range(2)]
def parse(f,base,n):
 count=int(np.frombuffer(f,'i',1,base)[0]);assert 0<count<=64,count
 def get(off,dtype,shape):
  return np.ndarray((count,)+shape,dtype=dtype,buffer=f,offset=base+4096+off,strides=(32768,)+np.empty(shape,dtype).strides).copy()
 meta=get(0,'i',(144,));q=get(1024,'e',(8,4,128));tail=get(9216,'e',(8,128));extra=get(11264,'e',(80,128))
 total=min(n,meta[0,0]//4)
 off=base+4096+64*32768
 K=np.frombuffer(f,'e',total*128,off).reshape(total,128)
 z=np.frombuffer(f,'f',total*8,off+131072*256).reshape(8,total)
 return meta,q,tail,extra,K,z
for ik,k in enumerate([64,128,256,512]):
 if len(sys.argv)>1 and str(k) not in sys.argv[1:]: continue
 n=k*256
 with open(f'data/capture{k}.csv','w') as stream:
  out=csv.writer(stream);out.writerow('k layer windows cold warm first last width vis_min vis_max Q_same tail_same extra_same K_sha256 Q_sha256'.split())
  for l in range(10):
   u,w=[parse(f,(ik*10+l)*44*1024*1024,n) for f in raw]
   meta,q,tail,extra,K,z=u
   p=meta[:,0]; mid=np.flatnonzero(np.diff(p)<=0)+1
   if l==0:print(k,meta[0,:16],p,mid,'ranks',w[0][0,:8])
   for t in (0,1,2):
    a,b=u[t].copy(),w[t].copy()
    if not t:a[:,1]=b[:,1]=0
    assert a.tobytes()==b.tobytes(),(l,t,(a!=b).sum())
   assert len(mid)==1 and (meta[:,7]==np.arange(len(p))).all(),mid
   c=mid.item()
   if k<=128:
    for t in [3,4,5]:assert u[t].tobytes()==w[t].tobytes(),(t,(u[t]!=w[t]).sum())
   else:
    j=(np.arange(len(K))//576)%2==1
    K=K.copy(); z=z.copy(); K[j]=w[4][j];z[:,j]=w[5][:,j]
    j=((np.arange(80)+n-16)//576)%2==1
    extra[:,j]=w[3][:,j]
   assert np.isfinite(K).all() and np.isfinite(q).all() and np.isfinite(z).all() and len(K)>=n-16
   assert K[n-16:].tobytes()==extra[0,:len(K)-n+16].tobytes()
   same=[a[:c].tobytes()==a[c:].tobytes() for a in [q,tail,extra]]
   print(k,l,c,same,'z',z.min(),z.max(),'Knorm',np.linalg.norm(K[::128].astype('f'),axis=1).mean())
   out.writerow([k,4*l+3,len(p),c,len(p)-c,p[0],p[-1],meta[0,3],meta[:,8:16].min(),meta[:,8:16].max(),*same,hashlib.sha256(K).hexdigest(),hashlib.sha256(q).hexdigest()])
   np.savez(f'private/{k}-{l}.npz',meta=meta,q=q,tail=tail,extra=extra,K=K,z=z,cold=c)
