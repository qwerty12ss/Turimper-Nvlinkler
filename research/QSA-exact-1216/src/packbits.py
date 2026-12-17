from data import *
def bits(u,start,count):
 # [warps, 8 load steps, 32 lanes, 8 consecutive halfs] -> striped groups of 4 byte fields.
 assert u.shape[0]%16==0
 a=((u.reshape(-1,8,32,8)>>start)&((1<<count)-1)).reshape(-1,8,32,2,4).transpose(0,1,3,2,4).reshape(-1,16,32,4)
 # Within each eight steps, bits of the same coordinate-in-byte are adjacent.
 a=a.reshape(-1,2,8,32,4)
 b=np.zeros((len(a),2,count,32,4),dtype='u1')
 for i in range(8):
  j,off=divmod(count*i,8)
  b[:,:,j]|=(a[:,:,i]<<off).astype('u1')
  if off+count>8:b[:,:,j+1]|=(a[:,:,i]>>(8-off)).astype('u1')
 return b
for k in map(int,sys.argv[1:]):
 for l in range(10):
  x=record(k,l);q=x['q'][0].astype('f')
  n=k*256;rank=0 if k>128 else -1
  keep=np.ones(n,dtype=bool) if rank<0 else np.arange(n)//576%2==rank
  u=x['K'][keep].view('u2')
  with open(root/f'k{k}-{l}.planes','wb') as f:
   bits(u,8,8).tofile(f)
   for H in (11,12):
    L=16-H
    bits(u,L,H-8).tofile(f);bits(u,0,L).tofile(f)
    proxy=(((u>>L)<<L)|(1<<(L-1))).view('e').astype('f')
    rad=np.linalg.norm(u.view('e').astype('d')-proxy,axis=1)
    half=rad.astype('e')
    rad=np.where(half<rad,np.nextafter(half,np.float16(np.inf)),half).astype('e')
    norm=np.linalg.norm(q,axis=-1)
    a=q@proxy.T
    eps=norm[:,:,None]*rad.astype('f')
    lo=np.partition(np.maximum(a-eps,0).sum(1)-.002,-512,axis=1)[:,-512]
    hi=np.maximum(a+eps,0).sum(1)+.002
    mask=(hi>=lo[:,None]).reshape(8,-1,16).any((0,2)).astype('u4')
    rad.tofile(f);norm.tofile(f);lo.tofile(f);mask.tofile(f)
 print('packed',k,flush=True)
