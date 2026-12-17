import os,csv,pathlib as pl,sys,ctypes as C,hashlib
import numpy as np
os.umask(0o077)
root=pl.Path(pl.Path('root').read_text().strip())
path=pl.Path('../qwen4-35b-sm75-tp2-20261204/performance/tp2-rtreal-1216')
V=C.c_void_p
rt=C.CDLL("libcudart.so")
def call(rc):assert rc==0,rc
n=C.c_int();call(rt.cudaGetDeviceCount(C.byref(n)));assert n.value==1
bus=C.create_string_buffer(48);call(rt.cudaDeviceGetPCIBusId(bus,48,0));assert bus.value.endswith(b'05:00.0')
def kernel(name,sha):
 lib=path/name
 assert hashlib.sha256(lib.read_bytes()).hexdigest()==sha
 f=C.CDLL(str(lib)).run12;f.argtypes=[V]*8+[C.c_int]*8+[V];return f
a=kernel('qsa12.so','4a784a29a57b0804168248e166aa95c71300fc176bec7166c9379bd188be748b')
b=kernel('qsa19.so','2960d17fe9537b1361613ef70e7f4b6296e25d9b8220d81d3d7812b0f1efbef9')
def dev(n):
 p=V();call(rt.cudaMalloc(C.byref(p),n));return p
def upload(p,x):
 assert x.flags.c_contiguous
 call(rt.cudaMemcpy(p,V(x.ctypes.data),x.nbytes,1))
dq,dk,dm,dt,dtab,dz=[dev(i) for i in [8192,140000*256,576,2048,1024,8*200000*4]]
upload(dtab,np.arange(256,dtype='i'))
with open(sys.argv[1]+'.csv','x') as stream:
 out=csv.writer(stream);out.writerow('k layer nwin checked_pairs diff_12_vs_19 first_pairs first_differences repeat_differences'.split())
 for k in (128,256,512):
  N=k*256
  for l in range(10):
   d=dict(np.load(f'private/{k}-{l}.npz'))
   K=d['K'];meta=d['meta'];w=len(meta);cold=int(d['cold'])
   upload(dk,K)
   ss=np.memmap(root/f'{k}-{l}.f32',mode='w+',dtype='f',shape=(w,8,N+64))
   width=int(meta[0,3]);tmp=np.empty((2,8,width),'f')
   dif=checked=0
   for i,m in enumerate(meta):
    upload(dm,m);upload(dq,d['q'][i]);upload(dt,d['tail'][i]);upload(V(dk.value+(N-16)*256),d['extra'][i])
    assert (m[8:16]<=N+64).all() and (m[8:16]>=m[0]//4).all(),m[:16]
    for r in ([-1] if k==128 else [0,1]):
     for j,(fn,ver) in enumerate([(a,19),(b,2)]):
      call(rt.cudaMemset(dz,0,tmp[j].nbytes))
      call(fn(dq,dk,dtab,dm.value+32,dz,dt,dm,dm.value+64,width,512,128,576*128,576,r,0,ver,None))
      call(rt.cudaMemcpy(V(tmp[j].ctypes.data),dz,tmp[j].nbytes,2))
     dif+=np.count_nonzero(tmp[0].view('i')!=tmp[1].view('i'));checked+=tmp[0].size
     if r==-1:ss[i]=tmp[0,:,:N+64]
     else:
      for p in range(r,(N+64+575)//576,2):
       t=min(N+64-576*p,576);ss[i,:,576*p:576*p+t]=tmp[0,:,p//2*576:p//2*576+t]
   z=d['z']
   first=np.count_nonzero(ss[0,:,:len(K)].view('i')!=z.view('i'))
   repeat=np.count_nonzero(ss[:cold].view('i')!=ss[cold:].view('i')) if w==cold*2 else -1
   row=[k,l*4+3,w,checked,dif,z.size,first,repeat];out.writerow(row);stream.flush();print(*row,flush=True)
   del ss
