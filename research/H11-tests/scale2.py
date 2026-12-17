from pathlib import Path
import os,json,ctypes as ct,torch
P=ct.c_void_p
I=ct.c_int
here=Path(__file__).parent
unpack=ct.CDLL(str((here if (here/'unpack.so').exists() else Path(os.environ['eng']))/'unpack.so')).load_scales
unpack.argtypes=[P,P,P,I,P,P,P]
unpack.restype=I
class Scales:
 def __init__(self,here,rank,meta,file):
    ram=Path((here/'scale_path').read_text().strip())
    assert ram.parent==Path('/dev/shm') and ram==ram.resolve() and ram.name.startswith('tp2h11-')
    code=ram/f'scales-{rank}.bin'
    self.index=json.loads((ram/f'scales-{rank}.json').read_text())
    self.packed=torch.from_file(str(code),size=code.stat().st_size,dtype=torch.uint8).cuda()
    self.offsets={int(k):self.packed.data_ptr()+a for k,(a,b) in self.index.items()}
    self.n={int(k):v[0][3][0] for k,v in meta.items()}
    cap=max(self.n.values())
    self.s1=torch.empty((cap,128,512),dtype=torch.float8_e4m3fn,device='cuda')
    self.s2=torch.empty((cap,16,2048),dtype=torch.float8_e4m3fn,device='cuda')
    host=torch.from_file(str(file),size=file.stat().st_size,dtype=torch.uint8)
    self.views={}
    size=sum((b+127)//128*128 for v in meta.values() for j,(a,b,dtype,shape) in enumerate(v) if j not in (1,4))
    self.block=torch.empty(size,dtype=torch.uint8,device='cuda')
    checked=off=0
    for layer,v in meta.items():
        l=int(layer);n=self.n[l];tmp=[]
        self.decode(l)
        for j,(a,b,dtype,shape) in enumerate(v):
            if j in (1,4):
                x=(self.s1 if j==1 else self.s2)[:n]
                assert torch.equal(x.view(torch.uint8).flatten().cpu(),host[a:a+b]),(layer,j)
                checked+=b
            else:
                x=self.block[off:off+b]
                x.copy_(host[a:a+b])
                off+=(b+127)//128*128
                x=x.view(getattr(torch,dtype)).view(shape)
            assert list(x.shape)==shape and x.dtype==getattr(torch,dtype)
            tmp.append(x)
        self.views[l]=tuple(tmp)
    assert checked==301989888 and off==size
    total=self.block.nbytes+self.packed.nbytes+self.s1.nbytes+self.s2.nbytes
    print('H11 scales NVFP4 checked',rank,checked,'allocated',total,'saved bytes',file.stat().st_size-total,flush=True)
 def decode(self,l,plan=None,count=None):
    e=unpack(self.offsets[l],self.s1.data_ptr(),self.s2.data_ptr(),self.n[l],None if plan is None else plan.data_ptr(),None if count is None else count.data_ptr(),torch.cuda.current_stream().cuda_stream)
    if e:raise RuntimeError(('H11 scales decode',l,e))
