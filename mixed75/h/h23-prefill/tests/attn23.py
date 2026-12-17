import os,sys,torch as t,ctypes as c
d=int(sys.argv[1]);t.cuda.set_device(d);t.manual_seed(23500+d)
sys.path.insert(0,os.environ['F']+'/src')
import hc20,blas20,pp20
from pathlib import Path
pp20.ROOT=Path(os.environ['Y'])
from vllm.models.qwen4_exp.nvidia.ops import hc
lib,i,cap,_=blas20.setup()
assert i>=0
tmp=t.empty(cap,dtype=t.uint8,device='cuda')
def make(m,n):return t.randn(m,n,device='cuda',dtype=t.float16)
def same(a,b):assert t.equal(a.view(t.int16),b.view(t.int16))
for rep in range(8):
 a,b=make(4608,2048),make(4608,2048)
 w=make(6144,2048)*.015625
 z=make(4608,6144)
 ref=[]
 for j in [d,1-d]:
    x,g=make(2304,8192),make(2304,8192)
    if rep==0:x[:,::2]=-0.;g*=100
    hc20.both(x,g,a.chunk(2)[j],b.chunk(2)[j])
    r=hc.hc_gate_mix(x,g,4)
    same(r,a.chunk(2)[j]);same(r,b.chunk(2)[j])
    ref.append((j,r))
 keep=a.clone()
 for j,r in ref:
    assert not lib.gemm20(i,a.chunk(2)[j].data_ptr(),w.data_ptr(),z.chunk(2)[j].data_ptr(),tmp.data_ptr(),cap,t.cuda.current_stream().cuda_stream)
    same(z.chunk(2)[j],r@w.T)
 a.zero_();same(keep,b)
 print(rep,'gate, retained inputs and GEMM exact')
