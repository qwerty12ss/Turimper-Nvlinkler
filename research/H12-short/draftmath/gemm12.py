from pathlib import Path
import ctypes as C
import torch

here=Path(__file__).parent
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(here/'libgemm12.so'))
fn=lib.dg12
fn.argtypes=[I,P,P,P,I,I,P]
fn.restype=C.c_int
split=lib.dg12split
split.argtypes=[I,P,P,P,I,I,P]
split.restype=C.c_int
reduce=lib.dg12reduce
reduce.argtypes=[I,P,P,I,P]
reduce.restype=C.c_int

def style(j):
    if j<0:return 1
    return (0,1,2,0)[j//4]
def pack(weight,fmt):
    n,k=weight.shape
    if fmt==1:return weight
    if fmt==0:
        return (weight.reshape(n//16,2,8,k//32,4,4,2)
                .permute(0,3,1,2,5,4,6).contiguous().view(n,k))
    if fmt==2:
        return (weight.reshape(n,k//32,4,4,2)
                .transpose(2,3).contiguous().view(n,k))
    raise ValueError(fmt)
def unpack(weight,fmt):
    n,k=weight.shape
    if fmt==0:
        return (weight.reshape(n//16,k//32,2,8,4,4,2)
                .permute(0,2,3,1,5,4,6).contiguous().view(n,k))
    return pack(weight,fmt)
def launch(j,x,w):
    n,k=w.shape
    assert x.is_contiguous() and x.dtype==w.dtype==torch.float16 and x.shape==(8,k)
    assert w.is_contiguous() and w.data_ptr()%16==0 and w.device==x.device
    y=torch.empty((8,n),dtype=x.dtype,device=x.device)
    rc=fn(j,x.data_ptr(),w.data_ptr(),y.data_ptr(),n,k,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('H12 K7 projection',rc))
    return y
def parts(size,x,w):
    n,k=w.shape
    y=torch.empty((6,8,n),dtype=torch.float32,device=x.device)
    rc=split(size,x.data_ptr(),w.data_ptr(),y.data_ptr(),n,k,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('H12 K7 split',rc))
    return y
def finish(mode,p):
    n=p.size(2)
    y=torch.empty((8,n),dtype=torch.float16,device=p.device)
    rc=reduce(mode,p.data_ptr(),y.data_ptr(),n,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('H12 K7 split reduce',rc))
    return y
