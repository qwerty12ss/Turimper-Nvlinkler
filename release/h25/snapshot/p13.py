from pathlib import Path
import ctypes as C
import torch

here=Path(__file__).parent
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(here/'libp13.so'))
fn=lib.p13
fn.argtypes=[I,P,P,P,I,I,I,P]
fn.restype=C.c_int
codec=lib.p13codec
codec.argtypes=[I,P,P,I,I,P,P]
codec.restype=C.c_int

def transform(w,unpack):
    n,k=w.shape
    if unpack:k=k*16//13
    assert n%16==0 and k%128==0 and w.dtype==torch.float16 and w.is_contiguous()
    z=torch.empty((n,k if unpack else k*13//16),device=w.device,dtype=w.dtype)
    bad=torch.zeros(1,device=w.device,dtype=torch.int32)
    rc=codec(int(unpack),w.data_ptr(),z.data_ptr(),n,k,bad.data_ptr(),torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('H12 P13 codec',rc))
    if int(bad.item()):raise RuntimeError(('H12 P13 unsupported weights',int(bad.item())))
    return z
def pack(w):return transform(w,False)
def unpack(w):return transform(w,True)
def launch(j,x,w):
    n,k=w.shape
    k=k*16//13
    rows=x.shape[0]
    assert x.is_contiguous() and x.dtype==w.dtype==torch.float16 and x.shape==(rows,k) and rows in (7,8)
    assert w.is_contiguous() and w.data_ptr()%16==0 and w.device==x.device
    y=torch.empty((rows,n),dtype=x.dtype,device=x.device)
    rc=fn(j,x.data_ptr(),w.data_ptr(),y.data_ptr(),n,k,rows,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('H12 K7 P13',rc))
    return y
