from pathlib import Path
import ctypes as C
import torch

D=Path(__file__).parent
P=C.c_void_p
I=C.c_int
fn=C.CDLL(str(D/'liblane14.so')).lane14
fn.argtypes=[I,I,P,P,P,I,I,P]
fn.restype=C.c_int
def launch(j,x,w,divide):
    n,k=w.shape
    k=k*16//13
    assert x.is_contiguous() and x.dtype==w.dtype==torch.float16 and x.shape==(8,k)
    assert w.is_contiguous() and w.data_ptr()%16==0 and w.device==x.device
    assert not divide or (n,k)==(2048,1024)
    y=torch.empty((8,n),dtype=x.dtype,device=x.device)
    rc=fn(j,int(divide),x.data_ptr(),w.data_ptr(),y.data_ptr(),n,k,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('H12 lane14',rc))
    return y
