from pathlib import Path
import ctypes as C
import torch

D=Path(__file__).parent
P=C.c_void_p
I=C.c_int
fn=C.CDLL(str(D/'libsplit13.so')).split13
fn.argtypes=[I]+[P]*6+[I,P]
fn.restype=C.c_int
def pack(w,fmt):
    assert w.shape==(512,2048) and w.is_contiguous()
    if fmt==0:return w
    if fmt==1:
        return (w.reshape(32,2,8,64,4,4,2)
                .permute(0,3,1,2,5,4,6).contiguous().view(512,2048))
    import p13
    return p13.pack(w)
def launch(code,x,w,b,divide):
    assert x.shape==(8,2048) and w.shape==(512,1664 if code//4>=2 else 2048) and b.shape==(2,2048)
    assert all(t.device==x.device and t.is_contiguous() and t.dtype==torch.float16 for t in (x,w,b))
    p=x.new_empty((6,8,512));delta=x.new_empty((8,2,2,128));out=torch.empty_like(x)
    rc=fn(code,x.data_ptr(),w.data_ptr(),b.data_ptr(),p.data_ptr(),out.data_ptr(),delta.data_ptr(),
          int(divide),torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('split13',rc))
    return out,delta
