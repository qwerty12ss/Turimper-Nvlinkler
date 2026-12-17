from pathlib import Path
import ctypes as c,torch
root=Path(__file__).resolve().parent
lib=c.CDLL(str(root/'fast.so'))
lib.select75.argtypes=[c.c_void_p]*4+[c.c_int,c.c_void_p]
def fast(z,v,o,w):
    assert z.dtype==torch.float32 and z.is_contiguous() and z.shape[0]==8 and v.shape==(8,) and v.is_contiguous()
    assert v.dtype==o.dtype==torch.int32 and o.is_contiguous() and o.shape==(8,512) and w.nbytes>=524416
    err=lib.select75(z.data_ptr(),v.data_ptr(),o.data_ptr(),w.data_ptr(),z.shape[1],torch.cuda.current_stream().cuda_stream)
    if err:raise RuntimeError('select75 failed '+str(err))

def dispatch(z,v,t,r,o,w):
    if not (v.dtype==torch.int32 and v.is_contiguous()):
        v=v.int().contiguous()
    assert t==2048 and r==4
    if not getattr(dispatch,'seen',False):
        dispatch.seen=True
        print('SM75 D QSA select75 K7',flush=True)
    fast(z,v,o,w)
