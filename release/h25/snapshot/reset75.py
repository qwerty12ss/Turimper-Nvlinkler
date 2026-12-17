from pathlib import Path
import ctypes as C
import torch
P=C.c_void_p
lib=C.CDLL(str(Path(__file__).with_name('ready.so')))
lib.ready75.argtypes=[P]*4+[C.c_int,P]
def fast(z,v,o,w):
    if v.dtype!=torch.int32 or not v.is_contiguous():v=v.int().contiguous()
    assert z.dtype==torch.float32 and z.is_contiguous() and z.shape[0]==8 and v.shape==(8,)
    assert o.dtype==torch.int32 and o.is_contiguous() and o.shape==(8,512)
    assert w.is_contiguous() and w.nbytes>=524416
    err=lib.ready75(z.data_ptr(),v.data_ptr(),o.data_ptr(),w.data_ptr(),z.shape[1],torch.cuda.current_stream().cuda_stream)
    if err:raise RuntimeError('ready75 failed '+str(err))
