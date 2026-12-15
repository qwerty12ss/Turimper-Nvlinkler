import ctypes as C
from pathlib import Path
import torch
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(Path(__file__).with_name('head7.so')))
lib.run7.argtypes=[P,P,P,P,I,I,P]
lib.recover7.argtypes=[P,P,P,I,P]
def head(x,w,ids,method=0):
    assert x.shape==(7,2048) and w.shape==(124160,2048) and ids.ndim==1 and ids.numel()%16==0
    assert x.dtype==w.dtype==torch.float16 and ids.dtype==torch.int32
    assert x.is_contiguous() and w.is_contiguous() and ids.is_contiguous()
    y=x.new_empty((7,ids.numel()))
    rc=lib.run7(x.data_ptr(),w.data_ptr(),ids.data_ptr(),y.data_ptr(),ids.numel(),method,torch.cuda.current_stream().cuda_stream)
    if rc!=0:raise ValueError(('head7',rc))
    return y
def recover(idx,ids):
    assert idx.is_contiguous() and idx.shape==(7,16) and idx.dtype in [torch.int32,torch.int64]
    y=ids.new_empty((7,16))
    rc=lib.recover7(idx.data_ptr(),ids.data_ptr(),y.data_ptr(),idx.element_size(),torch.cuda.current_stream().cuda_stream)
    if rc!=0:raise ValueError(('recover7',rc))
    return y
