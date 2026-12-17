from pathlib import Path
import ctypes as C
import torch
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(Path(__file__).with_name('head10.so')))
lib.run10.argtypes=[P]*6+[I,I,P]
lib.prepack10.argtypes=[P]*3
def prepack(w):
    a=torch.empty_like(w)
    rc=lib.prepack10(w.data_ptr(),a.data_ptr(),torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('pack head',rc))
    return a
def project(x,w,rank,mode,write_all,need_tiles=True):
    assert x.is_contiguous() and w.is_contiguous() and x.shape==(8,2048) and w.shape==(124160,2048)
    assert w.dtype==x.dtype==torch.half and w.device==x.device and x.is_cuda
    keys=x.new_empty((8,61),dtype=torch.int32)
    y=x.new_empty((8,124160)) if write_all else None
    tiles=x.new_empty((8,61,2),dtype=torch.float32) if need_tiles else None
    p=x.new_empty((8,2),dtype=torch.float32)
    rc=lib.run10(x.data_ptr(),w.data_ptr(),keys.data_ptr(),y.data_ptr() if write_all else 0,
        tiles.data_ptr() if need_tiles else 0,p.data_ptr(),rank*124160,mode,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('head10',rc))
    return p,tiles,y
