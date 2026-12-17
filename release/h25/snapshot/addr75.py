import ctypes as C
from pathlib import Path
import torch
P=C.c_void_p
class D(C.Structure):
    _fields_=[('src',P),('dst',P),('s0',C.c_int64),('s1',C.c_int64),('page',C.c_uint32)]
dll=C.CDLL(str(Path(__file__).with_name('offsets.so')))
dll.prepare24.argtypes=[D,D,D,P,P]
def fill(slots,out,layout,workspace=None):
    args=[D(s.data_ptr(),d.data_ptr(),*params) for s,d,params in zip(slots,out,layout)]
    rc=dll.prepare24(*args,0 if workspace is None else workspace.data_ptr(),torch.cuda.current_stream().cuda_stream)
    if rc: raise RuntimeError(('address kernel',rc))
def apply(raw,comp,kv,workspace=None):
    group=(raw,comp,kv)
    src,layout=[],[]
    for cache,slots in group:
        assert cache.shape[2]==1 and cache.stride(-1)==1 and slots.numel()==8
        assert slots.dtype in (torch.int64,torch.int32) and 0<cache.shape[1]<=0xffffffff
        src.append(slots.long().contiguous().view(8))
        layout.append((cache.stride(0),cache.stride(1),cache.shape[1]))
    dst=src[0].new_empty((3,8)).unbind()
    fill(src,dst,layout,workspace)
    if not getattr(apply,'seen',False):
        print('H6 offset24', layout,flush=True)
        apply.seen=True
    return dst
