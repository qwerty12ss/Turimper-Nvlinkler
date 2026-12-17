"""Private SM75 Q graph. All arrays are CUDA tensors on the same stream."""
import ctypes as ct,torch
from pathlib import Path
lib=ct.CDLL(str(Path(__file__).with_name('shortlist.so')))
P,I=ct.c_void_p,ct.c_int
lib.pack19.argtypes=[P,P,P,I,P,I,I,P]
lib.merge19.argtypes=lib.choose19.argtypes=[P]*4
def check(err):
    if err:raise RuntimeError(('H19 shortlist',err))
def pack(v,loc,active,base):
    assert v.shape==loc.shape==(7,32) and active.dtype==torch.int32
    assert active.is_contiguous() and v.is_contiguous() and loc.is_contiguous()
    assert v.dtype in (torch.float16,torch.float32) and loc.dtype in (torch.int32,torch.int64)
    packet=active.new_empty((256,))
    check(lib.pack19(v.data_ptr(),loc.data_ptr(),active.data_ptr(),base,packet.data_ptr(),v.element_size(),loc.element_size(),torch.cuda.current_stream().cuda_stream))
    return packet
def merge(p):
    assert p.is_contiguous() and p.numel()==512 and p.dtype==torch.int32
    ids=p.new_empty((9,16),dtype=torch.int64);v=p.new_empty((9,16),dtype=torch.float32)
    check(lib.merge19(p.data_ptr(),ids.data_ptr(),v.data_ptr(),torch.cuda.current_stream().cuda_stream))
    return ids,v
def choose(ids,v,s):
    assert ids.shape==v.shape==(1,9,16) and s.shape==(1,9,16,16)
    assert ids.dtype==torch.int64 and s.dtype==v.dtype==torch.float32
    assert ids.is_contiguous() and s.is_contiguous() and v.is_contiguous()
    check(lib.choose19(ids.data_ptr(),v.data_ptr(),s.data_ptr(),torch.cuda.current_stream().cuda_stream))
    return ids[:,:7],v[:,:7],s[:,:7]
