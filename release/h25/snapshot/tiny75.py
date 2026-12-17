import ctypes as c,torch
from pathlib import Path
lib=c.CDLL(str(Path(__file__).parent/'.build/tiny75.so'))
ptr=c.c_void_p
lib.mm8.argtypes=[ptr]*3+[c.c_int]*3+[ptr]
mask=c.CDLL(str(Path(__file__).parent/'.build/mask75.so'))
mask.route64.argtypes=[ptr]*5+[c.c_int,ptr]
def mm(x,w,warps):
 n,k=w.shape
 assert x.shape==(8,k) and x.dtype==w.dtype==torch.float16 and w.is_contiguous() and x.is_contiguous()
 y=x.new_empty((8,n))
 rc=lib.mm8(x.data_ptr(),w.data_ptr(),y.data_ptr(),n,k,warps,torch.cuda.current_stream().cuda_stream)
 if rc:raise RuntimeError(rc)
 return y
def align(ids,mapped,offset):
 if not getattr(align,"seen",False):
  print("SM75 mask active",torch.cuda.current_device(),flush=True);align.seen=True
 assert ids.shape==mapped.shape==(8,8) and ids.dtype==mapped.dtype==torch.int32 and ids.is_contiguous() and mapped.is_contiguous()
 s,e,n=[ids.new_empty((k,)) for k in (512,64,1)]
 rc=mask.route64(ids.data_ptr(),mapped.data_ptr(),s.data_ptr(),e.data_ptr(),n.data_ptr(),offset,torch.cuda.current_stream().cuda_stream)
 if rc:raise RuntimeError(rc)
 return s,e,n
lib.send16.argtypes=[ptr]*3+[c.c_int]*3+[ptr]
lib.recv16.argtypes=[ptr]*3+[c.c_int,ptr]
def merge(v,ids,base,gather):
 if not getattr(merge,"seen",False):
  print("SM75 fused candidate allgather active",base,flush=True);merge.seen=True
 assert ids.shape==v.shape==(7,16) and v.is_contiguous() and ids.is_contiguous()
 assert v.dtype in (torch.float16,torch.float32) and ids.dtype in (torch.int32,torch.int64)
 s=torch.cuda.current_stream().cuda_stream
 packet=torch.empty(224,dtype=torch.int32,device=v.device)
 rc=lib.send16(v.data_ptr(),ids.data_ptr(),packet.data_ptr(),base,v.element_size(),ids.element_size(),s)
 if rc:raise RuntimeError(rc)
 packed=gather(packet,dim=0)
 assert packed.is_contiguous() and packed.shape==(448,)
 values=v.new_empty((7,32));idx=ids.new_empty((7,32),dtype=torch.int64)
 rc=lib.recv16(packed.data_ptr(),values.data_ptr(),idx.data_ptr(),v.element_size(),s)
 if rc:raise RuntimeError(rc)
 return values,idx
