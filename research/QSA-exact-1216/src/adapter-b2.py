"""K7 single-request local QSA on SM75. Fallback to the original path before launch."""
import torch,ctypes as C
from pathlib import Path
import window18
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(Path(__file__).with_name('exact.so')))
lib.fused.argtypes=[P]*8+[I]*8+[P,P];lib.fused.restype=I
lib.select_exact.argtypes=[P]*4+[I]*3+[P];lib.select_exact.restype=I
def eligible(q,k,t,v,z,o,w,r,wide):
 if not torch.cuda.is_current_stream_capturing() or window18.arm not in ('b','s'):return False
 keys,pos=wide.last_keys
 return (q.shape==(8,4,128) and k.shape[1]==576 and k.stride(1)==128 and q.stride(0)==4*q.stride(1)
   and q.stride(-1)==k.stride(-1)==1 and q.stride(1)%8==k.stride(0)%8==0 and q.data_ptr()%32==k.data_ptr()%32==0
   and q.dtype==k.dtype==keys.dtype==torch.float16 and keys.is_contiguous() and keys.numel()>=1024
   and t.dtype==v.dtype==wide.tree.dtype==torch.int32 and t.stride(-1)==1 and v.is_contiguous() and v.numel()==8
   and wide.tree.is_contiguous() and wide.tree.numel()>=128 and pos.dtype in (torch.int32,torch.int64)
   and z.is_contiguous() and z.dtype==torch.float32 and z.shape[0]==8 and z.shape[1]<=137088 and z.shape[1]%576==0
   and o.shape==(8,512) and o.is_contiguous() and o.dtype==(torch.int32 if r==-1 else torch.int64)
   and w is not None and w.is_contiguous() and w.nbytes>=524416 and w.data_ptr()%16==0)
def apply(q,k,t,v,z,o,w,r,wide):
 st=torch.cuda.current_stream().cuda_stream
 check=lib.fused(*(a.data_ptr() for a in (q,k,t,v,z,*wide.last_keys,wide.tree)),z.shape[1],q.stride(0),q.stride(1),k.stride(0),576,r,0,6,st,w.data_ptr())
 if check:raise RuntimeError(('score + bins',check))
 check=lib.select_exact(z.data_ptr(),v.data_ptr(),o.data_ptr(),w.data_ptr(),z.shape[1],r,6,st)
 if check:raise RuntimeError(('exact top512',check))
 window18.count['exact512']+=1
