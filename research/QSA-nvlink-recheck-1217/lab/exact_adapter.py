"""K7 single-request local QSA on SM75. Fallback to the original path before launch."""
import torch,ctypes as C
from pathlib import Path
import window18
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(Path(__file__).with_name('exact.so')))
from addr75 import D
import weakref
lib.prepare_exact.argtypes=[D,D,D,P,P];lib.prepare_exact.restype=I
lib.run_exact.argtypes=[P]*8+[I]*7+[P]*3;lib.run_exact.restype=I
_ready=None
def prepare(args,w):
 global _ready
 _ready=None
 if window18.arm not in ('b','s') or not torch.cuda.is_current_stream_capturing():return False
 if not (w.is_contiguous() and w.nbytes>=524416 and w.data_ptr()%16==0):return False
 st=torch.cuda.current_stream().cuda_stream
 check=lib.prepare_exact(*args,w.data_ptr(),st)
 if check:raise RuntimeError(('offsets + clear',check))
 _ready=weakref.ref(w),st
 return True
def eligible(q,k,t,v,z,o,w,r,wide):
 if not torch.cuda.is_current_stream_capturing() or window18.arm not in ('b','s'):return False
 keys,pos=wide.last_keys
 return (r in (-1,0,1) and q.shape==(8,4,128) and k.shape[1]==576 and k.stride(1)==128 and q.stride(0)==4*q.stride(1)
   and q.stride(-1)==k.stride(-1)==1 and q.stride(1)%8==k.stride(0)%8==0 and q.data_ptr()%32==k.data_ptr()%32==0
   and q.dtype==k.dtype==keys.dtype==torch.float16 and keys.is_contiguous() and keys.numel()==1024 and keys.data_ptr()%16==0 and pos.numel()>=1
   and t.dtype==v.dtype==wide.tree.dtype==torch.int32 and t.stride(-1)==1 and v.is_contiguous() and v.numel()==8
   and wide.tree.is_contiguous() and wide.tree.shape==(8,16) and pos.dtype in (torch.int32,torch.int64)
   and z.is_contiguous() and z.dtype==torch.float32 and z.shape[0]==8 and z.shape[1]<=137088 and z.shape[1]%576==0
   and o.shape==(8,512) and o.is_contiguous() and o.dtype==(torch.int32 if r==-1 else torch.int64)
   and w is not None and w.is_contiguous() and w.nbytes>=524416 and w.data_ptr()%16==0)
def apply(q,k,t,v,z,o,w,r,wide):
 global _ready
 st=torch.cuda.current_stream().cuda_stream
 cleared=_ready is not None and _ready[0]() is w and _ready[1]==st
 _ready=None
 check=lib.run_exact(*(a.data_ptr() for a in (q,k,t,v,z,*wide.last_keys,wide.tree)),
                     z.shape[1],q.stride(0),q.stride(1),k.stride(0),576,r,int(cleared),
                     o.data_ptr(),w.data_ptr(),st)
 if check:raise RuntimeError(('exact top512',check))
 window18.count['exact512']+=1
 if cleared:window18.count['jointclear']+=1
