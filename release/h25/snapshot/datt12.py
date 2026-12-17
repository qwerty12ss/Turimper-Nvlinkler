"""DFlash2 K7 SM75, TP2 rank-local segmented attention for the H11K test engine."""
from pathlib import Path
import ctypes as C
import torch

here=Path(__file__).parent
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(here/'libdatt12.so'))
fn=lib.att12
fn.argtypes=[I]+[P]*10+[I]*5+[C.c_float,P]
fn.restype=I
seen=set()
candidate=None
def launch(which,q,k,v,table,lens,starts,so,sm,sl,scratch,scale):
    rc=fn(which,q.data_ptr(),k.data_ptr(),v.data_ptr(),table.data_ptr(),
          lens.data_ptr(),starts.data_ptr(),so.data_ptr(),sm.data_ptr(),sl.data_ptr(),
          scratch.data_ptr() if scratch is not None else 0,
          k.shape[1],k.stride(0),k.stride(1),q.stride(0),q.stride(1),scale,
          torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('H12 segmented attention',rc))

def apply(q,k,v,table,lens,starts,so,sm,sl,scale):
    global candidate
    if candidate is None:
        candidate=int((here/'datt12.choice').read_text())
    if candidate<0:return False
    if not (q.shape==(8,8,128) and k.ndim==4 and k.shape[-2:]==(1,128) and v.shape==k.shape
            and k.stride()==v.stride() and 16<=k.shape[1]<=16384 and k.shape[1]%16==0
            and q.is_cuda and q.dtype==k.dtype==v.dtype==torch.float16
            and q.stride(-1)==k.stride(-1)==1 and q.stride(0)%8==q.stride(1)%8==k.stride(0)%8==k.stride(1)%8==0
            and q.data_ptr()%16==k.data_ptr()%16==v.data_ptr()%16==0 and k.stride(1)>=128
            and so.dtype==sm.dtype==sl.dtype==torch.float32 and so.shape[0]>=8 and so.shape[1:]==(8,16,128)
            and sm.shape==sl.shape and sm.shape[0]>=8 and sm.shape[1:]==(8,16)
            and so.is_contiguous() and sm.is_contiguous() and sl.is_contiguous()
            and table.dtype==lens.dtype==starts.dtype==torch.int32 and lens.numel()==1 and starts.numel()==2
            and starts.is_contiguous() and table.shape[0]==1 and table.stride(-1)==1
            and all(a.device==q.device for a in (k,v,table,lens,starts,so,sm,sl))):
        if 'miss' not in seen:
            print('H12 DFlash attention fallback',q.shape,k.shape,so.shape,sm.shape,lens.shape,
                  q.stride(),k.stride(),k.dtype,starts.dtype,starts.shape,table.shape,flush=True)
            seen.add('miss')
        return False
    if 'go' not in seen:
        print('H12 DFlash attention SM75',candidate,q.shape,k.shape,k.stride(),q.stride(),flush=True)
        seen.add('go')
    scratch=torch.empty((4,130,16,16),dtype=torch.float32,device=q.device) if candidate>=3 else None
    if candidate==22:
        import lens15
        if lens15.run(q,k,v,table,lens,starts,so,sm,sl,scratch,scale):
            return 2
    launch(candidate,q,k,v,table,lens,starts,so,sm,sl,scratch,scale)
    return True
