"""Experimental QSA adapters. Import from a laboratory copy only."""
import ctypes as C
from pathlib import Path
import torch

P=C.c_void_p
I=C.c_int
here=Path(__file__).resolve().parent
def bind(so,name,np,ni):
    f=getattr(C.CDLL(str(so)),name)
    f.argtypes=[P]*np+[I]*ni+[P];f.restype=I
    return f
def issue(f,*a):
    rc=f(*(x.data_ptr() if torch.is_tensor(x) else x for x in a),torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError((f.__name__,rc))

tail=bind(here/'tail11.so','run11',8,7)
twelve=bind(here/'qsa12.so','run12',8,8)
seen12=set()
# One fixed CUDA graph per mode. Select only on worker startup.
import os as _h13_os
_H13_CODES={4:19,5:28,3:29}
_H13_CFG={m:int(_h13_os.environ.get("H13_QSA_"+m,"4")) for m in "BS"}
if any(w not in _H13_CODES for w in _H13_CFG.values()):
    raise ValueError("H13_QSA_B and H13_QSA_S must be 3, 4 or 5")
retry=bind(here/'libqsa11.so','pre11',7,5)

def score(q,k,t,v,z,page,r,keys,pos,tree,order):
    assert q.shape==(8,4,128) and k.shape[1]==page and q.stride(0)==4*q.stride(1)
    assert q.dtype==k.dtype==keys.dtype==torch.float16
    assert keys.is_contiguous() and keys.numel()==1024 and keys.data_ptr()%16==0
    assert t.dtype==v.dtype==tree.dtype==torch.int32 and pos.dtype in (torch.int32,torch.int64)
    assert pos.numel()>=1 and tree.shape==(8,16) and tree.is_contiguous() and v.numel()==8 and v.is_contiguous()
    assert k.stride(1)==128 and q.stride(-1)==k.stride(-1)==t.stride(-1)==1 and z.is_contiguous()
    assert z.dtype==torch.float32 and z.shape[0]==8 and z.shape[1]%page==0 and page%16==0
    assert q.data_ptr()%32==0 and k.data_ptr()%32==0
    if order==0 and page==576:
        mode='B' if r==-1 else 'S'
        warps=_H13_CFG[mode]
        code=_H13_CODES[warps]
        if r not in seen12:
            print("H13 QSA",mode,"rank",r,"warps",warps,"id",code,flush=True)
            seen12.add(r)
        issue(twelve,q,k,t,v,z,keys,pos,tree,z.shape[1],q.stride(0),q.stride(1),k.stride(0),page,r,order,code)
    else:issue(tail,q,k,t,v,z,keys,pos,tree,z.shape[1],q.stride(0),q.stride(1),k.stride(0),page,r,order)

def compact(q,k,t,v,z,o,m,order):
    R=len(q)
    if not (order==2 and R and R<=4096 and R%16==0 and q.shape[1:]==(4,128)
            and q.dtype==k.dtype==torch.float16 and k.shape[1]%64==0 and k.stride(1)==128 and k.stride(-1)==1
            and k.stride(0)%8==0 and q.data_ptr()%32==0 and k.data_ptr()%32==0
            and t.shape[0]==1 and t.stride(-1)==1 and t.dtype==v.dtype==o.dtype==torch.int32 and v.numel()==R
            and o.shape==(R,512) and z.dtype==torch.float32 and z.shape[0]==R and 4096<=z.shape[1]<=1048576
            and z.shape[1]%64==0 and m.nbytes>=R*1044 and m.data_ptr()%32==0
            and all(x.is_contiguous() for x in (q,v,z,o,m))):
        return False
    issue(retry,q,k,t,v,z,o,m,R,z.shape[1],k.stride(0),k.shape[1],2)
    return True

def pair_rendezvous(group,rank,merge):
    import torch.distributed._symmetric_memory as sym
    buf=sym.empty((2,8,512),dtype=torch.int64,device=torch.device('cuda',torch.cuda.current_device()))
    handle=sym.rendezvous(buf,group)
    return DoubleBuffer(buf,handle,rank,merge)

class DoubleBuffer:
    """A fixed even number of ordered layers. Publication n+1 retires slot n."""
    def __init__(self,buf,handle,rank,merge):
        self.buf=buf
        self.local=tuple(buf.unbind(0))
        self.peer=tuple(handle.get_buffer(rank^1,(2,8,512),torch.int64).unbind(0))
        self.rank=rank
        self.handle=handle
        self.lib=merge
    def merge(self,slot,out):
        self.handle.barrier(channel=slot)
        issue(self.lib,self.local[slot],self.peer[slot],out)

_seen=set()
def captured(mode,order):
    if mode in _seen:return
    print('H11 QSA8 parallel tail captured',torch.cuda.current_device(),mode,'order',order,flush=True)
    _seen.add(mode)
_audit=None
def audit(m,rows,dst):
    global _audit
    if _audit is None:_audit=bind_audit()
    rc=_audit(m.data_ptr(),rows,dst.data_ptr(),torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(rc)
def bind_audit():
    f=C.CDLL(str(here/'audit11.so')).measure11
    f.argtypes=[P,I,P,P];f.restype=I
    return f
