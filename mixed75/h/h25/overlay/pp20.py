"""Private SM75 TP2 overlay. One live prefill at a time."""
from pathlib import Path
import ctypes as c
import torch
ROOT=Path(__file__).resolve().parent
mode=0
lib=None
def begin(cfg,rank):
    global mode,lib,counts,deltas,shadow,hook,track
    mode=int(cfg.get('pp20',0));shadow=cfg.get('shadow20',False)
    counts=[0,0];deltas=[];hook=None;track=bool(cfg.get('audit')) or shadow
    if mode and lib is None:
        lib=c.CDLL(str(ROOT/'mix.so'))
        p=c.c_void_p
        lib.merge.argtypes=[p]*6+[c.c_int,p];lib.stable.argtypes=[p]*3+[c.c_int,p]
    if cfg.get('watch20'):
        import types
        a=types.ModuleType('watch20')
        exec(compile((ROOT/'watch20.py').read_text(),'watch20.py','exec'),a.__dict__)
        hook=a.attach(cfg,rank)
    if mode>=4:
        import types
        a=types.ModuleType('extras')
        exec(compile((ROOT/'extras.py').read_text(),'extras.py','exec'),a.__dict__)
        other=a.attach(cfg,rank)
        first=hook
        def close():
            other()
            if first:first()
        hook=close
def finish():
    global mode,hook,shadow,track
    if hook:hook();hook=None
    bad=int(torch.stack(deltas).sum()) if deltas else 0
    if track:print('PP20 hits',torch.cuda.current_device(),mode,*counts,len(deltas),bad,flush=True)
    mode=0;shadow=track=False
    assert bad==0
def special(layer,x,ids,w,live):
    return mode&1 and live and 0<layer<39 and x.shape==(4608,2048) and ids.shape==(4608,8) and w.shape==ids.shape and x.dtype==torch.float16 and ids.dtype==torch.int32 and w.dtype==torch.float32 and all(t.is_contiguous() for t in (x,ids,w)) and not torch.cuda.is_current_stream_capturing()
def raw(ys,out,ids,m):
    return ys
def join(part,y,ids,m,w,o):
    assert part.shape==(4608,8,2048) and m.shape==(256,)
    assert all(t.is_contiguous() for t in (part,y,ids,m,w,o))
    assert y.dtype==part.dtype==o.dtype==torch.float16 and w.dtype==torch.float32 and ids.dtype==m.dtype==torch.int32
    assert y.numel()==part.numel() and o.numel()==4608*2048 and not (part.data_ptr()|y.data_ptr()|o.data_ptr())%16
    dst=torch.empty_like(o) if shadow else o
    rc=lib.merge(*(t.data_ptr() for t in (y,part,ids,m,w,dst)),0,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(rc)
    if track:counts[0]+=1
    if shadow:
        import vllm._custom_ops as ops
        from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
        tmp=torch.empty_like(o)
        ops.moe_sum(part,tmp,ids,m)
        moe_fused_mul_sum(y.view_as(part),w,o,ids,torch.where(m<0,0,-1).int())
        o.add_(tmp)
        deltas.append((o.view(torch.int16)!=dst.view(torch.int16)).any())
def sort(rows,exp,n,tile,count,old):
    if not (mode&2 and count==36864 and tile==64 and rows.is_contiguous() and exp.is_contiguous() and n.numel()==1 and all(t.dtype==torch.int32 for t in (rows,exp,n)) and not torch.cuda.is_current_stream_capturing()):
        return old(rows,exp,n,tile,count)
    r=rows.clone() if shadow else rows
    rc=lib.stable(r.data_ptr(),exp.data_ptr(),n.data_ptr(),exp.numel(),torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(rc)
    if track:counts[1]+=1
    if shadow:
        old(rows,exp,n,tile,count)
        deltas.append((r!=rows).any())

def jadd(a,b):
    return a+b

# Enable before the first request in a fresh lab.
import sys,warm20
warm20.enable(sys.modules[__name__])
import short20
short20.enable(sys.modules[__name__])
import policy20
policy20.enable(sys.modules[__name__])
