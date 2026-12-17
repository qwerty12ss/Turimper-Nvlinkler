"""Instrument only the K7 modular expert call. Context is per-thread/task and strictly scoped.
All other routes use ordinary top8 and ordinary mask preparation. Never cache plans by address."""
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as C
import torch

code=0  # injected by upgrade.py
_api=None
_seen=set()
_active=ContextVar("h12_route",default=None)

@contextmanager
def planning(runner,logits):
    layer=None
    if tuple(logits.shape)==(8,256) and logits.dtype==torch.float16 and logits.is_cuda:
        import k7_routes
        w=getattr(runner.routed_experts,'w13_weight',None)
        if (torch.is_tensor(w) and k7_routes.pool is not None and not k7_routes.pool.hot.live
                and getattr(runner.router,'eplb_state',None) is None
                and getattr(runner.router,'capture_fn',None) is None
                and runner._quant_method.topk_indices_dtype in (None,torch.int32)):
            layer=k7_routes.MAP.get(w.data_ptr())
    ctx=[layer,None] if layer is not None and 1<=layer<=38 else None
    token=_active.set(ctx)
    try:
        yield
        if ctx is not None and ctx[1] is not None:
            raise RuntimeError('H12 fused plan not consumed')
    finally:
        _active.reset(token)

def produce(x,p,ids,src,normalize,pad):
    global _api
    ctx=_active.get()
    if ctx is None:return False
    assert ctx[1] is None
    import mixed
    import k7_routes as routes
    if _api is None:
        P=C.c_void_p
        I=C.c_int
        so=C.CDLL(str(Path(__file__).with_name('select7_h12.so')))
        fn=so.select12_call
        fn.argtypes=[P]*4+[I]+[P]*7+[I,I,P]
        fn.restype=I
        _api=fn
    l=ctx[0]
    _,fmt,backup=mixed.bank[l]
    assert fmt.dtype==torch.int32 and fmt.is_contiguous() and fmt.numel()==256
    tracing=routes.collector is not None
    logical=(routes.masked if tracing else routes.current)[l]
    original=routes.current[l].data_ptr() if tracing else 0
    tasks=ids.new_empty(64,4)
    count=ids.new_empty(6)
    assert x.device==ids.device==logical.device==fmt.device==mixed.stats.device
    stream=torch.cuda.current_stream().cuda_stream
    rc=_api(x.data_ptr(),p.data_ptr(),ids.data_ptr(),src.data_ptr(),int(normalize),
            pad.data_ptr() if pad is not None else None,fmt.data_ptr(),logical.data_ptr(),original,
            tasks.data_ptr(),count.data_ptr(),mixed.stats[1,l].data_ptr(),backup,code,stream)
    if rc!=0:raise RuntimeError(('H12 fused selection',rc))
    ctx[1]=(ids,logical,(tasks,count),stream,tracing)
    return True

def consume(l,ids,routes):
    ctx=_active.get()
    if ctx is None or ctx[1] is None:return None
    source,logical,plan,stream,trace=ctx[1]
    assert l==ctx[0] and source.data_ptr()==ids.data_ptr()
    assert ids.shape==source.shape and ids.stride()==source.stride() and ids.device==source.device
    assert stream==torch.cuda.current_stream().cuda_stream
    assert trace==(routes.collector is not None)
    assert logical.data_ptr()==(routes.masked if trace else routes.current)[l].data_ptr()
    ctx[1]=None
    _seen.add(l)
    if len(_seen)==38 and not getattr(consume,'reported',False):
        consume.reported=True
        print('H12 top8 joint verified active',code,'38/38 layers',flush=True)
    return logical,plan
