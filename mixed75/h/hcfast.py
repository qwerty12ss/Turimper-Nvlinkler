"""SM75 implementation of the eight-row hyperconnection projections."""
from pathlib import Path
import ctypes as C
import torch
lib=C.CDLL(str(Path(__file__).with_name('hc75.so')))
P=C.c_void_p
I=C.c_int
lib.runup.argtypes=[P]*6+[I,P]
lib.rundn.argtypes=[P]*3+[I,I,I,P]
def ptr(x):
    return 0 if x is None else x.data_ptr()
def stream():
    return torch.cuda.current_stream().cuda_stream
def check(rc):
    if rc:raise RuntimeError('HC75 CUDA error %d'%rc)
def pack4(w):
    return w.view(4,512,4,8,4,4,2).permute(1,3,0,2,5,4,6).contiguous().view_as(w)
def unpack4(w):
    return w.view(512,8,4,4,4,4,2).permute(2,0,3,1,5,4,6).contiguous().view_as(w)
def pack(w):
    n,k=w.shape
    return w.view(n//16,2,8,k//32,4,4,2).permute(0,3,1,2,5,4,6).contiguous().view_as(w)
def up(x,w,xn,v,audit=False):
    y=x.new_empty((8,2048))
    gate=torch.empty_like(xn) if audit else None
    prob=torch.empty_like(xn,dtype=torch.float32) if audit else None
    check(lib.runup(ptr(x),ptr(w),ptr(xn),ptr(y),ptr(gate),ptr(prob),v,stream()))
    return (y,gate,prob) if audit else y
def parts(x,w,v,count=8):
    n=w.shape[0]
    z=x.new_empty((count,8,n))
    check(lib.rundn(ptr(x),ptr(w),ptr(z),n,v,count,stream()))
    return z
lib.finishdn.argtypes=[P]*4+[I,I,P]
def finish(p,audit=False):
    s,_,n=p.shape
    low=p.new_empty((8,256))
    inj=p.new_empty((8,4)) if n>256 else None
    raw=p.new_empty((8,n)) if audit else None
    check(lib.finishdn(ptr(p),ptr(low),ptr(inj),ptr(raw),n,s,stream()))
    return (low,inj,raw) if audit else (low,inj)
def unpack(w):
    n,k=w.shape
    return w.view(n//16,k//32,2,8,4,4,2).permute(0,2,3,1,5,4,6).contiguous().view_as(w)
# Even-numbered projections use half accumulation. The final choices are
# tied to the reference cuBLAS kernel on this SM75 / eight-row profile.
UP=3
DOWN=3
SPLITS=8
weights=[]
packed=False
def dlayer(m):
    return m.input_mix_weight_down_block_inject if m.use_combine else m.input_mix_weight_down
def install(model):
    assert not weights and torch.cuda.get_device_capability()==(7,5)
    layers=[m for m in model.modules() if type(m).__name__=='GatedResidual' and hasattr(m,'hc_lowrank')]
    assert len(layers)==81,len(layers)
    for m in layers:
        dw=dlayer(m).weight
        uw=m.input_mix_weight_up.weight
        assert m.hc_count==4 and m.hc_lowrank==256 and m.hidden_size==2048
        assert tuple(dw.shape)==(272 if m.use_combine else 256,8192) and tuple(uw.shape)==(8192,256)
        for w,v in ((dw,DOWN),(uw,UP)):
            assert w.is_cuda and w.dtype==torch.float16 and w.is_contiguous()
            if v//2 in (1,3):
                weights.append(w.detach())
        m._hc75=True
    assert len(set(w.data_ptr() for w in weights))==len(weights)
    print("HC75 enabled",len(layers),UP,DOWN,len(weights),flush=True)
def layout(want_packed):
    global packed
    if want_packed==packed:return
    assert not torch.cuda.is_current_stream_capturing()
    fn=pack if want_packed else unpack
    for w in weights:
        if UP//2==3 and w.shape[1]==256:w.copy_((pack4 if want_packed else unpack4)(w))
        else:w.copy_(fn(w))
    packed=want_packed
def run(m,xn,audit=False):
    assert xn.dtype==torch.float16 and xn.shape==(8,8192) and xn.is_contiguous()
    if DOWN>=0:
        p=parts(xn,dlayer(m).weight,DOWN,SPLITS)
        if audit:low,inj,raw=finish(p,True)
        else:low,inj=finish(p)
    elif audit:
        from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu
        raw=dlayer(m)(xn)
        low=hc_silu(raw[:,:256],4)
        inj=raw[:,256:260] if m.use_combine else None
    else:
        low,inj=m._down_and_inject(xn)
    w=m.input_mix_weight_up.weight
    if audit:
        y,gate,prob=up(low,w,xn,UP,True)
        return y,inj,raw,low,gate,prob
    return up(low,w,xn,UP),inj
def eager(m,xn):
    # A rare non-graphed step during a packed decode must never use
    # permuted weights as ordinary row-major matrices.
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu,hc_gate_mix
    if DOWN//2==1:
        raw=torch.nn.functional.linear(xn,unpack(dlayer(m).weight))
        low,inj=hc_silu(raw[:,:256],4),raw[:,256:260] if m.use_combine else None
    else:low,inj=m._down_and_inject(xn)
    if UP//2 in (1,3):
        w=(unpack4 if UP>=6 else unpack)(m.input_mix_weight_up.weight)
        y=hc_gate_mix(xn,torch.nn.functional.linear(low,w),4)
    else:y=m._up_gate_mix(low,xn)
    return y,inj
