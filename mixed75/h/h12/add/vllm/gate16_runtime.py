"""Frozen eight-token router projection. Imported by vLLM only in a gated lab clone."""
import ctypes as ct
import re
from pathlib import Path
import torch

CONFIG={'code': 618321, 'flip': 1, 'warps': 8, 'depth': 32, 'cache': 1, 'native': {'torch': '2.14.0+cu130', 'cuda': '13.0', 'fp16_reduced': 'True', 'fp16_acc': 'False'}, 'keep': 4}  # supplied by gate_install.py when the two-device check passes
_live={}
_owner=None
_pool=None
_started=set()
_graph=set()

def settings():
    return dict(torch=str(torch.__version__),cuda=str(torch.version.cuda),
                fp16_reduced=str(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
                fp16_acc=str(getattr(torch.backends.cuda.matmul,'allow_fp16_accumulation',None)))

def eligible(module,x):
    return (module.is_unquantized and module.bias is None and
            module.out_dtype in (None,torch.float16) and x.dtype==torch.float16 and
            x.shape==(8,2048) and x.is_cuda and x.is_contiguous() and x.data_ptr()%16==0)

def _run(x,pointer):
    output=x.new_empty((8,256))
    scratch=x.new_empty((8,8,256)) if CONFIG['warps']<8 else None
    status=_owner.gate16_call(x.data_ptr(),pointer,output.data_ptr(),
                              scratch.data_ptr() if scratch is not None else None,
                              CONFIG['code'],torch.cuda.current_stream(x.device).cuda_stream)
    if status:raise RuntimeError(('H12 router projection failed',status))
    return output

def _validate(mapping):
    # All weights in the actual worker. No RNG state touched and no persistent scratch.
    m0=next(iter(mapping.values()))[1]
    z=torch.arange(16384,device=m0.weight.device,dtype=torch.int32)
    raw=[((z*53+17)%509-254).to(torch.float16).mul_(2**-10),
         ((z*71+29)%257-128).to(torch.float16).mul_(2**-14)]
    for j,u in enumerate(raw):
        x=u.view(8,2048)
        ys=[];refs=[]
        for layer,module,pointer in mapping.values():
            if not eligible(module,x):raise RuntimeError(('H12 gate settings',layer))
            y=module(x)
            if isinstance(y,tuple):
                if len(y)!=2 or y[1] is not None:raise RuntimeError(('H12 gate bias',layer))
                y=y[0]
            if y.dtype!=torch.float16 or y.shape!=(8,256):raise RuntimeError(('H12 gate output',layer))
            refs.append(y);ys.append(_run(x,pointer))
        a=torch.stack(refs).view(torch.int16)
        b=torch.stack(ys).view(torch.int16)
        if not torch.equal(a,b):
            c=(a!=b)
            raise RuntimeError(('H12 worker gate bitdiff',j,int(c.sum()),tuple(c.nonzero()[0].tolist())))

@torch.inference_mode()
def initialize(model,pool):
    global _owner,_pool
    if not __debug__ or CONFIG is None or _live or _owner is not None:
        raise RuntimeError('Invalid H12 router initialization')
    if settings()!=CONFIG['native']:
        raise RuntimeError(('H12 reference settings changed',settings(),CONFIG['native']))
    dev=torch.device('cuda',torch.cuda.current_device())
    if torch.cuda.get_device_capability(dev)!=(7,5) or '2080 Ti' not in torch.cuda.get_device_name(dev):
        raise RuntimeError(('H12 router requires SM75',dev))
    pending={}
    for name,module in model.named_modules():
        m=re.search(r'(?:^|\.)layers\.(\d+)\.mlp\.gate$',name)
        if m is None:continue
        w=module.weight
        if not (w.shape==(256,2048) and w.dtype==torch.float16 and w.device==dev
                and w.is_contiguous() and w.data_ptr()%16==0):
            raise RuntimeError(('H12 gate weight',name,w.shape,w.dtype,w.device))
        pending[id(module)]=(int(m[1]),module,w.data_ptr())
    if len(pending)!=40 or {l for l,m,p in pending.values()}!=set(range(40)):
        raise RuntimeError(('H12 gate layer coverage',len(pending)))
    _owner=ct.CDLL(str(Path(__file__).with_name('gate16.so')))
    _owner.gate16_call.argtypes=[ct.c_void_p]*4+[ct.c_int,ct.c_void_p]
    _owner.gate16_call.restype=ct.c_int
    _validate(pending)
    _pool=pool
    _live.update(pending)
    print('H12 mlp.gate bound',CONFIG['code'],'40/40 layers worker logit bitdiff=0 163840 checked',flush=True)

def try_gate(module,x):
    state=_live.get(id(module))
    if state is None or _pool.hot is None or _pool.hot.live or not eligible(module,x):
        return None
    layer,target,pointer=state
    w=module.weight
    if not (target is module and w.data_ptr()==pointer and x.device==w.device
            and w.shape==(256,2048) and w.dtype==torch.float16 and w.is_contiguous()):
        raise RuntimeError(('H12 stale router binding',layer))
    y=_run(x,pointer)
    graph=torch.cuda.is_current_stream_capturing()
    marks=_graph if graph else _started
    if len(marks)<40:
        marks.add(layer)
        if len(marks)==40:
            print('H12 mlp.gate','graph' if graph else 'active',CONFIG['code'],'40/40 layers',flush=True)
    return y
