"""Only dense GDN GEMMs. All TP communication stays in vLLM; no extra packed weights."""
import ctypes as ct
from pathlib import Path
import json
import torch

here=Path(__file__).resolve().parent
P,I,U=ct.c_void_p,ct.c_int,ct.c_size_t
lib=ct.CDLL(str(here/'dense5.so'))
lib.version5.argtypes=[];lib.version5.restype=U
lib.create5.argtypes=[I];lib.create5.restype=P
lib.close5.argtypes=[P];lib.close5.restype=None
lib.list5.argtypes=[P,U,P];lib.list5.restype=I
lib.run5.argtypes=[I,I]+[P]*7
class Rec(ct.Structure):
    _fields_=[('algo',ct.c_uint64*8),('bytes',ct.c_uint64),('id',I),('split',I)]
assert ct.sizeof(Rec)==80
def methods(handle):
    candidates={key:dict(mode=j) for j,key in enumerate(('direct8','direct16','stage1','stage3'),1)}
    for cap in (0,1<<20,4<<20):
        recs=(Rec*32)()
        count=lib.list5(handle,cap,recs)
        if count<0:
            print('cuBLASLt heuristic unavailable',count,cap,flush=True)
            continue
        for r in recs[:count]:
            import hashlib
            key=f'lt{r.id}_'+hashlib.sha256(bytes(r)).hexdigest()[:10]
            candidates[key]=dict(mode=0,algo=bytes(r).hex(),version=lib.version5(),workspace=r.bytes)
    return candidates

class Op:
    def __init__(self,n,conf,handle=None):
        self.n=n
        self.mode=conf['mode']
        self.handle=self.rec=self.workspace=None
        if not self.mode:
            if lib.version5()!=conf['version']:
                raise RuntimeError('cuBLASLt version differs from H10 microbench')
            self.rec=Rec.from_buffer_copy(bytes.fromhex(conf['algo']))
            self.handle=handle or lib.create5(n)
            if not self.handle:raise RuntimeError('cannot create Lt descriptors')
            if self.rec.bytes:
                self.workspace=torch.empty(self.rec.bytes,dtype=torch.uint8,device='cuda')
    def execute(self,x,w,y):
        rc=lib.run5(self.n,self.mode,self.handle,ct.byref(self.rec) if self.rec else None,
             self.workspace.data_ptr() if self.workspace is not None else None,
             x.data_ptr(),w.data_ptr(),y.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(f'H10 GDN launch returned {rc} for {self.mode} n={self.n}')

_choices=None
_ops={}
_printed=set()
_captured={}
def maybe(layer,x,bias):
    global _choices
    if bias is not None or not x.is_cuda or x.dtype!=torch.half or x.ndim!=2:
        return None
    if _choices is None:_choices=json.loads((here/'h10_gdn5.json').read_text())
    op='out' if layer.prefix.endswith('.linear_attn.out_proj') else 'qkvz'
    spec=_choices.get(op)
    if not spec:return None
    n=2048 if op=='out' else 6144
    w=layer.weight
    if (w.shape!=(n,2048) or w.dtype!=torch.half or not w.is_contiguous()
          or not x.is_contiguous() or x.shape[1]!=2048 or x.device!=w.device):
        return None
    key=(x.device.index,n)
    # Construct handles outside capture during prefill/warmup, one per device and shape.
    if key not in _ops:
        if torch.cuda.is_current_stream_capturing():return None
        _ops[key]=Op(n,spec)
    if x.shape[0]!=8 or x.data_ptr()%16 or w.data_ptr()%16:return None
    y=x.new_empty((8,n))
    _ops[key].execute(x,w,y)
    k=key+(torch.cuda.is_current_stream_capturing(),)
    if k[-1]:
        import wide
        key2=key+(wide.mode,)
        _captured[key2]=_captured.get(key2,0)+1
        if _captured[key2]==30:print('H10.5 captured',wide.mode,op,'layers=30','mode',spec['mode'],flush=True)
    if k not in _printed:
        print('H10.5 GDN',op,'mode',spec['mode'],'capture',k[-1],flush=True)
        _printed.add(k)
    return y
