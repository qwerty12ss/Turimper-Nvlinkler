"""Runtime for tested DFlash2 P13 matrices, SM75 TP2 K7 only."""
from pathlib import Path
import ctypes as C
import torch
import json
import p13

D=Path(__file__).parent
P=C.c_void_p
refresh=C.CDLL(str(D/'librefresh13.so')).refresh13
refresh.argtypes=[P]*6
refresh.restype=C.c_int
SHAPES={'o':(2048,1024),'gate_up':(6144,2048),'down':(2048,3072),'fc':(2048,10240),'head':(24576,2048)}
# Keep early (pre-MMA) restoration for ordinary layers and D7.
DEFAULT={'o':0,'gate_up':1,'down':0,'fc':2,'head':4}
trace=set()

def stream():
    return torch.cuda.current_stream().cuda_stream

def full_weight_check(w):
    # Every row that could ever enter the D7 tail must have a reversible encoding.
    assert w.shape==(124160,2048) and w.is_contiguous() and w.dtype==torch.float16
    scratch=w.new_empty((1024,1664))
    bad=torch.zeros(1,device=w.device,dtype=torch.int32)
    for i in range(0,w.size(0),1024):
        x=w[i:i+1024]
        rc=p13.codec(0,x.data_ptr(),scratch.data_ptr(),len(x),2048,bad.data_ptr(),stream())
        if rc:raise RuntimeError(('P13 validate',rc))
    if int(bad.item()):raise RuntimeError('P13 unsupported full head')

def encode_into(w,z):
    n,k=w.shape
    assert w.is_contiguous() and z.is_contiguous() and z.shape==(n,k*13//16)
    bad=torch.zeros(1,device=w.device,dtype=torch.int32)
    rc=p13.codec(0,w.data_ptr(),z.data_ptr(),n,k,bad.data_ptr(),stream())
    if rc:raise RuntimeError(('P13 refresh',rc))
    if int(bad.item()):raise RuntimeError('P13 unsupported D7 payload')

def decompress(w):
    # Used only outside the batch-8 graph. Avoid a CPU roundtrip in this path.
    n,k=w.shape
    k=k*16//13
    out=w.new_empty((n,k))
    rc=p13.codec(1,w.data_ptr(),out.data_ptr(),n,k,None,stream())
    if rc:raise RuntimeError(('P13 restore',rc))
    return out

def update(slim,packed,slots,chosen,previous):
    assert slim.is_contiguous() and slim.shape==(24576,2048) and slim.dtype==torch.float16
    assert packed.shape==(24576,1664) and packed.is_contiguous() and packed.dtype==slim.dtype
    assert slots.numel()==previous.numel()==512 and chosen.numel()==24576
    assert all(t.device==slim.device and t.is_contiguous() and t.dtype==torch.int32 for t in (slots,chosen,previous))
    rc=refresh(slim.data_ptr(),packed.data_ptr(),slots.data_ptr(),chosen.data_ptr(),previous.data_ptr(),stream())
    if rc:raise RuntimeError(('P13 update',rc))

class DynamicHead:
    def __init__(self,d7,variant):
        self.api=d7
        self.packed=None
        self.variant=variant
        self.previous=None
        self.init0=d7.init
        self.prepare0=d7.prepare
        self.learn0=d7.learn
        self.bind0=d7.bind

    def init(self,w,rank):
        self.init0(w,rank)
        d=self.api
        if d.method<0 and self.packed is None:
            assert not torch.cuda.is_current_stream_capturing()
            assert d.N==24576 and d.slim.shape==SHAPES['head']
            full_weight_check(w)
            self.packed=p13.pack(d.slim)
            self.previous=torch.empty((512,),dtype=torch.int32,device=w.device)
            print('H12 P13 head initialized',rank,self.variant,flush=True)

    def bind(self,x,w,rank):
        d=self.api
        self.init(w,rank)
        if d.method<0 and x.shape==(7,2048) and x.dtype==torch.float16 and x.is_contiguous():
            if 'head' not in trace:
                trace.add('head')
                print('H12 P13 projection','head',self.variant,x.device,flush=True)
            return p13.launch(self.variant,x,self.packed)
        return self.bind0(x,w,rank)

    def prepare(self,req):
        d=self.api
        out=self.prepare0(req)
        if d.mode in ('F','P','Q') and d.method<0:
            assert self.packed is not None
            encode_into(d.slim,self.packed)
            if d.updating:
                assert d.slots.shape==(512,)
                torch.index_select(d.chosen,0,d.slots,out=self.previous)
        return out

    def learn(self,tokens,count):
        d=self.api
        out=self.learn0(tokens,count)
        if d.updating and d.method<0:
            update(d.slim,self.packed,d.slots,d.chosen,self.previous)
        return out

    def enable(self):
        d=self.api
        assert d.head_weight is None and d.method==-1
        d.init=self.init;d.prepare=self.prepare;d.bind=self.bind;d.learn=self.learn

def custom_gemm(label,variant,base):
    n,k=SHAPES[label]
    def run(layer,x,w,bias):
        assert w.shape==(n,k*13//16) and w.is_contiguous() and w.dtype==torch.float16
        if x.shape==(8,k) and x.dtype==torch.float16 and x.is_contiguous() and bias is None:
            if label not in trace:
                trace.add(label)
                print('H12 P13 projection',label,variant,x.device,flush=True)
            return p13.launch(variant,x,w)
        return base(layer,x,decompress(w),bias)
    return run

def activate(linears,variants):
    # Only unquantized DFlash2 linears owned exclusively by this model.
    seen=set()
    for label,mod in linears:
        assert label in SHAPES and mod.weight.shape==SHAPES[label]
        assert mod.weight.is_contiguous() and mod.weight.dtype==torch.float16 and mod.weight.is_cuda
        assert mod.bias is None and not getattr(mod,'use_skinny_gemm',False)
        assert mod.quant_method.__class__.__name__=='UnquantizedLinearMethod'
        assert mod.quant_method._gemm_impl.__name__=='cuda_unquantized_gemm'
        assert id(mod.quant_method) not in seen and mod.weight.data_ptr() not in seen
        seen.update((id(mod.quant_method),mod.weight.data_ptr()))
    saved=0
    for label,mod in linears:
        packed=p13.pack(mod.weight)
        old=mod.quant_method._gemm_impl
        impl=custom_gemm(label,variants[label],old)
        saved+=mod.weight.nbytes-packed.nbytes
        mod.weight.data=packed
        mod.quant_method._gemm_impl=impl
    return saved

@torch.no_grad()
def setup(model):
    assert torch.cuda.get_device_capability()==(7,5) and not torch.cuda.is_current_stream_capturing()
    from vllm import envs
    assert not envs.VLLM_BATCH_INVARIANT
    assert len(model.layers)==5 and all(layer.use_sm75_transport for layer in model.layers)
    variants=json.loads((D/'stage13.choice').read_text())
    linears=[]
    for layer in model.layers:
        assert layer.mlp.down_proj.tp_size==2 and layer.mlp._down_projection_l2_bound is not None
        for label,mod in (('o',layer.self_attn.o_proj),('gate_up',layer.mlp.gate_up_proj),('down',layer.mlp.down_proj)):
            if label in variants:linears.append((label,mod))
    if 'fc' in variants:linears.append(('fc',model.fc))
    saved=activate(linears,variants)
    # H12S. The K7 fast path loads the packed weights directly. Restore
    # shape and bits before delegating arbitrary non-K7 inputs to vLLM.
    import split13
    def fallback(old):
        def run(layer,x,w,bias):
            return old(layer,x,decompress(w),bias)
        return run
    for layer in model.layers:
        for cv in (layer.attention_conv,layer.mlp_conv):
            mod=cv.kernel_projection
            assert mod.weight.shape==(512,2048) and mod.weight.dtype==torch.float16
            assert mod.bias is None and not getattr(mod,'use_skinny_gemm',False)
            assert mod.quant_method._gemm_impl.__name__=='cuda_unquantized_gemm'
            packed=split13.pack(mod.weight,2)
            saved+=mod.weight.nbytes-packed.nbytes
            mod.weight.data=packed
            mod.quant_method._gemm_impl=fallback(mod.quant_method._gemm_impl)
    print('H12S packed 10 projection matrices, variant 9',torch.cuda.current_device(),flush=True)
    if 'head' in variants:
        import d7
        import alias14
        alias14.install(d7)
        saved-=24576*2+6144*4+512*4
    import stage_lane14
    saved+=stage_lane14.setup(model,variants)
    import static15
    saved+=static15.setup(model)
    print('H12 P13 setup',variants,'linear count',len(linears),'net saved bytes',saved,flush=True)
