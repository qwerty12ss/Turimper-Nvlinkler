"""Static reversible DFlash2 projection packing. No external weight files are changed."""
from pathlib import Path
import ctypes as C,json,torch
D=Path(__file__).parent
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(D/'libstatic15.so'))
pre=lib.pre15
pre.argtypes=[I,I]+[P]*5+[I]*3+[P]
pre.restype=I
gemm=lib.gemm15
gemm.argtypes=[I]+[P]*5+[I]*4+[P]
gemm.restype=I
SHAPES={'o':(2048,1024),'gate_up':(6144,2048),'down':(2048,3072),'fc':(2048,10240),'qkv':(1280,2048)}
trace=set()
def stream():return torch.cuda.current_stream().cuda_stream

def pack(w,bit):
    n,k=w.shape
    assert w.is_cuda and w.dtype==torch.float16 and w.is_contiguous()
    assert n%32==0 and k%128==0 and bit in (0,1)
    groups=n*k//128
    capacity=min(32768,32+groups//32)
    width=4 if bit else 64
    z=w.new_empty((n,k*3//4))
    meta=torch.empty(groups,device=w.device,dtype=torch.int16)
    tmp=torch.empty((capacity,width),device=w.device,dtype=torch.int32)
    info=torch.zeros(2,dtype=torch.int32,device=w.device)
    rc=pre(0,bit,w.data_ptr(),z.data_ptr(),meta.data_ptr(),tmp.data_ptr(),info.data_ptr(),
           capacity,n,k,stream())
    if rc:raise RuntimeError(('H12 static15 pack',rc))
    count,err=info.cpu().tolist()
    if err or count>capacity:raise RuntimeError(('H12 static15 not representable',err,count,capacity))
    side=tmp[:count].clone() if count else tmp.new_zeros((1,width))
    packed=(z,meta,side)
    test=unpack(*packed,bit)
    if not torch.equal(test.view(torch.int16),w.view(torch.int16)):
        raise RuntimeError('H12 static15 round-trip failed')
    return packed

def unpack(z,meta,side,bit):
    n,kk=z.shape
    k=kk*4//3
    w=z.new_empty((n,k))
    rc=pre(1,bit,z.data_ptr(),w.data_ptr(),meta.data_ptr(),side.data_ptr(),None,
           0,n,k,stream())
    if rc:raise RuntimeError(('H12 static15 unpack',rc))
    return w

def launch(label,variant,x,z,meta,side):
    n,k=SHAPES[label]
    assert x.is_contiguous() and x.dtype==z.dtype==torch.float16 and x.shape==(8,k)
    assert z.is_contiguous() and z.shape==(n,k*3//4) and z.data_ptr()%16==0
    assert side.shape[1]==(4 if variant&8 else 64)
    assert x.device==z.device==meta.device==side.device
    y=x.new_empty((8,n))
    rc=gemm(variant,x.data_ptr(),z.data_ptr(),meta.data_ptr(),side.data_ptr(),y.data_ptr(),
            n,k,int(label=='fc'),int(label=='o'),stream())
    if rc:raise RuntimeError(('H12 static15',rc))
    return y

def wrap(label,variant,meta,side):
    from vllm.model_executor.layers.utils import cuda_unquantized_gemm
    n,k=SHAPES[label]
    def run(layer,x,w,bias):
        assert w.shape==(n,k*3//4) and w.is_contiguous() and w.dtype==torch.float16
        if x.shape==(8,k) and x.dtype==torch.float16 and x.is_contiguous() and bias is None:
            if label not in trace:
                trace.add(label)
                print('H12 static15 active',label,variant,x.device,flush=True)
            return launch(label,variant,x,w,meta,side)
        dense=unpack(w,meta,side,variant>>3)
        return cuda_unquantized_gemm(layer,x/256. if label=='o' else x,dense,bias)
    return run

@torch.no_grad()
def setup(model):
    import stage13
    options=json.loads((D/'static15.choice').read_text())
    linears=[]
    assert len(model.layers)==5 and torch.cuda.get_device_capability()==(7,5)
    assert not torch.cuda.is_current_stream_capturing()
    for layer in model.layers:
        linears.extend([('qkv',layer.self_attn.qkv_proj,layer.self_attn),
                        ('o',layer.self_attn.o_proj,layer.self_attn),
                        ('gate_up',layer.mlp.gate_up_proj,None),
                        ('down',layer.mlp.down_proj,None)])
    linears.append(('fc',model.fc,None))
    saved=0
    for label,mod,att in linears:
        if label not in options:continue
        n,k=SHAPES[label]
        assert mod.bias is None and not getattr(mod,'use_skinny_gemm',False)
        assert mod.quant_method.__class__.__name__=='UnquantizedLinearMethod'
        old=mod.weight
        if label=="qkv":assert model._fused_kv_weight.shape==(1280,2048) and model._fused_kv_bias is None
        if old.shape==(n,k):
            assert label=='qkv' and mod.quant_method._gemm_impl.__name__=='cuda_unquantized_gemm'
            dense=old
        else:
            assert old.shape==(n,k*13//16)
            dense=stage13.decompress(old)
        variant=options[label]
        z,meta,side=pack(dense,variant>>3)
        saved+=old.nbytes-z.nbytes-meta.nbytes-side.nbytes
        if label=='o':
            assert att.output_input_scale in (1.,256.)
            att.output_input_scale=1.
        mod.weight.data=z
        mod.quant_method._gemm_impl=wrap(label,variant,meta,side)
        del dense,old
    print('H12 static15 installed',options,'extra saved bytes',saved,flush=True)
    return saved
