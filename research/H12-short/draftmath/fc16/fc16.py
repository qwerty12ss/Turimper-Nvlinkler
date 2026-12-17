"""Output-parallel DFlash2 FC. Dual mode does not assume replicated input values."""
from pathlib import Path
import ctypes as C,json,torch
D=Path(__file__).parent
P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(D/'libfc16.so'))
kernel=lib.fc_projection
kernel.argtypes=[I,I,P,P,P,P]
kernel.restype=I
seen=False

def local(x,w,rank,variant):
    assert x.shape in ((8,10240),(16,10240)) and x.is_contiguous()
    assert w.shape==(2048,8320) and w.is_contiguous()
    assert w.dtype==x.dtype==torch.float16 and x.device==w.device and x.is_cuda
    assert rank in (0,1)
    y=x.new_empty((x.shape[0],1024))
    ptr=w.data_ptr()+rank*(w.nbytes//2)
    rc=kernel(variant,x.shape[0],x.data_ptr(),ptr,y.data_ptr(),torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('H12 FC16',rc))
    return y

def gather(x,kind,ca,nccl):
    if kind=='ca':
        y=ca.custom_all_gather(x)
        assert y is not None
        return y
    assert kind=='nccl' and not nccl.disabled
    y=x.new_empty((x.shape[0]*2,x.shape[1]))
    nccl.all_gather(y,x)
    return y

def execute(x,w,rank,variant,incoming,outgoing,ca,nccl):
    # 'same' is an experimental upper bound only. Never admitted by setup().
    dual=incoming!='same'
    both=gather(x,incoming,ca,nccl) if dual else x
    y=local(both,w,rank,variant)
    z=gather(y,outgoing,ca,nccl)
    value=z.view(2,16 if dual else 8,1024)
    if dual:value=value.narrow(1,rank*8,8)
    return value.transpose(0,1).contiguous().view(8,2048)

def setup(model):
    from vllm.distributed.parallel_state import get_tp_group
    fc=model.fc
    cfg=json.loads((D/'fc16.choice').read_text())
    j,a,b=cfg['variant'],cfg['input'],cfg['output']
    assert a in ('ca','nccl') and b in ('ca','nccl') and 0<=j<12
    assert fc.weight.shape==(2048,8320) and fc.bias is None
    tp=get_tp_group()
    assert tp.world_size==2 and tp.rank_in_group in (0,1)
    ca=getattr(tp.device_communicator,'ca_comm',None)
    nccl=getattr(tp.device_communicator,'pynccl_comm',None)
    old=fc.quant_method._gemm_impl
    def run(layer,x,w,bias):
        global seen
        if x.shape!=(8,10240) or not x.is_contiguous() or x.dtype!=torch.float16 or bias is not None:
            return old(layer,x,w,bias)
        if 'ca' in (a,b) and (ca is None or ca.disabled or not ca.should_custom_all_gather(x)):
            return old(layer,x,w,bias)
        if 'nccl' in (a,b) and (nccl is None or nccl.disabled):
            return old(layer,x,w,bias)
        if not seen:
            print('H12 FC16 active',cfg,x.device,flush=True)
            seen=True
        return execute(x,w,tp.rank_in_group,j,a,b,ca,nccl)
    fc.quant_method._gemm_impl=run
