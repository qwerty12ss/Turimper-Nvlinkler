"""Read-only attention overlay. Keep context page store local to the individual laboratory worker."""
import ctypes as C
from pathlib import Path
import torch

folder=Path(__file__).parent
P=C.c_void_p
I=C.c_int
state=None
roles={}
def setup(model):
    global state,bank,host,mapped,lib,rot,roles
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    assert not torch.cuda.is_current_stream_capturing() and state is None
    lib=C.CDLL(str(folder/'libfar11.so'))
    lib.save11.argtypes=[P]*5+[I,P]
    lib.note11.argtypes=[P,P,P]
    lib.get11.argtypes=[P]*5+[I,I,P]
    assert lib.bytes11()==(537+16384)*4
    roles={a.layer_name:i for i,a in enumerate(model._attn_layers)}
    assert len(roles)==5 and model._rope_is_neox
    assert getattr(model.layers[0].self_attn,'v_scale',None) is None
    rot=model._rope_cos_sin_cache
    assert rot.is_contiguous() and rot.shape[1]==128 and rot.shape[0]>=532224 and rot.dtype in (torch.float16,torch.float32)
    assert model._num_kv_heads==1 and model._head_dim==128
    state=torch.zeros(537+16384,dtype=torch.int32,device='cuda')
    bank=torch.zeros(5,512,256,dtype=torch.float16,device='cuda')
    # 1.25 GiB pinned host DRAM per rank. No pressure on expert VRAM.
    host=torch.empty(524288,5,256,dtype=torch.float16,pin_memory=True,device='cpu')
    mapped=get_accelerator_view_from_cpu_tensor(host)
    print('H11 far materialized', list(roles), tuple(rot.shape),host.nbytes,flush=True)
def reset(req):
    import d7
    mode=int((folder/'far11.mode').read_text()) if d7.updating and req.num_computed_tokens == 0 else 0
    assert 0<=mode<=5
    prompt=len(req.prefill_token_ids)
    bank.zero_()
    state.zero_()
    state[0]=mode
    state[1]=prompt
    print('H11 far mode',mode,'prompt',prompt,'apc',req.num_computed_tokens,flush=True)
def report():
    print('H11 far status [mode,prompt,layers,steps,stored,selected,empty,tokens]',state[:8].tolist(),flush=True)
def stream():
    return torch.cuda.current_stream().cuda_stream
def save(k,v,pos):
    if state is None or pos.numel()<64:return
    assert k.is_contiguous() and v.is_contiguous() and k.numel()==v.numel()==pos.numel()*5*128
    assert k.dtype==v.dtype==torch.float16 and pos.dtype==torch.int64 and pos.is_contiguous()
    rc=lib.save11(state.data_ptr(),mapped.data_ptr(),pos.data_ptr(),k.data_ptr(),v.data_ptr(),pos.numel(),stream())
    if rc:raise RuntimeError(('save11',rc))
def capture(ix):
    if state is None:return
    assert ix.shape==(8,512) and ix.dtype==torch.int32 and ix.stride(-1)==1
    rc=lib.note11(state.data_ptr(),ix.data_ptr(),stream())
    if rc:raise RuntimeError(('note11',rc))
def views(layer,k,lens):
    i=roles.get(getattr(layer,'layer_name',None),-1)
    if i<0:return None
    assert k.shape[-2:]==(1,128) and k.dtype==torch.float16 and lens.dtype==torch.int32
    if i==0:
        rc=lib.get11(state.data_ptr(),mapped.data_ptr(),bank.data_ptr(),rot.data_ptr(),lens.data_ptr(),
                     rot.shape[0],rot.element_size(),stream())
        if rc:raise RuntimeError(('get11',rc))
    return bank[i],state

