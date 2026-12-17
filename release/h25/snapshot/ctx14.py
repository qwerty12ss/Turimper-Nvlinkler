"""H12 / exact five-layer context RMS+NeoX and slot writes for DFlash2."""
from pathlib import Path
import ctypes as C
import torch

D=Path(__file__).parent
P=C.c_void_p
I=C.c_int
fn=C.CDLL(str(D/'libctx14.so')).ctx14
fn.argtypes=[I]+[P]*6+[I,I,I,P]
fn.restype=C.c_int
variant=None
seen=set()

def launch(mode,x,w,table,pos,slots,caches):
    rows=x.shape[0]
    sp=(P*5)(*[s.data_ptr() if s is not None else 0 for s in slots])
    cp=(P*5)(*[c.data_ptr() for c in caches])
    rc=fn(mode,x.data_ptr(),w.data_ptr(),table.data_ptr(),pos.data_ptr(),sp,cp,rows,
          caches[0].stride(0),next(s.element_size() for s in slots if s is not None),
          torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('H12 context14',rc))

def apply(model,context,pos,mappings):
    global variant
    if mappings is None:return False
    if not (context.is_cuda and context.dtype is torch.float16 and context.ndim==2 and
            1<=context.shape[0]<=8 and context.shape[1]==2048 and
            model._num_attn_layers==5 and model._num_kv_heads==1 and model._head_dim==128 and
            model._rope_head_size==128 and model._rope_is_neox and model._rms_norm_eps==1.e-6 and
            len(model.layers)==5 and getattr(model.layers[0],"use_sm75_transport",False) and
            all(getattr(layer.self_attn,'v_scale',None) is None for layer in model.layers)):
        return False
    n=context.shape[0]
    w=model._k_norm_weights
    table=model._rope_cos_sin_cache
    slots=list(mappings) if isinstance(mappings,(tuple,list)) else [mappings]*5
    caches=[layer.kv_cache for layer in model._attn_layers]
    active=[s for s in slots if s is not None]
    if not active:return False
    first=caches[0]
    if not (pos.is_contiguous() and pos.device==context.device and pos.dtype==torch.int64 and pos.shape==(n,) and
            len(slots)==len(caches)==5 and len(set(s.dtype for s in active))==1 and
            all(s.is_contiguous() and s.device==context.device and s.dtype in (torch.int64,torch.int32) and s.shape==(n,)
                for s in active) and
            all(isinstance(z,torch.Tensor) and z.is_contiguous() and z.dtype==torch.float16 and
                z.device==context.device and z.data_ptr()%16==0 for z in (w,table)) and
            w.shape==(5,128) and table.ndim==2 and table.shape[1]==128 and
            all(isinstance(z,torch.Tensor) and z.ndim==4 and z.shape[1:]==(1,2304,256) and
                0<z.shape[0]<100000 and z.dtype==torch.float16 and z.device==context.device and
                z.stride(0)==first.stride(0) and z.stride(2)==256 and z.stride(3)==1 and
                z.stride(0)%8==0 and 2304*256<=z.stride(0)<2**31 and z.data_ptr()%16==0
                for z in caches)):
        if 'miss' not in seen:
            print('H12 context14 fallback',n,first.shape,first.stride(),w.shape,table.shape,pos.shape,
                  pos.dtype,table.dtype,active[0].shape,active[0].dtype,flush=True)
            seen.add('miss')
        return False
    x=model._project_context_kv_token_major(context,n,5,1,128)
    if not (x.is_contiguous() and x.dtype==torch.float16 and x.shape==(n,5,2,1,128) and x.data_ptr()%16==0):
        return False
    if variant is None:variant=int((D/'ctx14.choice').read_text())
    if 'go' not in seen:
        print('H12 context14 active',variant,pos.device,n,first.shape,first.stride(),active[0].dtype,flush=True)
        seen.add('go')
    launch(variant,x,w,table,pos,slots,caches)
    return True
