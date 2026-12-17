from pathlib import Path
import ctypes as C
import torch

here=Path(__file__).parent
P=C.c_void_p
lib=C.CDLL(str(here/'librope12.so'))
fn=lib.rope12
fn.argtypes=[C.c_int]+[P]*7+[C.c_float,P]
fn.restype=C.c_int
mode=None
seen=set()
def launch(j,qkv,qw,kw,table,pos,q,k,eps):
    rc=fn(j,qkv.data_ptr(),qw.data_ptr(),kw.data_ptr(),table.data_ptr(),pos.data_ptr(),q.data_ptr(),k.data_ptr(),
          eps,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('H12 rope',rc))
def apply(mod,pos,qkv):
    global mode
    if mode is None:mode=int((here/'rope12.choice').read_text())
    if mode<0:return None
    rope=mod.rotary_emb
    qw=mod.q_norm.weight
    kw=mod.k_norm.weight
    table=rope.cos_sin_cache
    if not (qw is not None and kw is not None and qkv.shape==(8,1280) and qkv.is_cuda and mod.q_size==1024
            and mod.kv_size==128 and mod.head_dim==128 and mod.q_norm.variance_epsilon==mod.k_norm.variance_epsilon
            and table.ndim==2 and table.shape[1]==128 and rope.is_neox_style
            and rope.rotary_dim==128 and not getattr(rope,'use_flashinfer',False)
            and pos.numel()==8 and pos.dtype==torch.int64 and pos.is_contiguous()
            and qw.shape==kw.shape==(128,) and pos.device==qkv.device
            and all(a.is_contiguous() and a.data_ptr()%16==0 and a.device==qkv.device and a.dtype==torch.float16
                    for a in (qkv,table,qw,kw))):
        if 'miss' not in seen:
            print('H12 rope fallback',pos.shape,qkv.shape,table.shape,table.dtype,pos.dtype,flush=True)
            seen.add('miss')
        return None
    if 'go' not in seen:
        print('H12 rope fused',mode,qkv.shape,table.dtype,pos.dtype,flush=True)
        seen.add('go')
    q=torch.empty((8,1024),device=qkv.device,dtype=qkv.dtype)
    k=torch.empty((8,128),device=qkv.device,dtype=qkv.dtype)
    launch(mode,qkv,qw,kw,table,pos,q,k,mod.q_norm.variance_epsilon)
    return q,k
