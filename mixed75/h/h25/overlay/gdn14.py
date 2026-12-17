"""Audit producer addresses before installing the packed Q,K path. One active sequence only."""
import os,torch
import pipeline12c,pipeline14,gdn14prep
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as mod
base=mod.fused_post_conv_prep
def begin(cfg,rank):
    global mode,gpu,calls,consumed,checked,produced,pair,delta
    mode=cfg['gdn14'];gpu=rank;calls=consumed=checked=produced=0;pair=None;delta=[]
    mod.fused_post_conv_prep=prep
def compare(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    return (a.contiguous().view(torch.uint8)!=b.contiguous().view(torch.uint8)).any()
def prep(*args,**kw):
    global pair,produced
    x=kw.get('conv_output')
    if x is None or x.size(0)!=4608 or x.dtype!=torch.float16 or kw['head_k_dim']!=128 or not kw.get('apply_l2norm'):
        return base(*args,**kw)
    assert pair is None
    produced+=1
    if mode=='audit':
        out=base(*args,**kw)
        alt=None
        if produced%29==1:
            alt=gdn14prep.fused_post_conv_prep(*args,**kw)
            for i,(a,b) in enumerate(zip(out,alt)):
                if i<2:a=a.unflatten(-1,(8,16)).transpose(-2,-1).flatten(-2)
                delta.append(compare(a,b))
        pair=(out[0].data_ptr(),out[1].data_ptr(),alt)
    else:
        out=gdn14prep.fused_post_conv_prep(*args,**kw)
        pair=(out[0].data_ptr(),out[1].data_ptr(),None)
    return out
def forward(f,a,kw):
    global pair,calls,consumed,checked
    calls+=1
    if pair:
        q,k,alt=pair;pair=None
        matched=(q==a[0].data_ptr() and k==a[1].data_ptr())
        if matched:consumed+=1
        if mode!='audit':
            assert matched
            import pp17
            result = pp17.scan(f.__name__, a, kw)
            if result is not None:
                return result
            return getattr(pipeline14,f.__name__)(*a,**kw)
    else:alt=None;matched=False
    def copyarg(i,t):
        return t.clone() if i in (5,8) and isinstance(t,torch.Tensor) else t
    def clone():return [copyarg(i,t) for i,t in enumerate(a)]
    check=mode=='audit' and calls%29==1
    if check:
        aa=clone()
        os.environ['VLLM_QWEN4_SM75_GDN_WARPS']='4'
        try:ref=f(*aa,**kw)
        finally:os.environ['VLLM_QWEN4_SM75_GDN_WARPS']='8'
        if alt and matched:
            bb=clone()
            bb[:2]=[t.reshape_as(v) for t,v in zip(alt[:2],a[:2])]
            z=getattr(pipeline14,f.__name__)(*bb,**kw)
            for r,t in zip(ref,z):delta.append(compare(r,t))
    out=getattr(pipeline12c,f.__name__)(*a,**kw)
    if check:
        checked+=1
        for r,t in zip(ref,out):delta.append(compare(r,t))
        if len(aa)>8:delta.append(compare(aa[8],a[8]))
    return out
def finish(rec):
    mod.fused_post_conv_prep=base
    bad=int(torch.stack(delta).sum()) if delta else 0
    rec['gdn14']=[mode,produced,consumed,calls,checked,len(delta),bad]
    print('H14 producer',gpu,*rec['gdn14'],flush=True)
    assert not bad
