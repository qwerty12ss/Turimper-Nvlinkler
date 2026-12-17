# SPDX-License-Identifier: Apache-2.0
"""Optional TP2 test, only for this 40-layer model with full 4608-row chunks."""
import torch as t
import hc20,pp20
from vllm.models.qwen4_exp.nvidia import hyperconnection as hc
from hcn20 import _hc_combine_norm_kernel as joined

def attach(cfg,rank):
    assert cfg['pp20']&8
    shadow=bool(cfg.get('shadow20',False))
    # Initialize the original workspace once on this process if needed.
    if not hasattr(pp20,'scatter'):
        rollback=hc20.attach(dict(cfg,pp20=8,shadow20=False),rank)
        rollback()
    saved=pp20.scatter
    fn=saved[-1]
    combine=hc.hc_combine
    norm=hc.hc_combine_norm
    hits=[0,0,0]
    bad=[]
    def defer(x,y):
        hits[0]+=1
        if hits[0]%80==0:return fn(x,y)
        result=fn(x,y) if shadow else x.view_as(x)
        result._hc20_lazy=(x,y,hits[0])
        return result
    def resolve(z):
        parts=getattr(z,'_hc20_lazy',None)
        if parts is None:return z
        assert parts[2]==hits[0]
        hits[2]+=1
        return z if shadow else fn(*parts[:2])
    def plain(res,z,inj,h):
        return combine(res,resolve(z),inj,h)
    def fused(res,z,inj,w,eps,h):
        parts=getattr(z,'_hc20_lazy',None)
        if (parts is None or h!=4 or res.shape!=(2304,8192) or res.dtype!=t.float16
            or res.stride(1)!=1 or not w.is_contiguous() or w.numel() not in (2048,8192)
            or (inj is not None and (inj.shape!=(2304,4) or inj.stride(1)!=1))):
            return norm(res,resolve(z),inj,w,eps,h)
        x,y,n=parts
        assert n==hits[0] and x.shape==y.shape==(2304,2048) and x.is_contiguous() and y.is_contiguous()
        assert x.dtype==y.dtype==t.float16 and not t.cuda.is_current_stream_capturing()
        a,b=t.empty_like(res),t.empty_like(res)
        joined[(9216,)](x,y,res,inj,w,a,b,2048,res.stride(0),0 if inj is None else inj.stride(0),
                        a.stride(0),b.stride(0),2048,4,w.numel()==2048,eps,512,False)
        hits[1]+=1
        if shadow:
            u,v=norm(res,z,inj,w,eps,h)
            bad.append((u.view(t.int16)!=a.view(t.int16)).any()|(v.view(t.int16)!=b.view(t.int16)).any())
            return u,v
        return a,b
    pp20.scatter=(*saved[:-1],defer)
    end=hc20.attach(dict(cfg,shadow20=False),rank)
    hc.hc_combine=plain
    hc.hc_combine_norm=fused
    def close():
        hc.hc_combine_norm=norm
        hc.hc_combine=combine
        pp20.scatter=saved
        end()
        errors=int(t.stack(bad).sum()) if bad else 0
        if pp20.track:print('PP20 N',rank,hits,len(bad),errors,flush=True)
        assert not errors and hits[0]%80==0 and hits[1]+hits[2]>=hits[0]//80*79
    return close
