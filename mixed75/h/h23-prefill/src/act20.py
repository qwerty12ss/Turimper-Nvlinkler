"""L3. In the isolated worker only, patch the two W13 activation call sites."""
from pathlib import Path
import inspect,textwrap,ctypes as c
import torch as t
import pp20
def attach(cfg,rank):
    from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe as hm
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    import radix
    fn=c.CDLL(str(pp20.ROOT/'zero.so')).run
    fn.argtypes=[c.c_void_p]*5+[c.c_int,c.c_int,c.c_void_p]
    check=bool(cfg.get('shadow20',False))
    bad=[[],[]];cnt=[0,0]
    def eligible(x,y,ids,m,act):
        return (y is not None and m is not None and act==MoEActivation.SILU
                and x.shape==(36864,512) and y.shape==(36864,256) and ids.shape==(4608,8)
                and m.shape==(256,) and x.dtype==y.dtype==t.float16 and ids.dtype==m.dtype==t.int32
                and all(a.is_contiguous() and a.device==x.device for a in (x,y,ids,m))
                and not (x.data_ptr()|y.data_ptr())%16 and not t.cuda.is_current_stream_capturing())
    def work(src,dst,ids,m,marlin):
        mode=1 if marlin else 3
        out=t.empty_like(dst) if check else dst
        rc=fn(src.data_ptr(),out.data_ptr(),ids.data_ptr(),m.data_ptr(),None,1,mode,t.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError(rc)
        cnt[marlin]+=1
        if check:
            if marlin:
                valid=(ids>=0)&(m[ids.clamp_min(0).long()]>=0)
                bad[1].append(((out.view(t.int16)!=dst.view(t.int16))&valid.reshape(-1,1)).any())
            else:bad[0].append((out.view(t.int16)!=dst.view(t.int16)).any())
    cls=hm.HummingIndexedExperts
    base=cls.apply
    orig=radix.invoke
    def invoke(weights,x,ids,prob,emap,**kw):
        if (ids.shape!=(4608,8) or kw.get('activation_func') is not None or not 'moe_sum' in kw
            or kw.get('activation_config') is not None):return orig(weights,x,ids,prob,emap,**kw)
        def activation(act,dst,src,**kwargs):
            if not eligible(src,dst,ids,emap,act):
                from vllm.model_executor.layers.fused_moe.activation import apply_moe_activation
                return apply_moe_activation(act,dst,src,**kwargs)
            if check:t.ops._C.silu_and_mul(dst,src)
            work(src,dst,ids,emap,1)
        return orig(weights,x,ids,prob,emap,activation_func=activation,**kw)
    # Scope the function replacement to this request. Preserve the baseline
    # zero-fill and the normal SiLU path for the shadow oracle.
    code=textwrap.dedent(inspect.getsource(base))
    loc='    if prefilter is not None:\n        buffers["gate_up_output"].zero_()'
    assert code.count(loc)==1
    code=code.replace(loc,'''    l20 = (prefilter is not None and scatter_idx is None
            and _eligible20(buffers['gate_up_output'],buffers['quanted_down_input'],original_routes,prefilter,activation))
    if prefilter is not None and (not l20 or _check20):
        buffers["gate_up_output"].zero_()''')
    a=code.index('    inputs, input_scale, input_scale_2 = self.process_input(\n        "w2",')
    b=code.index('    if cache_layer is not None',a)
    code=code[:a]+'''    if not l20 or _check20:
'''+textwrap.indent(code[a:b],'    ')+'''    if l20:
        _work20(buffers["gate_up_output"],buffers["quanted_down_input"],original_routes,prefilter,0)
        if not _check20:
            inputs, input_scale, input_scale_2 = buffers["quanted_down_input"], None, None
'''+code[b:]
    env=dict(base.__globals__,_check20=check,_eligible20=eligible,_work20=work)
    exec(compile('from __future__ import annotations\n'+code,'masked_apply.py','exec'),env)
    cls.apply=env['apply'];radix.invoke=invoke
    def close():
        cls.apply=base;radix.invoke=orig
        if pp20.track:print('PP20 L',rank,cnt,[int(t.stack(a).sum()) if a else 0 for a in bad],flush=True)
    return close
