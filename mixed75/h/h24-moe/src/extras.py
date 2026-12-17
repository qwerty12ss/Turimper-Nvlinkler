from pathlib import Path
import ctypes as c
import torch as t
import pp20
def attach(cfg,rank):
    if cfg['pp20']&1024:
        import k7_routes
        if int(k7_routes.remaining)<4608:
            pp20.mode=0
            return lambda:None
    from vllm.models.qwen4_exp.nvidia.ops import qsa_sm75_paged as qsa
    old=qsa.launch_paged_wmma
    n=0;bad=[]
    check=bool(cfg.get('shadow20',False))
    if cfg['pp20']&36:
        fn=c.CDLL(str(pp20.ROOT/('h2live.so' if cfg['pp20']&32 else 'd3live.so'))).prefill20
        fn.argtypes=[c.c_void_p]*9+[c.c_float]*2+[c.c_longlong]*14+[c.c_int]*3+[c.c_void_p]
        def dispatch(*args,**kw):
            nonlocal n
            if len(args)!=14 or kw.get('graph_verify',False):return old(*args,**kw)
            q,k,v,i,b,r,po,pl,y,g,ss,os,sp,lse=args
            if (q.shape!=(4608,8,256) or sp!=1 or lse or k.dtype!=t.uint8 or k.ndim!=4
                or k.shape[2:]!=(1,256) or k.shape!=v.shape or v.dtype!=k.dtype
                or i.shape!=(4608,2052) or b.ndim!=2 or b.shape[0]!=1 or r.numel()<4608
                or g is None or g.shape!=q.shape or y.shape!=q.shape or not qsa._aligned_caches(k,v)
                or any(z.dtype!=t.float16 for z in [q,y,g]) or any(z.dtype!=t.int32 for z in [i,b,r])
                or any(z.stride(-1)!=1 or z.device!=q.device for z in [q,k,v,i,b,r,y,g])
                or t.cuda.is_current_stream_capturing()):return old(*args,**kw)
            y2=t.empty_like(y) if check else y
            lut=qsa._fp8_lut(q.device,False)
            rc=fn(*(x.data_ptr() for x in (q,k,v,i,b,r,y2,g,lut)),ss,os,
                *q.stride()[:2],*k.stride()[:3],*v.stride()[:3],i.stride(0),b.stride(0),
                *y2.stride()[:2],*g.stride()[:2],k.shape[0],k.shape[1],b.shape[1],t.cuda.current_stream().cuda_stream)
            if rc:raise RuntimeError(rc)
            n+=1
            if check:
                assert old(*args,**kw)
                bad.append((y2.view(t.int16)!=y.view(t.int16)).any())
            return True
        qsa.launch_paged_wmma=dispatch
    f=None
    if cfg["pp20"]&24:
        if cfg["pp20"]&2048:
            import n20
            f=n20.attach(cfg,rank)
        else:
            import hc20
            f=hc20.attach(cfg,rank)
    blas=None
    if cfg["pp20"]&256:
        import blas20
        blas=blas20.attach(cfg,rank)
    act=None
    if cfg["pp20"]&512:
        import act20
        act=act20.attach(cfg,rank)
    moe=None
    if cfg.get('moe24'):
        import plan24
        if cfg['moe24']&4 and not getattr(plan24,'EVENTS24',False):
            import importlib
            importlib.reload(plan24)
            assert plan24.EVENTS24
        moe=plan24.attach(cfg,rank)
    def close():
        if moe:moe()
        if act:act()
        if blas:blas()
        if f:f()
        qsa.launch_paged_wmma=old
        if pp20.track:print('PP20 D3',rank,n,int(t.stack(bad).sum()) if bad else 0,flush=True)
    return close
