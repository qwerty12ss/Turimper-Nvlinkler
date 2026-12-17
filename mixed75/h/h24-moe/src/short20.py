"""Experimental single-call tail recurrence. Standard Q and K are permuted, never renormalized."""
from pathlib import Path
import ctypes as c
import torch as t
cache={}
def enable(engine):
    if getattr(engine,'_short20_enabled',False):return
    begin=engine.begin
    def route(cfg,rank):
        if cfg.get('pp20',0)!=9979:return begin(cfg,rank)
        import k7_routes
        n=int(k7_routes.remaining)
        begin(dict(cfg,pp20=5883),rank)
        if n not in (1280,1792,2048) or cfg.get('gdn14')!='packed':return
        if t.cuda.get_device_capability()!=(7,5) or t.cuda.is_current_stream_capturing():return
        import qwen4_sm75_gdn as ext
        if n not in cache:
            fn=c.CDLL(str(engine.ROOT/f'short{n}.so')).run
            fn.argtypes=[c.c_void_p]*7+[c.c_float,c.c_void_p]
            cache[n]=fn
        run=cache[n]
        old=ext.gdn_forward
        hook=engine.hook
        check=bool(cfg.get('shadow20',False))
        track=engine.track
        errors=[];hits=0
        def pack(x):return x.unflatten(-1,(8,16)).transpose(-2,-1).contiguous().view_as(x)
        def scan(*a,**kw):
            nonlocal hits
            if len(a)!=7 or kw:return old(*a,**kw)
            q,k,v,g,b,x,scale=a
            if (x is None or q.shape!=(1,n,8,128) or k.shape!=q.shape or v.shape!=(1,n,16,128)
                or g.shape!=v.shape[:3] or b.shape!=g.shape or x.shape!=(1,16,128,128)
                or any(z.dtype!=t.float16 for z in a[:3]) or any(z.dtype!=t.float32 for z in a[3:6])
                or not q.is_cuda or q.device.index!=t.cuda.current_device()
                or any(z.device!=q.device or not z.is_contiguous() for z in a[:6])
                or t.cuda.is_current_stream_capturing()):return old(*a,**kw)
            h=x.clone() if check else x
            y=t.empty_like(v)
            vals=(pack(q),pack(k),v,g,b,h,y)
            rc=run(*(o.data_ptr() for o in vals),float(scale),t.cuda.current_stream().cuda_stream)
            if rc:raise RuntimeError(rc)
            hits+=1
            if check:
                out=old(*a,**kw)
                errors.append((out[0].view(t.uint8)!=y.view(t.uint8)).any()|(out[1].view(t.uint8)!=h.view(t.uint8)).any())
                return out
            return [y,h]
        def close():
            ext.gdn_forward=old
            if hook:hook()
            bad=int(t.stack(errors).sum()) if errors else 0
            if track:print('PP20 P',rank,n,hits,len(errors),bad,flush=True)
            assert not bad
        ext.gdn_forward=scan
        engine.hook=close
    engine.begin=route
    engine._short20_enabled=True
