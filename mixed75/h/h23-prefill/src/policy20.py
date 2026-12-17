"""Frozen dispatch for the SM75 H20 lab. The scheduler determines the actual uncached length."""
FAST_TAILS=(2048, 1792)
def choose(n):
    if n>=4608:return 1787
    if n in FAST_TAILS:return 9979
    return 0
def enable(engine):
    if getattr(engine,'_policy20_enabled',False):return
    begin=engine.begin
    def route(cfg,rank):
        wanted=cfg.get("pp20",0)
        if wanted!=18171 and not 23001<=wanted<=23007:return begin(cfg,rank)
        import k7_routes
        n=int(k7_routes.remaining)
        path=choose(n)
        flags=wanted-23000 if wanted!=18171 and n>=4608 else 0
        if flags&1:path |= 32768
        if flags&2:path |= 2048
        if cfg.get('audit'):
            print('PP20 policy',rank,wanted,n,path,flush=True)
        begin(dict(cfg,pp20=path),rank)
        if flags&4:
            import pp17
            import ctypes as c
            assert pp17._mode&1 and pp17._scan is not None
            if not hasattr(engine,'packed23'):
                engine.packed23=pp17._bind(engine.ROOT/'c24.so','run',[c.c_void_p]*7+[c.c_float])
            prev=pp17._scan
            pp17._scan=engine.packed23
            if cfg.get('audit'):print('C24 active',rank,flush=True)
            hook=engine.hook
            def close():
                pp17._scan=prev
                if hook:hook()
            engine.hook=close
    engine.begin=route
    engine._policy20_enabled=True
