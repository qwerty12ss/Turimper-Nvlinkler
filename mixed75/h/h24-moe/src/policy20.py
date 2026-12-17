"""Only full cold or uncached chunks use dual queues. Preserve H20 for APC tails."""
FAST_TAILS=(2048,1792)
def choose(n):
    if n>=4608:return 1787
    if n in FAST_TAILS:return 9979
    return 0
def enable(engine):
    if getattr(engine,'_policy20_enabled',False):return
    begin=engine.begin
    def route(cfg,rank):
        v=cfg.get('pp20',0)
        if v!=18171 and not 24001<=v<=24015:return begin(cfg,rank)
        import k7_routes
        n=int(k7_routes.remaining)
        path=choose(n)
        if cfg.get('audit'):print('PP20 policy',rank,v,n,path,flush=True)
        if n>=4608 and v!=18171:cfg=dict(cfg,moe24=v-24000)
        return begin(dict(cfg,pp20=path),rank)
    engine.begin=route
    engine._policy20_enabled=True
