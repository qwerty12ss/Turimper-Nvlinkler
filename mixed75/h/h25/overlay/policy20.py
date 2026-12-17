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
        if cfg.get('pp20',0)!=18171:return begin(cfg,rank)
        import k7_routes
        n=int(k7_routes.remaining)
        path=choose(n)
        if cfg.get('audit'):
            print('PP20 policy',rank,18171,n,path,flush=True)
        return begin(dict(cfg,pp20=path),rank)
    engine.begin=route
    engine._policy20_enabled=True
