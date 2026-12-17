"""Decide after APC, before any variant setup. No dispatch on a predicted hit."""
def enable(engine):
    if getattr(engine,'early20',False):return
    begin=engine.begin
    def route(cfg,rank):
        selected=cfg.get('pp20',0)
        if selected==5883:
            import k7_routes
            remaining=int(k7_routes.remaining)
            path=1787 if remaining>=4608 else 0
            if cfg.get('audit'):
                print('PP20 M2',rank,selected,remaining,path,flush=True)
            return begin(dict(cfg,pp20=path),rank)
        return begin(cfg,rank)
    engine.begin=route
    engine.early20=True
