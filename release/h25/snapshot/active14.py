from pathlib import Path
import layout
import pp17
def begin(p,b,n,c,r,scheduler,cfg):
    pp17.begin(cfg)
    import pp20; pp20.begin(cfg,r)
    global single,shadow,quick,qsa,hc,ple,repair15
    repair15=cfg.get("repair15",False)
    global tail_end
    tail_end=None
    if cfg.get('tail15') and cfg.get('q14')=='01' and 1024<=n<2304:
        import tailguard15 as tail15
        tail_end=tail15.install(cfg['tail15']=='check')
    global link14,collect14
    collect14=cfg.get("name","").startswith("links14v512")
    if collect14:
        import torch,k7_routes,mixed
        global stat14,prior_end,count14
        stat14=torch.empty((2048,40,3),device=mixed.stats.device,dtype=mixed.stats.dtype)
        prior_end=k7_routes.end
        count14=0
        def track(padded,full,real):
            global count14
            if k7_routes.tag is not None and not k7_routes.pool.hot.live and full and count14<stat14.shape[0]:
                stat14[count14].copy_(mixed.stats[1])
                count14+=1
            return prior_end(padded,full,real)
        k7_routes.end=track
    link14=cfg.get("name","").startswith("links14")
    if link14:
        import timelink14
        timelink14.begin(cfg["name"],r)
    global g14
    g14=cfg.get("gdn14")
    if g14:
        import gdn14
        gdn14.begin(cfg,r)
    qsa=cfg.get("q14","00")!="00"
    hc=cfg.get("hc14",0)
    ple=cfg.get("ple14",0)
    if qsa:
        import audit14
        audit14.begin(cfg,r)
    if hc:
        import hc14
        hc14.begin(cfg,r)
    if ple:
        import ple14
        ple14.begin(cfg,r)
    single=0<n<=c and scheduler.total_num_scheduled_tokens==n
    quick=single and cfg.get('quick',False)
    shadow=cfg.get('shadow',False)
def enter(p,b,mark,rec,verify):
    if shadow and single and getattr(getattr(p,'_resident13',None),'valid',False):
        vs=layout.data(Path(__file__).parent,p.rank)
        meta=p.meta.view(__import__('torch').int32)[:,:512].cpu().tolist()
        moves=[];absents=0
        for l,start,n,seed,base,ext,ids in vs:
            live=meta[l][256:256+n]
            assert len(set(live))==n and set(live)<=set(ids)
            absent=sorted(set(ids)-set(live))
            assert all(meta[l][e]==i for i,e in enumerate(live))
            bind={e:start+i for i,e in enumerate(live)}
            bind.update(zip(absent,ext))
            plan=layout.restore_plan(bind,dict(enumerate(seed,start)))
            moves.append(len(plan));absents+=len(set(seed)-set(live))
        rec['moves14']=moves;rec['holes14']=absents
        print('H14 shadow',p.rank,sum(moves),max(moves),absents,flush=True)
    if quick:
        import resident13 as rs
        if repair15:
            import quick15 as quick14
        else:
            import quick14
        s=getattr(p,'_resident13',None)
        if s and s.supported and s.valid and s.identity==rs._identity(p,b) and not p.ready and not b.active and not p.hot.live:
            if not hasattr(p,'_stationary') or p._stationary.s is not s or type(p._stationary) is not quick14.Single:
                p._stationary=quick14.Single(p,b,s)
            if p._stationary.plan():
                p._stationary.start(verify,mark)
                return True
    return False
def handoff(p,b,mark,rec,verify):
    p._stationary.finish(mark,rec)
def finish(p,b,rec):
    import pp20; pp20.finish()
    pp17.finish()
    if tail_end is not None:
        tail_end()
    if link14:
        import timelink14
        timelink14.finish()
    if collect14:
        import k7_routes,numpy as np
        k7_routes.end=prior_end
        np.save(timelink14.out/(timelink14.name+'.counts.npy'),stat14[:count14].cpu().numpy(),allow_pickle=False)
        print('H14 histograms',p.rank,count14,flush=True)
    if g14:
        import gdn14
        gdn14.finish(rec)
    if qsa:
        import audit14
        audit14.finish(rec)
    if hc:
        import hc14
        hc14.finish(rec)
    if ple:
        import ple14
        ple14.finish(rec)
    if getattr(p,'_quick14',False):
        p._stationary.s.valid=False
        p._stationary.release()
