"""Reassemble on a separate NVLink stream. Check exact state vs blocking copies."""
from batch.gather import Gather
from contextlib import contextmanager

@contextmanager
def overlap_gather(m,mode):
    if mode<0:
        yield
        return
    prev=bp.mm
    g=Gather(m,mode)
    bp.mm=lambda x,w:g.mm(x,w) if hasattr(w,"upper") else prev(x,w)
    try:
        yield
        assert all(g.head[d]==len(g.queue[d]) for d in (0,1))
    finally:
        bp.mm=prev
        g.close()

def gather_experiment(sizes=(1024,1337,2048,3840),reps=4,modes=(-1,0,64,256,1024),save="gather"):
    rows=[]
    session.prefix=None
    cache.before_prefill()
    m.place(m.prior)
    m.reset()
    torch.cuda.empty_cache()
    bi.reserve(m,4096)
    pr.index.reserve(4096,0)
    m.ahead_fraction=.2
    inputs=[session.encode(fixed_input(session,here,i,3900),'low') for i in [3,0,2,1]]
    for trial in range(reps):
        for size in sizes:
            tokens=inputs[trial%len(inputs)][:size]
            ref=None
            for mode in modes[::1 if trial%2==0 else -1]:
                stamps=[]
                cache.before_prefill()
                m.clear_hist()
                sync()
                t0=time.perf_counter()
                m.reset()
                with overlap_gather(m,mode):
                    h=bp.prefill(m,tokens[:-1],stages=stamps,groupname='ahead',return_hidden=True)
                first=m.step(tokens[-1])
                sync()
                dt=time.perf_counter()-t0
                state=torch.cat([v.flatten().cpu() for v in m.state])
                hist=torch.stack([r.cpu() for r in m.hist.values()])
                values=state,hist,m.logits.cpu(),h.cpu()
                if ref is None:ref=values
                assert all(torch.equal(x,y) for x,y in zip(values,ref)),(trial,size,mode)
                del h
                ms=Counter()
                prior={}
                for i,k,d,e in stamps:
                    key=(d,k.split('_')[0] if '_' in k else 'main')
                    if k not in ('begin','local_start','peer_start'):ms[k]+=prior[key].elapsed_time(e)
                    prior[key]=e
                print('gather',trial,size,mode,round(size/dt),first,round(ms['qkv']),round(ms['wait']),flush=True)
                rows.append(dict(trial=trial,size=size,mode=mode,tps=size/dt,first=first,ms=ms))
                (here/'experiments/profile'/(save+'.json')).write_text(json.dumps(rows,indent=2))
    return rows
