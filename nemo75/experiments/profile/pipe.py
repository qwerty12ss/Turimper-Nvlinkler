"""Measure pipelined transfers without modifying resident expert IDs."""
from collections import Counter

def pipeline_run(session,save,sizes=(1024,1337,2048,4095),reps=4,variants=None):
    if variants is None:
        variants=[(0,0,0),(0,1,1),(0,1,4),(0,2,1),(0,4,1),(0,4,4),
                  (.2,0,0),(.2,2,1),(.2,4,1),(.2,4,4)]
    m=session.model
    session.prefix=None
    records=[]
    m.reset()
    bi.reserve(m,4096)
    if session.spec:session.spec.draft.index.reserve(4096,0)
    torch.cuda.empty_cache()
    memory()
    for trial in range(reps):
        text=(docs*2 if trial%2==0 else (here.parent/'docs/HISTORY.md').read_text()*3)
        encoded=session.encode(text,'low')
        for n in sizes:
            tokens=encoded[:n]
            assert len(tokens)==n
            prev=None
            for frac,num,mode in variants[::1 if trial%2==0 else -1]:
                m.residency.before_prefill()
                m.clear_hist()
                m.ahead_fraction=frac
                sync()
                stamps=[]
                t0=time.perf_counter()
                m.reset()
                for d in (0,1):
                    count=engine.E-min(pair[d].capacity for pair in m.banks.values())
                    scratch=None if frac else torch.empty((count,2,engine.PER_MATRIX),device=d,dtype=torch.uint8)
                    for pair in m.banks.values():
                        pair[d].pipeline=(num,mode)
                        pair[d].prefill_scratch=scratch
                del scratch
                hidden=bp.prefill(m,tokens,groupname='ahead' if frac else 'divide',return_hidden=True,stages=stamps)
                sync()
                dt=time.perf_counter()-t0
                state=torch.cat([v.flatten().cpu() for v in m.state])
                hist=torch.stack([r.cpu() for r in m.hist.values()])
                if prev is not None:
                    for current,ref in zip((state,hist,hidden),prev):assert torch.equal(current,ref)
                prev=state,hist,hidden
                absent=torch.stack([m.banks[i][0].slot.cpu()<0 for i in m.hist])
                need=int(((hist>0)&absent).sum())
                count=int(absent.sum())
                ms=Counter()
                prior={}
                for i,k,d,e in stamps:
                    key=(d,k.split('_')[0] if '_' in k else 'main')
                    if k not in ('begin','local_start','peer_start'):ms[k]+=prior[key].elapsed_time(e)
                    prior[key]=e
                row=dict(size=n,trial=trial,fraction=frac,slices=num,mode=mode,seconds=dt,tps=n/dt,missing=need,offloaded=count,coverage=round(need/count,5),ms=ms)
                records.append(row)
                print(trial,n,frac,num,mode,round(n/dt,1),round(ms['wait']),need,flush=True)
                (here/'experiments/profile'/(save+'.json')).write_text(json.dumps(records,indent=2))
    for pair in m.banks.values():
        for b in pair:
            del b.pipeline
            b.prefill_scratch=None
    return records

pipe_rows=pipeline_run(session,'pipe')
