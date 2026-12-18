"""Profile short-prefill memory vs bandwidth, eviction and restoration."""
from decode.elastic import resize
from collections import Counter

def memory_stats():
    return [dict(live=torch.cuda.memory_allocated(d)//2**20,
                 peak=torch.cuda.max_memory_allocated(d)//2**20,
                 reserved=torch.cuda.memory_reserved(d)//2**20,
                 free=torch.cuda.mem_get_info(d)[0]//2**20) for d in (0,1)]

def change(average):
    t=time.perf_counter()
    session.prefix=None
    cache.before_prefill()
    m.reset()
    torch.cuda.empty_cache()
    resize(m,average)
    memory()
    print("changed",average,round(time.perf_counter()-t,3),flush=True)
    cache.check(True)

def short_compare(averages,save,loops=2,sizes=(1024,1337,2048,3840)):
    rows=[]
    ref={}
    texts=[fixed_input(session,here,i,3900) for i in [3,0,2,1]]
    ids=[session.encode(t,'low') for t in texts]
    for avg in averages:
        change(avg)
        m.place(m.prior)
        torch.cuda.empty_cache()
        for trial in range(loops):
            for n in sizes:
                tokens=ids[trial%len(ids)][:n]
                for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
                t0=time.perf_counter()
                first,cached=session.prompt(tokens,True,128)
                sync()
                dt=time.perf_counter()-t0
                state=torch.cat([v.flatten().cpu() for v in m.state])
                hist=torch.stack([r.cpu() for r in m.hist.values()])
                values=state,hist,m.logits.cpu()
                key=trial,n
                if key not in ref:ref[key]=values
                assert all(torch.equal(x,y) for x,y in zip(values,ref[key])),(key,avg)
                absent=torch.stack([m.banks[i][0].slot.cpu()<0 for i in m.hist])
                need=int(((hist>0)&absent).sum())
                stats=memory_stats()
                stat=dict(average=avg,trial=trial,size=n,tps=n/dt,first=first,absent=need,mem=stats)
                print("elastic",avg,trial,n,round(n/dt,2),need,[d['peak'] for d in stats],flush=True)
                rows.append(stat)
                session.prefix=None
                (here/'experiments/profile'/(save+'.json')).write_text(json.dumps(rows,indent=2))
        cache.check(True)
    return rows

def elastic_decode(averages):
    rows=[]
    rp=Replay(session,here,4096,limit=512)
    rp.direct=json.loads((here/'experiments/long/load4096.json').read_text())[0]['sha256']
    for avg in averages:
        change(avg)
        for cold in (True,False,True,False):
            r=rp.once(8192/3584,place=cold)
            r['capacity']=avg
            rows.append(r)
            cache.check(True)
            (here/'experiments/draft/elastic_decode.json').write_text(json.dumps(rows,indent=2))

def trace_prompt(n,name):
    text=fixed_input(session,here,0,n)
    session.prefix=None
    ids=session.encode(text,'low')
    first,_=session.prompt(ids,False,128)
    with torchprofile(activities=[ProfilerActivity.CUDA]) as prof:
        t=time.perf_counter()
        first2,_=session.prompt(ids,False,128)
        sync()
        dt=time.perf_counter()-t
    assert first==first2
    events=[(e.name,e.device_index,e.time_range.start,e.time_range.end,e.device_resource_id) for e in prof.events() if e.device_type.name=='CUDA']
    print(name,len(events),round(dt,3),flush=True)
    (STATE/'prof'/(name+'.json')).write_text(json.dumps(events))
