def scale(m,n=16384,name='scale',chunk=4096):
    import json
    from collections import Counter
    text='\n'.join((here.parent/'docs'/q).read_text() for q in ['TURING.md','HISTORY.md','LITERATURE.md'])
    unit=session.encode(text,'low')[14:-1]
    tok=(unit*(n//len(unit)+1))[:n]
    m.reset()
    torch.cuda.empty_cache()
    bi.reserve(m,n+32)
    memory()
    for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
    rows=[]
    for start in range(0,n,chunk):
        stamps=[]
        m.clear_hist()
        sync()
        t=time.perf_counter()
        bp.prefill(m,tok[start:start+chunk],stages=stamps,batchsize=chunk)
        sync()
        dt=time.perf_counter()-t
        prev={}
        ms=Counter()
        for i,k,d,e in stamps:
            key=(d,k.split('_')[0] if '_' in k else 'main')
            if k not in ('begin','local_start','peer_start'):ms[k]+=prev[key].elapsed_time(e)
            prev[key]=e
        row=dict(start=start,count=m.pos-start,seconds=dt,tps=(m.pos-start)/dt,hit=m.hit_rate(),ms=dict(ms),peaks=[torch.cuda.max_memory_allocated(d)//2**20 for d in (0,1)])
        rows.append(row)
        print(m.pos,round(row['tps']),round(ms['mqa']),round(ms['gdp']),row['peaks'],flush=True)
        (here/'experiments/profile'/(name+'.json')).write_text(json.dumps(rows,indent=2))
    t=time.perf_counter()
    a=1
    for _ in range(16):a=m.step(a)
    print('decode16',16/(time.perf_counter()-t),'aggregate',n/sum(r['seconds'] for r in rows))
    memory()
scale(m,32768)
