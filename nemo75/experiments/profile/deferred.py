"""Grow expert slots as the corresponding layers approach, including transfer time."""
def retier(session,tag='deferred',repeats=3):
    from decode.elastic import resize
    pairs=[(320,1337),(304,1337),(304,2048),(304,3840),(312,3840),(320,2048)]
    prompts={size:fixed_input(session,here,4,size) for base,size in pairs}
    data=[]
    hashes={}
    for rep in range(repeats):
        for j,(base,size) in enumerate(pairs):
            for mode in ([0,1] if (rep+j)%2==0 else [1,0]):
                session.prefix=None
                session.defer_growth=bool(mode)
                m.reset()
                resize(m,base)
                assert m.resident_average==base
                sync()
                r=session.ask(prompts[size],64,reuse=True)
                r.pop('text')
                assert r['sha256']==hashes.setdefault(size,r['sha256'])
                assert not m.pending_growth
                r.update(trial=rep,previous=base,slots=m.resident_average,
                         delayed=mode,mem=memory_stats(),stats=cache.check(True),
                         prefill_tps=round(size*1000/r['ttft_ms'],2))
                data.append(r)
                (here/'experiments/profile'/(tag+'.json')).write_text(json.dumps(data,indent=2))
                print('grow',rep,mode,base,m.resident_average,size,r['ttft_ms'],r['prefill_tps'],flush=True)
    return data

growth_trials=retier(session)
