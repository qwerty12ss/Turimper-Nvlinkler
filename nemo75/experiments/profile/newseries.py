def tp_prefill(m,session,rows=4096,reps=2,filename="split_prefill.json",modes=(True,False)):
    results=[]
    texts=[(here.parent/"docs/TURING.md").read_text(),(here/"engine.py").read_text(),(here.parent/"docs/HISTORY.md").read_text(),(here.parent/"docs/LITERATURE.md").read_text()]
    bi.reserve(m,rows)
    for repeat in range(reps):
        for j,text in enumerate(texts):
            ids=session.encode(text + "\n" + texts[(j+1) % len(texts)],"low")[:rows]
            assert len(ids)==rows
            for gather in modes:
                for t in m.refs:
                    if hasattr(t,"upper"):t.gather_shards=gather
                cache.before_prefill()
                m.clear_hist()
                sync()
                t=time.perf_counter()
                m.reset()
                bp.prefill(m,ids[:-1])
                top=m.step(ids[-1])
                dt=time.perf_counter()-t
                result=dict(rows=rows,gather=gather,repeat=repeat,text=j,hit=m.hit_rate(),first=top,seconds=dt,tps=rows/dt)
                results.append(result)
                print(gather,j,round(rows/dt,1),top,flush=True)
                (here/'experiments/profile'/filename).write_text(json.dumps(results,indent=2))
    return results
