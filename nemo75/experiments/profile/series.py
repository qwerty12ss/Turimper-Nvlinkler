def series(m,session,variants,rows=2048,reps=3):
    results=[]
    texts=[(here.parent/"docs/TURING.md").read_text(),(here/"engine.py").read_text(),(here.parent/"docs/HISTORY.md").read_text(),(here.parent/"docs/LITERATURE.md").read_text()]
    for repeat in range(reps):
        for j,text in enumerate(texts):
            ids=session.encode(text + "\n" + texts[(j+1) % len(texts)],"low")[:rows]
            assert len(ids)==rows
            for name in variants:
                m.clear_hist()
                sync()
                t=time.perf_counter()
                m.reset()
                bp.prefill(m,ids[:-1],groupname=name)
                top=m.step(ids[-1])
                dt=time.perf_counter()-t
                result=dict(rows=rows,mode=name,repeat=repeat,text=j,hit=m.hit_rate(),first=top,seconds=dt,tps=rows/dt)
                results.append(result)
                print(name,j,round(rows/dt,1),top,flush=True)
    (here/'experiments/profile'/('series'+str(rows)+variants[0]+'.json')).write_text(json.dumps(results,indent=2))
series(m,session,["divide"],rows=4096)
