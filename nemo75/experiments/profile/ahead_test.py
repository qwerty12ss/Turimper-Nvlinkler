def ahead_test(session,save='ahead',sizes=(512,1024,1337,2048,3072,4095),reps=2):
    import batch.group as group
    importlib.reload(group)
    importlib.reload(bp)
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
        for n in sizes:
            tokens=session.encode(text,'low')[:n]
            assert len(tokens)==n
            prev=None
            for name in (['divide','ahead'] if trial%2==0 else ['ahead','divide']):
                m.residency.before_prefill()
                m.clear_hist()
                sync()
                t0=time.perf_counter()
                m.reset()
                bp.prefill(m,tokens,groupname=name,return_hidden=True)
                dt=time.perf_counter()-t0
                state=torch.cat([v.flatten().cpu() for v in m.state])
                hist=torch.stack([r.cpu() for r in m.hist.values()])
                if prev is not None:
                    assert torch.equal(state,prev[0]) and torch.equal(hist,prev[1])
                prev=state,hist
                absent=torch.stack([m.banks[i][0].slot.cpu()<0 for i in m.hist])
                need=int(((hist>0)&absent).sum())
                count=int(absent.sum())
                row=dict(size=n,trial=trial,mode=name,seconds=dt,tps=n/dt,missing=need,offloaded=count,coverage=round(need/count,5))
                records.append(row)
                print(trial,n,name,round(n/dt,1),row["coverage"],flush=True)
                (here/'experiments/profile'/(save+'.json')).write_text(json.dumps(records,indent=2))
    return records
