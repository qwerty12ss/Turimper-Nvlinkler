def reproduce(m,session,n=1337,cycles=8,modes=('divide',)):
    records={}
    sync()
    m.residency.before_prefill()
    tokens=session.encode(docs*2,'low')[:n]
    starts=[]
    for i in range(cycles):
        name=modes[i%len(modes)]
        m.reset()
        m.clear_hist()
        m.residency.before_prefill()
        h=bp.prefill(m,tokens,return_hidden=True,groupname=name)
        sync()
        out={j:x.cpu() for j,x in enumerate(m.state)}
        hist=torch.stack([r.cpu() for r in m.hist.values()])
        if i==0:prev=out;first=hist
        diff=[(j,(t-prev[j]).abs().max().item()) for j,t in out.items() if not torch.equal(t,prev[j])]
        starts.append((i,name,len(diff),diff[:1],int((hist!=first).sum()),int(h.isfinite().all())))
        if diff:print(starts[-1],flush=True)
    print(n,cycles,sum(x[2]>0 for x in starts))
    return starts
