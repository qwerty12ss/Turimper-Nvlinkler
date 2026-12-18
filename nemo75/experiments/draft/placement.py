def place_changed(m,profile):
    import time
    moved=0
    start=time.perf_counter()
    for i,banks in m.banks.items():
        prev=banks[0].slot.cpu().tolist()
        targets=torch.argsort(torch.tensor(profile[str(i)]),descending=True,stable=True)[:banks[0].capacity].tolist()
        wanted=set(targets)
        add=[n for n in targets if prev[n]<0]
        if not add:continue
        remove=[n for n,p in enumerate(prev) if p>=0 and n not in wanted]
        assert len(add)==len(remove)
        moved+=len(add)
        for e,f in zip(add,remove):
            prev[e],prev[f]=prev[f],-1
        for b in banks:
            for e in add:b.hot[prev[e]].copy_(b.host[e],non_blocking=True)
            b.slot.copy_(torch.tensor(prev,dtype=torch.int32))
    sync()
    print('moved',moved,'seconds',round(time.perf_counter()-start,3))

def replay_bound(m,v,n=4,count=24):
    speed_win(m,v,n,count)
    freq=m.profile()
    print('active',max(sum(a>0 for a in b) for b in freq.values()))
    place_changed(m,freq)
    speed_win(m,v,n,count)
    place_changed(m,profile)
