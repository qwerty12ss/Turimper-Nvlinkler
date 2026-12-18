"""Non-default sizes for the two-stage pipeline. Compare exact state including MTP."""
def wave_sizes(session,tag='blocks',sizes=(24576,30720),widths=(4096,5120,6144)):
    data=[]
    original=session.chunk
    sig={}
    session.prefix=None
    short=session.encode(generate(session,here,max(sizes),.29,garden=True),'low')
    try:
        # Fit the 32K tier before starting the timer.
        session.prompt(short[:512],False,32256)
        m.place(m.prefetch_profile)
        for rep in range(2):
            for n in sizes:
                for width in widths[::1 if rep==0 else -1]:
                    assert n>=2*width
                    session.prefix=None
                    sync()
                    torch.cuda.empty_cache()
                    for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
                    session.chunk=width
                    print('blocks',n,width,'start',time.strftime('%T'),flush=True)
                    t0=time.perf_counter()
                    first,_=session.prompt(short[:n],True,128)
                    sync()
                    dt=time.perf_counter()-t0
                    mem=memory_stats()
                    state=signature_of_prefix(session)
                    old=sig.setdefault(n,state)
                    diff=[k for k in old if state[k]!=old[k]]
                    data.append(dict(n=n,width=width,rep=rep,tps=round(n/dt,3),seconds=dt,
                                     first=first,mem=mem,signature=state,different=diff))
                    print('blocks',n,width,round(n/dt,2),[v['peak'] for v in mem],[v['free'] for v in mem],diff,flush=True)
                    (here/'experiments/long'/(tag+'.json')).write_text(json.dumps(data,indent=2))
                    if diff or min(v['free'] for v in mem)<450:
                        return data
        cache.check(True)
        return data
    finally:
        session.chunk=original
        session.prefix=None
        sync()
        torch.cuda.empty_cache()

compare_blocks=wave_sizes(session)
