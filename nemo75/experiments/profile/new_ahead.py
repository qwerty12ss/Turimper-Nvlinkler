m.share_min=32
"""Tune speculative H2D with the revised, disjoint document profile."""
def short_transfer(session,tag='packed_ahead',fractions=(0,.08,.14,.2,.3),reps=3):
    prev=session.ahead_min,session.prefetch_fraction
    sizes=(256,512,768,1024,1337,2048)
    data=[]
    try:
        # Keep the capacity stable. Include prefix snapshots and the last token.
        session.prefix=None
        session.ask(fixed_input(session,here,4,1337),64,reuse=False)
        m.place(m.prefetch_profile)
        for rep in range(reps):
            source=session.encode(fixed_input(session,here,rep,3000),'low')
            for size in sizes:
                ref=None
                for frac in fractions[::1 if rep%2==0 else -1]:
                    session.prefix=None
                    session.ahead_min=32 if frac else 131072
                    session.prefetch_fraction=frac
                    sync()
                    t0=time.perf_counter()
                    first,_=session.prompt(source[:size],True,128)
                    sync()
                    dt=time.perf_counter()-t0
                    sig=signature_of_prefix(session)
                    if ref is None:ref=sig
                    assert sig==ref,(size,frac)
                    data.append(dict(family=rep,size=size,alpha=frac,ttft_ms=round(1000*dt,3),
                                     tps=round(size/dt,2),mem=memory_stats(),sha256=sig['logits']))
                print('new ahead',rep,size,[r['tps'] for r in data[-len(fractions):]],flush=True)
                (here/'experiments/profile'/(tag+'.json')).write_text(json.dumps(data,indent=2))
    finally:session.ahead_min,session.prefetch_fraction=prev
    cache.check(True)
    return data

m.share_limit=1024
short_transfers=short_transfer(session)
