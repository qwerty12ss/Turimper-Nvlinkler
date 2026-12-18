"""Which short prompt lengths benefit from the sharded dense products after packing?"""
def packed_comparison(reps=3):
    rows=[]
    ref={}
    tokens=session.encode(fixed_input(session,here,3,3000),'low')
    for rep in range(reps):
        for size in (4,64,256,512,1024,1337,2048):
            for split in ([0,1] if rep%2==0 else [1,0]):
                session.prefix=None
                m.share_limit=2048 if split else 0
                sync()
                t=time.perf_counter()
                first,_=session.prompt(tokens[:size],True,128)
                sync()
                dt=time.perf_counter()-t
                sig=signature_of_prefix(session)
                assert ref.setdefault(size,sig)==sig,(size,split)
                rows.append(dict(mode=split,n=size,trial=rep,ttft_ms=round(1000*dt,3),
                                 tps=round(size/dt,2),mem=memory_stats(),different=[],sha256=sig['logits']))
                print('split',rep,size,split,round(size/dt,2),round(dt*1000,3),[r['free'] for r in rows[-1]['mem']],flush=True)
                (here/'experiments/long/share_packed.json').write_text(json.dumps(rows,indent=2))
    cache.check(True)
    return rows

session.prefix=None
session.ask(fixed_input(session,here,4,1337),64,reuse=False)
m.place(m.prefetch_profile)
packed_rows=packed_comparison()
m.share_limit=0
