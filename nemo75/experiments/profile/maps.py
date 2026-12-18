"""Measure batching the per-layer placement snapshots and GPU expert lookup."""
from batch.slots import prepare
from experiments.profile.device import staged

def lookup_effect(session,tag="maps",reps=4,sizes=(5,16,64,256,512,768,1024,1337,2048,3840)):
    mode=0
    original=bs.prefill
    old_group=bp.grouped
    def variant(model,tokens,*args,**kwargs):
        bp.grouped=old_group
        if mode:
            ahead=kwargs['groupname']=='ahead'
            prepare(model,model.ahead_fraction if ahead else None)
            if mode==2:
                assert not ahead
                kwargs['groupname']='small'
            if mode in (3,4):
                assert not ahead
                bp.grouped=staged
                kwargs['groupname']='device'
            if mode in (4,5):kwargs['mode']=4
            if mode==6:kwargs['mode']=1
        return original(model,tokens,*args,**kwargs)
    data=[]
    try:
        session.prefix=None
        session.ask(fixed_input(session,here,4,1337),64,reuse=False)
        bs.prefill=variant
        for rep in range(reps):
            source=session.encode(fixed_input(session,here,rep,3968),'low')
            for size in sizes:
                ref=None
                modes=[0,1,2,3,4,5,6] if size<=256 else ([0,1,3,4,5,6] if size<=768 else [0,1,5,6])
                for mode in modes[::1 if rep%2==0 else -1]:
                    session.prefix=None
                    sync()
                    t0=time.perf_counter()
                    first,_=session.prompt(source[:size],True,128)
                    sync()
                    dt=time.perf_counter()-t0
                    sig=signature_of_prefix(session)
                    if ref is None:ref=sig
                    assert sig==ref,(size,mode)
                    data.append(dict(family=rep,size=size,alpha=mode,ttft_ms=round(1000*dt,3),
                                     tps=round(size/dt,2),mem=memory_stats(),sha256=sig['logits']))
                print('lookup',rep,size,[r['ttft_ms'] for r in data[-len(modes):]],flush=True)
                (here/'experiments/profile'/(tag+'.json')).write_text(json.dumps(data,indent=2))
    finally:
        bs.prefill=original
        bp.grouped=old_group
    cache.check(True)
    return data

session.ahead_min=1023
timing_maps=lookup_effect(session)
