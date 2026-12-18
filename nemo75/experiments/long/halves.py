"""Measure remote classification of frozen DSA keys, transmitting FP32 scores."""
import ctypes as C
from statistics import median

def measure_halves(m,session,save='halves',trials=4):
    rp=Replay(session,here,262144,limit=512)
    v=session.spec.verifier
    p=session.spec.draft
    assert len(rp.tokens)==261632
    baseline=rp.once(place=False,direct=True)
    assert baseline['sha256']==json.loads((here/'experiments/long/coherent262.json').read_text())['direct']['sha256']
    probe=rp.start(0,False)
    p.suggest(probe[-1],0,2)
    tokens=v.tokens.clone().tolist()
    sync()
    torch.cuda.empty_cache()
    temps={}
    count=163840
    t=time.perf_counter()
    for i,idx in m.indices.items():
        rank=1-idx.rank
        x=idx.keys[:count].to(rank,non_blocking=True)
        a=torch.tensor([0,x.data_ptr()],device=rank,dtype=torch.int64)
        temps[i]=(x,a)
    sync()
    print('mirror',round((time.perf_counter()-t)*1000,3),memory_stats(),flush=True)
    def select(n):
        sync()
        assert n==0 or 2048<n<=count<=len(rp.tokens)
        m.lib.schedule(0)
        ordinal=0
        for i,k in enumerate(engine.SHAPE):
            if k=='E':continue
            if i in temps:
                assert not m.lib.add_mirror(ordinal,C.c_void_p(temps[i][1].data_ptr()),n)
            ordinal+=1
    ref={}
    rows=[]
    strategies=[0,65536,98304,114688,131072,147456,163840]
    try:
        for trial in range(trials):
            for cut in strategies[::1 if trial%2==0 else -1]:
                select(cut)
                for w in (2,3):
                    rp.start(0,False)
                    v.predict(tokens[:w])
                    v.commit(1)
                    data=v.logits[:w].cpu()
                    assert torch.equal(data,ref.setdefault(w,data)),(w,cut)
                warm=rp.start(0,False)
                session.decode(warm,28)
                row=rp.once(place=False)
                row.update(cut=cut,trial=trial)
                rows.append(row)
                print('partition',trial,cut,row['tps'],row['windows'],flush=True)
                (here/'experiments/long'/(save+'.json')).write_text(json.dumps(rows,indent=2))
    finally:select(0)
    # No DSA partition while we test draft-only alternatives.
    lib=C.CDLL(str(STATE/'prof/variant.so'))
    orig=p.lib
    for op in ('draft_init','propose','extend_draft'):getattr(lib,op).restype=C.c_char_p
    lib.subset.argtypes=[C.c_int,C.c_float,C.c_float]
    p.lib=lib
    alternative=[]
    try:
        options=((4,0,0.,0.),(1,16384,0.,0.),(2,8192,0.,0.),(2,16384,0.,0.),(2,16384,-.05,-.10),(4,16384,0.,0.))
        for trial in range(3):
            for mode in options[::1 if trial%2==0 else -1]:
                assert not lib.subset(*mode[1:])
                p.configure(mode[0])
                warm=rp.start(0,False)
                session.decode(warm,24)
                r=rp.once(place=False)
                r.update(trial=trial,setting=options.index(mode),configuration=mode)
                alternative.append(r)
                print('alternative',trial,r['setting'],r['tps'],r['windows'],flush=True)
                (here/'experiments/long/candidates.json').write_text(json.dumps(alternative,indent=2))
    finally:
        p.lib=orig
        p.configure(4)
    cache.check(True)
    return rows

session.wave_order=0
session.auto_slots=None
change(304)
run('experiments/profile/swap.py')
swap(m,session,'peerscore')
distributed_rows=measure_halves(m,session)
