"""Paired trials. Restore the same cached state and regenerate the whole answer."""
import ctypes as C

def compare_candidates(session,tag,indices=range(8),size=3840,limit=384,repeat=2,
                       modes=((4,0,0.,0.),(1,16384,0.,0.),(2,8192,0.,0.),
                              (2,16384,0.,0.),(2,16384,-.05,-.10),
                              (4,16384,0.,0.),(2,32768,0.,0.),(4,0,-.08,-.08))):
    p=session.spec.draft
    original=p.lib
    lib=C.CDLL(str(STATE/'prof/variant.so'))
    for op in ('draft_init','propose','extend_draft'):getattr(lib,op).restype=C.c_char_p
    lib.subset.argtypes=[C.c_int,C.c_float,C.c_float]
    rows=[]
    try:
        for i in indices:
            text=fixed_input(session,here,i,size)
            session.prefix=None
            session.ask(text,limit,reuse=True)
            session.decode=Session.decode.__get__(session)
            try:ref=session.ask(text,limit,reuse=True)
            finally:del session.decode
            p.lib=lib
            for rep in range(repeat):
                for mode in modes[::1 if (rep+i)%2==0 else -1]:
                    width,common,a,b=mode
                    assert not lib.subset(common,a,b)
                    p.configure(width)
                    session.ask(text,24,reuse=True)
                    r=session.ask(text,limit,reuse=True)
                    assert r['sha256']==ref['sha256']
                    r.pop('text')
                    r.update(id=i,trial=rep,setting=modes.index(mode),configuration=mode,miss=cache.check(False)[0])
                    rows.append(r)
                    print('vocab',i,rep,r['setting'],r['windows'],r['proposals'],r['accepted'],r['decode_tps'],r['miss'],flush=True)
                    (here/'experiments/draft'/(tag+'.json')).write_text(json.dumps(rows,indent=2))
            p.lib=original
            p.configure(4)
    finally:
        p.lib=original
        p.configure(4)
    cache.check(True)
    return rows
run('experiments/long/seed_bench.py')
