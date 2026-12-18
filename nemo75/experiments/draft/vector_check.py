"""Fresh DSO, exact windows, then interleaved throughput on real loaded weights."""
run('experiments/profile/swap.py')
swap(m,session,"vector")
for mode in (0,30,31,32):
    m.lib.schedule(mode)
    for width in (2,3):
        check_win(m,v,n=width,base=0)
        cache.before_prefill()
        check_win(m,v,n=width,base=2051)
    cache.check(True)

def vector_measure(m,session):
    reference=json.loads((here/'experiments/profile/local_cross.json').read_text())
    rows=[]
    for i in [0,1,2,4,6]:
        text=fixed_input(session,here,i,3840)
        session.prefix=None
        session.ask(text,256,reuse=True)
        for rep in range(3):
            for mode in ([0,30,31,32] if (rep+i)%2==0 else [32,31,30,0]):
                m.lib.schedule(mode)
                session.ask(text,24,reuse=True)
                r=session.ask(text,256,reuse=True)
                assert r['sha256']==reference[i]['direct']['sha256']
                r.pop('text')
                r.update(id=i,mode=mode,trial=rep,stats=cache.check(False))
                print("vector",i,rep,mode,r['decode_tps'],r['stats'][0],flush=True)
                rows.append(r)
                (here/'experiments/draft/vector_check.json').write_text(json.dumps(rows,indent=2))
    m.lib.schedule(0)
    m.lib.capture(1)
    cache.check(True)
    return rows

vector_rows=vector_measure(m,session)
