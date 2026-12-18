"""Check duplicate route folding against all target logits and recurrent state."""
run('experiments/profile/swap.py')
swap(m,session,"paired")
for mode in (0,20,21,22):
    m.lib.schedule(mode)
    for width in (2,3):
        check_win(m,v,n=width,base=0)
        cache.before_prefill()
        check_win(m,v,n=width,base=2051)
    cache.check(True)

def pair_measure(m,session):
    reference=json.loads((here/'experiments/profile/local_cross.json').read_text())
    rows=[]
    for i in [0,1,2,4,6]:
        text=fixed_input(session,here,i,3840)
        session.prefix=None
        session.ask(text,256,reuse=True)
        for rep in range(3):
            for mode in ([0,20,21,22] if rep%2==0 else [22,21,20,0]):
                m.lib.schedule(mode)
                session.ask(text,24,reuse=True)
                # With a warm profile, there is little H2D traffic in these measurements.
                r=session.ask(text,256,reuse=True)
                assert r['sha256']==reference[i]['direct']['sha256']
                r.pop('text')
                r.update(id=i,mode=mode,trial=rep,stats=cache.check(False))
                print("pair",i,rep,mode,r['decode_tps'],r['stats'][0],flush=True)
                rows.append(r)
                (here/'experiments/draft/paired.json').write_text(json.dumps(rows,indent=2))
    m.lib.schedule(0)
    m.lib.capture(1)
    cache.check(True)
    return rows

paired_rows=pair_measure(m,session)
