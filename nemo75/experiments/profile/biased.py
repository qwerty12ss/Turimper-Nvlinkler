"""Is the first prefill benefit large enough to pay for any additional decode misses?"""
import numpy as np
from experiments.profile.doc_report import candidates

def biased(size_tag='biased_short',generation_tag='biased4'):
    ref={}
    a=np.load(STATE/'prof/prefill_cal.npz')
    profiles={n:{str(i):p.tolist() for i,p in zip(a['layers'],candidates(a,n))} for n in (0,2,4,8,16)}
    original=m.prior
    sizes=(512,768,1024,1337,2048)
    docs_test=[(j,k,tokens) for j,k,tokens in documents(session,here) if j>=4 and k<2]
    items=[]
    rows=[]
    try:
        # Preserve calibrated capacity and decode priority. Only the initial
        # placement and the order for speculative H2D copies change.
        for rep in range(2):
            for alpha in ([0,2,4,8,16] if rep==0 else [16,8,4,2,0]):
                m.prior=profiles[alpha]
                m.place(m.prior)
                for j,k,tokens in docs_test:
                    if k!=rep:continue
                    for size in sizes:
                        session.prefix=None
                        sync()
                        t=time.perf_counter()
                        first,_=session.prompt(tokens[:size],True,128)
                        sync()
                        dt=time.perf_counter()-t
                        need=sum(int(((pair[0].slot.cpu()<0)&(m.hist[i].cpu()>0)).sum()) for i,pair in m.banks.items())
                        sig=signature_of_prefix(session)
                        assert ref.setdefault((j,k,size),sig)==sig
                        items.append(dict(family=j,index=k,alpha=alpha,size=size,ttft_ms=round(dt*1000,3),
                                          tps=round(size/dt,2),need=need,first=first,sha256=sig['logits']))
                (here/'experiments/profile'/(size_tag+'.json')).write_text(json.dumps(items,indent=2))
                print('pref_profile',rep,alpha,len(items),flush=True)
        for rep in range(2):
            for i in (0,1,2,4,6):
                text=fixed_input(session,here,i,3840)
                for alpha in ([0,4,8,16] if (rep+i)%2==0 else [16,8,4,0]):
                    m.prior=profiles[alpha]
                    session.prefix=None
                    m.place(m.prior)
                    item=dict(id=i,trial=rep,setting=alpha)
                    for phase in ('cold','warm'):
                        r=session.ask(text,384,reuse=True)
                        r.pop('text')
                        assert ref.setdefault(i,r['sha256'])==r['sha256']
                        r.update(stats=cache.check(False),mem=memory_stats())
                        print('document_run',rep,alpha,i,phase,r['ttft_ms'],r['decode_tps'],r['stats'][0],flush=True)
                        item[phase]=r
                    rows.append(item)
                    (here/'experiments/profile'/(generation_tag+'.json')).write_text(json.dumps(rows,indent=2))
    finally:m.prior=original
    cache.check(True)
    return rows

change(304)
rewrite(m,15)
m.lib.schedule(1)
change(328)
with guided(session,HISTORY[4]):
    biased_ab=biased()
run('experiments/profile/after_bias.py')
