"""Fresh placement A/B. Placement reset is always outside the timed request."""
import decode.resident as residence

def switch_policy(boost,weight,period):
    global cache
    sync()
    cache=m.residency=residence.Residency(m,m.prior,width=3,boost=boost)
    session.residency=cache
    cache.tail_weight=weight
    cache.period=period
    m.lib.schedule(0)
    m.lib.capture(1)

def promotion_compare(session,save,modes,trials=2,limit=384,ids=range(8),size=3840):
    results=[]
    ref={}
    texts={i:fixed_input(session,here,i,size) for i in ids}
    for trial in range(trials):
        for boost,weight,period in modes[::1 if trial%2==0 else -1]:
            switch_policy(boost,weight,period)
            session.ask(texts[0],32,reuse=False)
            for i in ids:
                session.prefix=None
                m.place(m.prior)
                group=dict(trial=trial,id=i,boost=boost,weight=weight,period=period)
                for mode in ('cold','warm'):
                    row=session.ask(texts[i],limit,reuse=True)
                    row.pop('text')
                    assert row['cached']==(size if mode=='warm' else 0)
                    assert row['sha256']==ref.setdefault(i,row['sha256'])
                    row['stats']=cache.check(False)
                    row['promoted']=cache.promotions
                    row['prefill_tps']=round(1000*(size-row['cached'])/row['ttft_ms'],2)
                    group[mode]=row
                    print('promote',trial,i,boost,weight,period,mode,round(row['prefill_tps']),row['decode_tps'],row['stats'][0],row['promoted'],flush=True)
                results.append(group)
                (here/'experiments/draft'/(save+'.json')).write_text(json.dumps(results,indent=2))
            cache.check(True)
    return results

change(312)
m.gather_blocks=0
run('experiments/draft/paired.py')
promotion_rows=promotion_compare(session,'promotion',[(128,0,0),(2048,0,32),(128,16,0),(2048,16,32)])
