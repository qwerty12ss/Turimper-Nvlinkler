from intervals import *
def category(key,data):
    name,g=data
    if key[0]=='D':return 'draft'
    if 'cutlass' in name:
        return {(8,970,1):'lm_head',(8,48,1):'QKVZ',(8,16,1):'Out',(8,8,1):'shared_down',(8,4,6):'shared_up',(8,41,1):'QSA_projection',(2,1,11):'GDN_BA'}.get(g,'other_gemm')
    for s,k in [('merge13','W13'),('grouped2','W2'),('keep8_kernel','route'),('gate16','route'),('qsa_select','select'),('score11','score'),('ipc_tp2','push'),('finishDelta','commit'),('verifyRows','GDN_verify'),('_Z4down','HC'),('_Z3up4','HC'),('fin6finish','HC'),('_hc_combine','HC'),('nccl','nccl'),('humming','outer_moe')]:
        if s in name:return k
    return 'other'
rows=[]
for file in sorted(raw.glob('links14*-001-fox-18-tp*-*.tsv')):
    n,elapsed,start,end,events,names,sums,calls=analyze(file)
    cat={k:category(k,u) for k,u in names.items()}
    active=Counter()
    gross,exposed,only,union,quiet=Counter(),Counter(),Counter(),Counter(),Counter()
    last=start
    for t,op,key in sorted(events):
        dt=t-last
        if dt>0:
            live={k for k in active if active[k]>0}
            if not live:
                quiet['gap_0_2us' if dt<2000 else ('gap_2_10us' if dt<10000 else 'gap_10plus')]+=dt
            else:
                for k in live:union[k]+=dt
                if len(live)==1:exposed[next(iter(live))]+=dt
                only['+'.join(sorted(live))]+=dt
        active[cat[key]]+=op
        assert active[cat[key]]>=0
        last=t
    assert last==end and not sum(active.values()) and sum(only.values())+sum(quiet.values())==end-start
    for k,v in sums.items():gross[cat[k]]+=v
    for k in sorted([*gross,*quiet,'all','W13+W2']):
        allk=k=='all';gem=k=='W13+W2'
        span=sum(union[x] for x in ('W13','W2')) if gem else (end-start if allk else quiet.get(k,union[k]))
        alone=sum(exposed[x] for x in ('W13','W2')) if gem else (sum(only.values()) if allk else quiet.get(k,exposed[k]))
        rows.append(dict(tag=file.name.split('-tp')[0],rank=file.name.split('-tp')[1][0],n=n,category=k,period_us=round(elapsed,3),union_us=round(span/n/1000,3),exclusive_us=round(alone/n/1000,3)))
    if 'confirm512' in file.name and 'tp0' in file.name:
        print(quiet.most_common(),[(k,round(v/n/1e3)) for k,v in only.most_common(16)])
save('exclusive.csv',rows)
for k in sorted({r['category'] for r in rows}):
    r=[x for x in rows if x['category']==k and '512' in x['tag']]
    print(k,*[round(np.mean([x[u] for x in r])) for u in ['union_us','exclusive_us']])
