"""CPU-only gradient sampling diagnostic. Identical causal starts and number of MLP samples."""
from density import trace,scores,fit,bits,t,math,collections,statistics,Path,np,time,csv
options=('cycle','highest','importance17','importance41')
def pick(gs,key,turn,rng):
    n=len(gs)
    rot=t.arange(turn%min(n,16),n,16)
    m=len(rot)
    if key=='cycle':return rot,n/m
    level=t.linalg.vector_norm(gs.reshape(n,-1),dim=1)
    if key=='highest':return level.argsort(descending=True,stable=True)[:m],n/m
    p=level/level.sum() if level.sum()>0 else t.full_like(level,1./n)
    p=.25/n+.75*p
    ix=t.multinomial(p,m,replacement=True,generator=rng)
    weights=1./(m*p[ix])
    assert float(weights.max())<=4*n/m+1.e-5
    return ix,weights[:,None,None]
def compare_case(by_session=False):
    rows=collections.defaultdict(collections.Counter)
    ms=collections.defaultdict(list);choose=collections.defaultdict(list)
    visits=collections.Counter()
    generators={key:t.Generator().manual_seed(int(key[-2:])) for key in options if key.startswith('importance')}
    original=fit.earlier
    f=fit.Frozen();f.need_mlp()
    ss={};proj={}
    start=time.monotonic()
    split=[]
    for r,d in trace():
        before={key:rows[key].copy()for key in options}
        models={};active={};pending={}
        for key in options:
            p=(key,r['project'])
            state=ss.get((p,r['sid']),proj.get(p))
            models[key]=fit.Learner(f,bits,.5,'edge',state)
            active[key]=fit.Learner(f,bits,.5,'edge',state)
        for offset in range(0,len(d),fit.PACK):
            if offset>128 and (offset-fit.PACK)%128==0:
                for key in options:active[key].load(pending[key])
            group=d[offset:offset+fit.PACK]
            scores(f,active,group,rows)
            for key in options:
                def sample(gs,y,x,pre,co,res,attn,fr,p,mask,step,turn):
                    assert res is None and attn is None and mask==bits and step==16
                    begin=time.monotonic()
                    ix,scale=pick(gs,key,turn,generators.get(key))
                    visits[key]+=len(ix)
                    args=(gs[ix]*scale,y[ix],x[ix],pre[ix],co[ix])
                    choose[key].append((time.monotonic()-begin)*1000)
                    return original(*args,None,None,fr,p,mask,step=1,turn=0)
                fit.earlier=sample
                try:models[key].fit(group)
                finally:fit.earlier=original
                ms[key].append(models[key].times[-1])
                if (offset+fit.PACK)%128==0:pending[key]=models[key].state()
        for key in options:
            p=(key,r['project'])
            proj[p]=ss[p,r['sid']]=models[key].state()
        for key in options:
            split.append(dict(method=key,project=r['project'],session=r['sid'],idx=r['idx'],action=r['action'],
                **{f:rows[key][f]-before[key][f] for f in ('windows','eligible','baseline','hits','won','lost','first2')}))
        print('selection',r['idx'],rows['cycle']['windows'],round(time.monotonic()-start,1),flush=True)
    records=[]
    assert len(set(visits.values()))==1
    with open('data/density.csv')as f:ref=next(row for row in csv.DictReader(f) if row['stride']=='16')
    for key in options:
        q=rows[key];times=ms[key]
        item=dict(method=key,**q,sampled=visits[key],net=q['won']-q['lost'],ce_mean=q['delta_ce']/q['eligible'],
                  fit_s=sum(times)*.001,median_ms=statistics.median(times),choice_ms=statistics.median(choose[key]),
                  p95_choice_ms=float(np.percentile(choose[key],95)))
        assert q['windows']==3075 and q['rows']==13481 and q['baseline']==10892 and q['eligible']==12529
        if key=='cycle':
            for field in ('windows','rows','baseline','eligible','won','lost','first2','hits','sampled','net'):
                assert int(ref[field])==item[field],(field,ref[field],item[field])
        print(item,flush=True)
        records.append(item)
    if by_session:
        with open('data/selection.csv')as f:previous=list(csv.DictReader(f))
        assert len(records)==len(previous)
        for a,b in zip(records,previous):
            for field in ('method','windows','eligible','baseline','hits','won','lost','first2','delta_ce','net','sampled'):
                assert str(a[field])==b[field],(a[field],b[field])
        with open('data/selection-parts.csv','w')as stream:
            writer=csv.DictWriter(stream,fieldnames=split[0],lineterminator='\n');writer.writeheader();writer.writerows(split)
        return
    with open('data/selection.csv','w') as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0],lineterminator='\n');writer.writeheader();writer.writerows(records)
if __name__=='__main__':
    import sys
    with t.inference_mode():compare_case('--by-session' in sys.argv)
