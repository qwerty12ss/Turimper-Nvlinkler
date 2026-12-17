"""Offline bounds on picking between already measured trees. Counts only. No selection using held-out scores."""
from audit12 import *
def matched(name,series1,limit=None):
    universe=join.table(series1)
    if limit is None:
        keys=set(universe['base'])
    else:keys=set(limit)
    by={arm:{q:join.normalize(t[q]) for q in sorted(keys)} for arm,t in universe.items() if keys.issubset(t)}
    assert 'p138' in by and 'base' in by and 'p38' in by
    costs=[];gains=[]
    for q,r in by['p138'].items():
        for arm in by:
            test=by[arm][q]
            assert all(test[k]==r[k] for k in ('cached','prompt','ids_sha256','generated','text_sha256'))
        a={tag:v[q]['windows'] for tag,v in by.items()}
        mn=min(a.values())
        leaders='|'.join(t for t,x in a.items() if x==mn)
        c=a['p138']
        rec=dict(segment=name,case=q,nchoices=len(a),tokens=r['generated']-1,ref_windows=c,min_windows=mn,avoidable=c-mn,leaders=leaders,
                 p38=a['p38'],base=a['base'],ms_p138=r['decode_s']*1e3/c,ms_base=by['base'][q]['decode_s']*1e3/a['base'])
        costs.append(rec)
        gains.append(r['decode_s']*(1-mn/c))
    def total(k):return sum(r[k] for r in costs)
    d=sum(r['decode_s'] for r in by['p138'].values())
    upper=d-sum(gains)
    summary=dict(segment=name,n=len(keys),arms=len(by),choices='|'.join(sorted(by)),current_windows=total('ref_windows'),best_windows=total('min_windows'),avoidable=total('avoidable'),can_gain=sum(x['avoidable']>0 for x in costs),decode=total('tokens')/d,optimistic=total('tokens')/upper,potential_pct=100*(d/upper-1),ms_budget_per_call=1000*sum(gains)/len(keys),us_budget_per_window=1e6*sum(gains)/total('ref_windows'))
    print(name,len(keys),len(by),*(round(summary[k],4) for k in ('current_windows','best_windows','avoidable','can_gain','decode','optimistic','potential_pct','ms_budget_per_call','us_budget_per_window')))
    print('losses',[(z['case'],int(z['avoidable'])) for z in sorted(costs,key=lambda x:-x['avoidable']) if z['avoidable']>0][:10])
    return summary,costs
def run():
    primary=series('r6','tree screen transfer edit mixed lex-ab lex-c lex-more lex-edit lex-mixed validation holdout')
    tasks=[];data=[]
    for name,names,keys in [('all68',primary,None),('H',['r6-holdout'],hh),('D',['r6-validation'],dd),('lex52',series('r6','lex-ab lex-c lex-more lex-edit lex-mixed'),None),('stress16',series('r6','scripts confirm'),None)]:
        row,cost=matched(name,names,keys)
        data.append(row)
        tasks+=cost
    join.save(root/'headroom.csv',data);join.save(root/'headroom-cases.csv',tasks)
    endpoints=join.table(['h10-short'])['base']
    z=join.table(primary)['p138']
    values=[]
    for k,i in z.items():
        def f(a,key):return st.mean(t[key] for t in a)
        tok=i[0]['generated']-1
        left,right=endpoints[k],i
        values.append(dict(case=k,coins=tok,excess=f(right,'ttft_s')-f(left,'ttft_s'),saved=f(left,'decode_s')-f(right,'decode_s')))
    breakdown=[]
    for a,b in [(0,127),(128,255),(256,511),(512,999999)]:
        v=[x for x in values if a<=x['coins']<=b]
        if not v:continue
        row=dict(min_decoded=a,max_decoded=b,n=len(v),median_tokens=st.median(r['coins'] for r in v),mean_added_ttft_ms=st.mean(r['excess'] for r in v)*1000,mean_saved_decode_ms=st.mean(r['saved'] for r in v)*1000,estimated_saved_ms=st.mean(r['saved']-r['excess'] for r in v)*1000,wins=sum(r['saved']>r['excess'] for r in v))
        breakdown.append(row)
        print(a,b,'|',len(v),row['wins'],round(row['estimated_saved_ms'],1))
    join.save(root/'latency-bins.csv',breakdown)
if __name__=='__main__':run()
