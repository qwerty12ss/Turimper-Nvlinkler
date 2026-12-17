from pathlib import Path
import collections,csv,statistics as st,sys,re
from diagnose import analyze,save,F
def table(m):
    analyze()
    order=[0,m]
    req=list(csv.DictReader((F/'data/requests.csv').open()))
    groups=collections.defaultdict(list);summary=[];pairs=[]
    for r in req:
        u=re.match(r'clean(\d+)k(\d+)m(\d+)-',r['tag'])
        if u:
            rep,k,c=map(int,u.groups())
            if c in order and (rep>=3)==(m==1787):
                assert r['phase']=='clean' and int(r['prompt'])==1024*k
                assert r['answer_ok']==r['cache_safe']==r['stopped']==r['prompt_ids_equal']=='True'
                assert not int(r['mismatch']) and int(r['image_tokens'])==1024
                groups[k,c,int(r['cached'])].append(r)
    for (k,c,q),rs in sorted(groups.items()):
        s=dict(size_k=k,mode=c,cached=q,runs=len(rs))
        for col in 'generated chunks prefill_s prefill_uncached_tps ttft_s visible_s wall_s decode_tps window_ms accepted_pct prefix_hits prefix_queries mm_hits mm_queries'.split():
            vals=[float(r[col]) for r in rs if r[col] not in ('','None')]
            s[col]=round(st.median(vals),6) if vals else ''
        ts=[float(r['prefill_s']) for r in rs]
        s.update(low_s=min(ts),high_s=max(ts))
        summary.append(s)
    for s in summary:
        if s['mode']!=m:continue
        ref=next((x for x in summary if x['mode']==0 and (x['size_k'],x['cached'])==(s['size_k'],s['cached'])),None)
        if not ref:continue
        p=dict(size_k=s['size_k'],cached=s['cached'],mode=m,n_control=ref['runs'],n_new=s['runs'])
        for col in ['prefill_s','ttft_s','visible_s','wall_s','window_ms','decode_tps','accepted_pct']:
            x,y=ref[col],s[col]
            p['old_'+col]=x;p['new_'+col]=y
            p[col+'_change_pct']=round(100*(x/y-1 if col=='prefill_s' else y/x-1),3) if x and y else ''
        pairs.append(p)
        print(*list(p.values())[:11])
    save(F/'data/summary.csv',summary)
    save(F/'data/pairs.csv',pairs)
if __name__=='__main__':table(int(sys.argv[1]))
