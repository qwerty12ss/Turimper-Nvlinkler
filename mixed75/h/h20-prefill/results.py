"""Generate paired latency, acceptance and hardware tables from the local raw reports."""
from pathlib import Path
import collections,statistics as st,csv,sys,re,os
from diagnose import F,save
from stage import W
from tables import table
from proof import main
m=1787
table(m)
main(m)
with open('data/requests.csv') as f:raw=list(csv.DictReader(f))
pools=collections.defaultdict(list);sentinel=[]
for u in raw:
    x=re.fullmatch(r'reuse(\d+)k(\d+)m(\d+)-\d+-fox-18',u['tag'])
    if x:
        i,k,v=map(int,x.groups())
        assert int(u['cached'])>0 and u['phase']=='clean' and u['answer_ok']==u['cache_safe']=='True'
        pools[k,v].append(u)
    if u['phase']=='clean' and int(u['cached'])==0 and not u['tag'].startswith(('clean','prime')) and 'shadow' not in u['tag'].lower():
        sentinel.append(u)
save(F/'data/ablations.csv',sentinel)
summary=[]
for (k,v),r in sorted(pools.items()):
    x=dict(size_k=k,mode=v,runs=len(r),cached=int(r[0]['cached']))
    for col in ('ttft_s','visible_s','wall_s','prefill_s','decode_tps','window_ms','accepted_pct'):
        vals=[float(t[col]) for t in r]
        x[col]=round(st.median(vals),6)
        if col=='ttft_s':
            x['min_s']=min(vals);x['max_s']=max(vals)
    summary.append(x)
save(F/'data/reuse.csv',summary)
p=W/'engine.log'
if p.exists():
    evidence=[x for x in p.read_text(errors='replace').splitlines() if re.fullmatch(r'PP20 [a-zA-Z0-9 ,\[\]]+',x)]
    if evidence:(F/'data/calls.log').write_text('\n'.join(evidence)+'\n')
