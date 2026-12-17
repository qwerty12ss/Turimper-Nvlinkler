"""Aggregate max(rank0,rank1) per paired round. Positive delta means lower latency."""
import csv,statistics as st,json
from pathlib import Path
import math,sys

def write(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    tmp.replace(path)

def compare(a,b):
    assert len(a)==len(b) and all(t>0 and math.isfinite(t) for t in a+b)
    n=len(a)
    diffs=[x-y for x,y in zip(a,b)]
    pct=[100*(x-y)/x for x,y in zip(a,b)]
    p95=lambda s:sorted(s)[math.ceil(.95*len(s))-1]
    return dict(r6_us=round(st.median(a),4),new_us=round(st.median(b),4),r6_p95_us=round(p95(a),4),
                new_p95_us=round(p95(b),4),paired_us_saved=round(st.median(diffs),4),
                paired_latency_reduction_pct=round(st.median(pct),3),wins=sum(d>0 for d in diffs),n=n)
def paired(path,prefix,expected):
    a,b=[json.loads((path/(prefix+str(rank)+'.json')).read_text()) for rank in [0,1]]
    assert a['bitwise'] and b['bitwise'] and len(a['records'])==len(b['records'])==expected
    for x,y in zip(a['records'],b['records']):
        t,u=x.pop('t'),y.pop('t')
        assert x==y and t.keys()==u.keys()
        def worst(key):
            assert len(t[key]['runs_us'])==len(u[key]['runs_us'])==a['rounds']==b['rounds']
            return list(map(max,t[key]['runs_us'],u[key]['runs_us']))
        for key in t:
            if key=='R6':continue
            yield dict(**x,variant=key,**compare(worst('R6'),worst(key)))
def save(path,what):
    if what=='qsa':
        rows=list(paired(path,'qsa',24))
        write(path/'qsa.csv',rows)
        for t in rows:
            if t['layout']=='pitch' and t['op']=='score_select_merge' and t['mode']==('B' if t['k']==128 else 'S'):
                print('Full QSA (10 layers)',t)
    if what=='w13':
        rows=[t for k in (128,256,512) for t in paired(path,f'w13-{k}-',100)]
        write(path/'w13.csv',rows)
        agg=[]
        for t in rows:
            if t['source']=='capture':print('Archived W13',t)
        for op in ('w13','pair'):
            for lo,hi in [(16,31),(32,51),(52,64),(16,64)]:
                subset=[t for t in rows if t['source']=='sweep' and t['op']==op and lo<=t['u']<=hi]
                assert len(subset)==3*(hi-lo+1)
                agg.append(dict(op=op,low=lo,high=hi,cases=len(subset),wins=sum(t['paired_us_saved']>0 for t in subset),
                           median_us_saved=st.median(t['paired_us_saved'] for t in subset),
                           median_pct=st.median(t['paired_latency_reduction_pct'] for t in subset)))
                print('Sweep',agg[-1])
        write(path/'w13-groups.csv',agg)
if __name__=='__main__':
    for op in ['qsa','w13'] if len(sys.argv)==2 else sys.argv[2:]:save(Path(sys.argv[1]),op)
