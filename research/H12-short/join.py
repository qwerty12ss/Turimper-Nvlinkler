"""Independent short comparison. Never put held-out results into the tree selector."""
import csv,sys,json,math,random,itertools,statistics as st
from collections import defaultdict
from pathlib import Path
src=Path(__file__).parent.resolve()
runs=src/'runs'
def items(name):
    p=runs/name
    assert (p/'done').exists()
    for ln in (p/'runs.jsonl').read_text().splitlines():
        if ln:
            r=json.loads(ln)
            if r['rep']>=0: yield r
def table(names,subset=None):
    results={}
    for name in names:
        for i in items(name):
            if subset and i['case'] not in subset: continue
            assert i['ref_equal'] and i['image_tokens']==1024 and i['cached']>=120000 and i['windows']>0
            key=i['case']
            by=results.setdefault(i['variant'],{})
            by.setdefault(key,[]).append(i)
    return results
def normalize(g):
    key=['prompt','cached','generated','ids_sha256','text_sha256']
    info={k:g[0][k] for k in key}
    assert all(all(i[k]==info[k] for k in key) for i in g),g[0]['case']
    return dict(info,case=g[0]['case'],n=len(g),**{k:st.mean(i[k] for i in g) for k in ['decode_s','accepted','drafted','windows','prefill_s']})
def aggregate(rows):
    s=lambda k:sum(i[k] for i in rows)
    d=s('decode_s')
    return dict(cases=len(rows),runs=s('n'),tokens=s('generated'),windows=s('windows'),accepted=s('accepted'),offered=s('drafted'),window=1000*d/s('windows'),accept=100*s('accepted')/s('drafted'),tps=(s('generated')-len(rows))/d,cost=1000*d/(s('generated')-len(rows)),pp=s('prefill_s')/len(rows))
def compare(ref,trial):
    assert set(trial).issubset(ref)
    a=[normalize(ref[k]) for k in sorted(trial)]
    b=[normalize(trial[k]) for k in sorted(trial)]
    for x,y in zip(a,b):
        for k in ['prompt','cached','generated','ids_sha256','text_sha256']:
            assert x[k]==y[k],(k,x['case'])
    x,y=map(aggregate,[a,b])
    rng=random.Random(940)
    ds=list(zip([z['decode_s'] for z in a],[z['decode_s'] for z in b]))
    boot=[]
    for i in range(5000):
        pair=rng.choices(ds,k=len(ds))
        boot.append(100*(sum(k[0] for k in pair)/sum(k[1] for k in pair)-1))
    boot.sort()
    out=dict(**y,delta=100*(y['tps']/x['tps']-1),delta_pp=y['accept']-x['accept'],delta_ms=y['window']-x['window'],faster=sum(i>j for i,j in ds),low=boot[125],high=boot[4874],slower_windows=sum(i['windows']<j['windows'] for i,j in zip(a,b)),same_windows=sum(i['windows']==j['windows'] for i,j in zip(a,b)))
    return {**{'ref_'+k:v for k,v in x.items()},**out}
def save(path,rows):
    with path.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    refs=sys.argv[1].split(',')
    for name in sys.argv[2:]:
        data=table([name])
        ref=table(refs,subset=set().union(*(set(d) for d in data.values())))['base']
        result=[]
        for v,rows in data.items():
            r=dict(suite=name,variant=v,**compare(ref,rows));result.append(r)
            print(name,v,r['cases'],r['tokens'],*(round(r[k],4) for k in ('ref_windows','windows','ref_window','window','ref_accept','accept','ref_tps','tps','delta','low','high','faster')))
        if result:save(runs/name/'vs-ref.csv',result)
