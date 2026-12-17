"""Resample complete trajectories, never individual windows. Descriptive only."""
from aggregate import *
import random,collections
base=read(D/'results/real1.jsonl')+read(D/'results/code1.jsonl')
groups=sorted({(r['project'],r['sid'])for r in base})
def aggregate(xs):
    return sum(x['generated']-1 for x in xs)/sum(x['decode_s'] for x in xs)
def scan(arm,q):
    rng=random.Random(74101)
    assert all(v['id_hash']==r['id_hash'] and v['message_hash']==r['message_hash'] and v['prompt_hash']==r['prompt_hash'] and v['cached']==r['cached'] for v,r in zip(q,base,strict=True))
    dt=[];bt=[];wins=[]
    for group in groups:
        take=lambda xs:[r for r in xs if (r['project'],r['sid'])==group]
        a,b=take(q),take(base)
        dt.append(sum(x['decode_s']for x in a))
        bt.append(sum(x['decode_s']for x in b))
        dw=sum(x['windows']for x in b)-sum(x['windows']for x in a)
        wins.append(dw)
        sessions.append(dict(arm=arm,group='/'.join(group),windows_delta=dw,rate_pct=100*(bt[-1]/dt[-1]-1),**stats(a)))
    rates=[]
    for _ in range(5000):
        sample=rng.choices(range(len(groups)),k=len(groups))
        rates.append(100*(sum(bt[j] for j in sample)/sum(dt[j]for j in sample)-1))
    rates.sort()
    warm=[r for r in q if r['cached']>0]
    cold=[r for r in q if r['cached']==0]
    rows.append(dict(arm=arm,pct=100*(aggregate(q)/aggregate(base)-1),blocks=len(groups),positive=sum(a<b for a,b in zip(dt,bt)),q025=rates[125],q975=rates[4874],saved=sum(wins),worst=min(wins),best=max(wins),warm_ttft=statistics.mean(r['ttft_s']for r in warm),cold_ttft=statistics.mean(r['ttft_s']for r in cold),visible_n=sum(r['visible_s'] is not None for r in q),visible_mean=statistics.mean(r['visible_s']for r in q if r['visible_s'] is not None),wall=sum(r['wall_s']for r in q)))
    for act in sorted(set(r['action']for r in base)):
        a,b=[[r for r in sample if r['action']==act]for sample in (q,base)]
        actions.append(dict(arm=arm,action=act,delta=sum(r['windows'] for r in b)-sum(r['windows'] for r in a),pct=100*(aggregate(a)/aggregate(b)-1),**stats(a)))
rows=[];sessions=[];actions=[]
scan('H15',base)
for p in sorted((D/'results').glob('r*.jsonl')):
    if p.name=='real1.jsonl':continue
    c=p.with_name('c'+p.name[1:])
    if c.is_file():
        q=read(p)+read(c)
        if len(q)==len(base):scan(p.stem[1:],q)
for p in sorted((D/'results').glob('fr*.jsonl')):
    c=p.with_name('fc'+p.name[2:])
    if c.is_file():
        q=read(p)+read(c)
        if len(q)==len(base):scan('F'+p.stem[2:],q)
save(D/'data/sessions.csv' ,sessions);save(D/'data/actions.csv',actions);save(D/'data/stability.csv',rows)
