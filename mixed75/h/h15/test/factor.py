"""Paired effects in blocks of four. Keep all orders and negative observations."""
from pathlib import Path
import csv,statistics,sys

folder=Path(sys.argv[1])
rows=list(csv.DictReader((folder/'short.csv').open()))
subset=[r for r in rows if r['tag'].startswith('factor512-')]
ref=next(r for r in rows if r['tag']=='f512-000-fox-10')
orders=[[10,15,18,17],[15,17,10,18],[17,18,15,10],[18,10,17,15]]
assert len(subset)==32
for trial in subset:
    assert trial['phase']=='clean' and trial['cached']=='523008' and trial['uncached']=='1280'
    assert trial['id_hash']==ref['id_hash'] and trial['text_hash']==ref['text_hash']
    assert trial['quick14']=='2' and trial['answer_ok']=='True'
    assert trial['repair15']==('2' if trial['mode'] in ['15','18'] else '0')
    assert trial['mismatch']=='0' and float(trial['preemptions'])==0
paired=[]
for i,order in enumerate(orders+orders[::-1]):
    group=subset[i*4:i*4+4]
    assert [int(r['mode']) for r in group]==order
    obs={int(r['mode']):r for r in group}
    for control,treatment in [(10,15),(10,17),(17,18),(15,18),(10,18)]:
        row=dict(block=i+1,baseline=control,variant=treatment)
        for k in ('prefill','ttft','visible','wall'):
            row[k+'_ms']=round(1000*(float(obs[control][k+'_s'])-float(obs[treatment][k+'_s'])),5)
        paired.append(row)
with (folder/'factor.csv').open('w') as f:
    w=csv.DictWriter(f, fieldnames=paired[0],lineterminator='\n')
    w.writeheader()
    w.writerows(paired)
for control,treatment in [(10,15),(10,17),(17,18),(15,18),(10,18)]:
    group=[r for r in paired if (r['baseline'],r['variant'])==(control,treatment)]
    print(control,treatment,end=' ')
    for k in ('prefill','ttft','visible','wall'):
        x=[r[k+'_ms'] for r in group]
        print(k,round(statistics.median(x),2),sum(t>0 for t in x),end=' ')
    print()
