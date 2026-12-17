from pathlib import Path
import numpy as np,csv,json
x=list(map(json.loads,Path('results/routeb512/results.jsonl').read_text().splitlines()))
ref=json.loads(Path('results/basea512/results.jsonl').read_text().splitlines()[0])
assert len(x)==64
for y in x:
 assert y['prompt']==524288 and y['image_tokens']==1024 and y['answer_ok'] and y['cache_safe'] and not y['mismatch'] and not y['preemptions']
 for item in ('id_hash','text_hash','generated','windows','accepted','drafted'):assert y[item]==ref[item]
assert len({a['cached'] for a in x[1:]})==1 and x[1]['cached']==523008
v=x
groups=[{x['phase']:x for x in v[i:i+2]} for i in range(0,len(v),2)]
order=np.array([p['phase']=='live2' for p in v[::2]])
assert order.sum()==16
rng=np.random.default_rng(1251216)
ix=np.hstack([rng.choice(np.flatnonzero(order==o),size=(50000,16)) for o in (True,False)])
rows=[]
for metric in ('window_ms','decode_s','decode_tps','ttft_s','visible_s','wall_s','accepted_pct'):
 a,b=np.array([[g[arm][metric] for g in groups] for arm in ('live2','live2full')])
 d=b-a;lo,hi=np.percentile(100*d[ix].mean(1)/a[ix].mean(1),[2.5,97.5])
 rows.append(dict(k=512,metric=metric,ref='H19-S',candidate='H19-B',A=a.mean(),B=b.mean(),delta=d.mean(),delta_pct=100*d.mean()/a.mean(),lo=lo,hi=hi,n=len(a),win=int(((d>0) if metric=='decode_tps' else (d<0)).sum())))
 print(metric,np.round([a.mean(),b.mean(),100*d.mean()/a.mean(),lo,hi],4),rows[-1]['win'])
with open('data/confirmroute512.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
