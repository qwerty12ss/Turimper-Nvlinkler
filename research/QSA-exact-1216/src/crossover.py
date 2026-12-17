import sys,csv,json
from pathlib import Path
import numpy as np
rng=np.random.default_rng(20261216)
def get(k,s):
 return list(map(json.loads,Path(f'results/speed{s}{k}/results.jsonl').read_text().splitlines()))
def cluster(k,tag):
 rows=get(k,tag);size=2 if tag=='a' else 3
 groups=[{x['phase']:x for x in rows[i:i+size]}for i in range(0,len(rows),size)]
 assert len(groups)==(32 if size==2 else 18)
 if size==2:
  order=[x['phase'] for x in rows[::2]]
  ix=np.hstack([rng.choice(np.flatnonzero(np.array(order)==x),(50000,16)) for x in ['live2','live1']])
 else:ix=rng.integers(len(groups),size=(50000,len(groups)))
 def calc(m):
  y,z=np.array([[g[v][m] for g in groups]for v in ['live2','live1']]);d=z-y
  return y.mean(),z.mean(),y[ix].mean(1),d[ix].mean(1)
 return calc
values=[]
for k in sys.argv[1:]:
 a,b=cluster(k,'a'),cluster(k,'b')
 for metric in ['window_ms','decode_s','decode_tps','wall_s','ttft_s','visible_s']:
  p,q,aboot,adiff=a(metric)
  u,v,bboot,bdiff=b(metric)
  boot=100*(adiff+bdiff)/(aboot+bboot)
  lo,hi=np.percentile(boot,[2.5,97.5])
  result=dict(k=k,metric=metric,H19_a=p,B4_a=q,H19_b=u,B4_b=v,A_diff=q-p,B_diff=v-u,avg_delta=(q-p+v-u)/2,half_difference=(q-p-v+u)/2,avg_pct=100*(q-p+v-u)/(p+u),lo=lo,hi=hi)
  values.append(result)
  if metric=='window_ms':print(k,np.round([q-p,v-u,result['avg_delta'],result['avg_pct'],lo,hi],4))
with open('data/crossover.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=values[0]);w.writeheader();w.writerows(values)
