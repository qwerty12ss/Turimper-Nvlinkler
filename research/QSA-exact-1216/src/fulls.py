from pathlib import Path
import numpy as np
import csv,sys,json
def read(k,t):return list(map(json.loads,Path(f'results/{t}a{k}/results.jsonl').read_text().splitlines()))
def output(k):
 v=read(k,'fullspeed');base=read(k,'base')[0]
 assert len(v)==48
 for x in v+read(k,'fullaudit'):
  assert x['cached']>0 and x['prompt']==int(k)*1024 and x['image_tokens']==1024 and x['cache_safe'] and x['answer_ok'] and not x['mismatch'] and not x['preemptions']
  for key in ('id_hash','text_hash','generated','windows','accepted','drafted'):assert x[key]==base[key]
 arms=['live2','live1','live2full','live1full']
 groups=[{x['phase']:x for x in v[i:i+4]} for i in range(0,len(v),4)]
 assert all(len(g)==4 for g in groups)
 rng=np.random.default_rng(int(k)+270)
 draws=rng.integers(len(groups),size=(30000,len(groups)));rows=[]
 for metric in ('window_ms','decode_s','decode_tps','ttft_s','visible_s','wall_s','accepted_pct'):
  for u,w in [(0,1),(0,2),(0,3),(2,3),(1,3)]:
   a,b=np.array([[g[arms[x]][metric] for g in groups] for x in (u,w)])
   diff=b-a;lo,hi=np.percentile(100*diff[draws].mean(1)/a[draws].mean(1),[2.5,97.5])
   label=['H19-S','B4-S','H19-B','B4-B']
   rows.append(dict(k=k,metric=metric,ref=label[u],candidate=label[w],A=a.mean(),B=b.mean(),delta=diff.mean(),delta_pct=100*diff.mean()/a.mean(),lo=lo,hi=hi,n=len(a),win=int(((diff>0) if metric=='decode_tps' else (diff<0)).sum())))
   if metric=='window_ms':print(k,metric,label[u],label[w],np.round([a.mean(),b.mean(),100*diff.mean()/a.mean(),lo,hi],4))
 with open(f'data/full{k}.csv','w') as f:
  wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
for k in sys.argv[1:]:output(k)
