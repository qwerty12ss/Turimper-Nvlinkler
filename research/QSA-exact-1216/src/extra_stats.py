import csv,json,sys
from pathlib import Path
import numpy as np
rng=np.random.default_rng(20261216)
def write(path,rows):
 with open(path,'w') as f:
  wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def values(name):
 return list(map(json.loads,Path(f'results/{name}/results.jsonl').read_text().splitlines()))
def compare(k,phase,seq):
 pairs=[{x['phase']:x for x in seq[i:i+2]} for i in range(0,len(seq),2)]
 a,b=np.array([[p['live2']['window_ms'],p['live1']['window_ms']] for p in pairs]).T
 ix=rng.integers(len(pairs),size=(30000,len(pairs)))
 lo,hi=np.percentile(100*(b-a)[ix].mean(1)/a[ix].mean(1),[2.5,97.5])
 return dict(k=k,phase=phase,pairs=len(pairs),mean_a=a.mean(),mean_b=b.mean(),delta_pct=100*(b.mean()/a.mean()-1),lo=lo,hi=hi,wins=int((b<a).sum()))
rows=[];activities=[]
for k in (64,128,256,512):
 ref=values('basea'+str(k))[0]
 samples=values('speeda'+str(k))
 for n,first in [('AB','live2'),('BA','live1')]:
  chosen=sum([samples[i:i+2] for i in range(0,len(samples),2) if samples[i]['phase']==first],[])
  rows.append(compare(k,n,chosen))
 for name in ['trace','fullaudit','fullspeed','retest','confirmroute']:
  if not Path(f'results/{name}a{k}/done').exists():continue
  ext=values(f'{name}a{k}')
  for x in ext:
   assert x['prompt']==1024*k and x['image_tokens']==1024 and x['answer_ok'] and not x['mismatch'] and not x['preemptions']
   for key in ('id_hash','text_hash','generated','windows','accepted','drafted'):assert x[key]==ref[key]
   activities.append({f:x[f] for f in ('k','tag','phase','prompt','cached','image_tokens','generated','id_hash','windows','accepted','drafted','accepted_pct','window_ms','decode_s','decode_tps','ttft_s','visible_s','wall_s','answer_ok','mismatch')})
  if name=='retest':
   assert ext[0]['cached']==0 and len(ext)==34 and all(x['cached']>0 for x in ext[1:])
   rows.append(compare(k,'repeat',ext[2:]))
 if k!=64:
  tr=list(csv.DictReader(open(f'data/trace{k}.csv')))
  assert len(tr)==8
write('data/order.csv',rows)
write('data/extra.csv',activities)
