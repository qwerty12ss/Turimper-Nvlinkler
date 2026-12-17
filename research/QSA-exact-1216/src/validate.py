"""Recompute the evidence ledger from the raw rows and fail closed."""
import csv,sys,collections
from pathlib import Path
import numpy as np
def read(name):return list(csv.DictReader(open('data/'+name+'.csv')))
def write(name,items):
 with open('data/'+name+'.csv','w') as f:
  wr=csv.DictWriter(f,fieldnames=items[0]);wr.writeheader();wr.writerows(items)
summary=[];checks=[]
for name,mode,ds in [('b4',11,'real'),('confirm64',11,'real'),('confirm',11,'real'),('sweep4',11,'resized'),('b5',12,'real')]:
 d=read(name)
 gpu={int(x['gpu']) for x in d};assert len(gpu)==1;gpu=gpu.pop()
 v=collections.defaultdict(dict)
 for x in d:
  k,r,t,i,m=[int(x[p]) for p in ['k','rank','slot','it','mode']]
  assert m not in v[k,r,t,i];v[k,r,t,i][m]=float(x['us'])
 for k,r in sorted({p[:2]for p in v}):
  cells=[p for p in v if p[:2]==(k,r)]
  assert len(cells)==(38 if ds=='resized' else 57)
  ref=min((-4,-1),key=lambda j:np.median([v[x][j] for x in cells]))
  a,b=np.array([[v[p][ref],v[p][mode]] for p in cells]).T
  diff=a-b
  slots=[]
  for t in sorted(set(p[2] for p in cells)):
   idx=[i for i,p in enumerate(cells) if p[2]==t]
   slots.append(100*(1-np.median(b[idx])/np.median(a[idx])))
  summary.append(dict(series=name,inputs=ds,gpu=['05:00','82:00'][gpu],k=k,rank=r,mode=mode,ref=ref,control_us=np.median(a),candidate_us=np.median(b),paired_diff_us=np.median(diff),median_reduction_pct=100*np.median(diff)/np.median(a),min_slot_reduction_pct=min(slots),wins=int((diff>0).sum()),n=len(a)))
 c=read(name+'-check');j=read(name+'-join')
 assert all(x['score_diff']==x['top_diff']=='0'for x in c) and all(x['diff']=='0'for x in j)
 assert len(c)==10*len({p[:2] for p in v})
 def sumup(rows,f):return sum(int(q[f])for q in rows)
 checks.append(dict(series=name,rows=len(c),sets=sumup(c,'windows')*8,score_first=sumup(c,'first'),winners=sumup(c,'pairs'),final_ids=sumup(j,'pairs'),mismatches=0))
write('local',summary);write('checks',checks)
for name in dict.fromkeys(x['series'] for x in summary):
 t=[x for x in summary if x['series']==name]
 print(name,len(t),sum(x['wins'] for x in t),sum(x['n'] for x in t),round(min(x['median_reduction_pct'] for x in t),2),round(max(x['median_reduction_pct'] for x in t),2))
if 'all' not in sys.argv:sys.exit(0)
items=[];accuracy=[];tri=[];events=[]
for k in ('64','128','255','256','512'):
 audits=read('klb'+k)
 assert all(x['n']==x['m']==x['common']==x['positions']==x['same_bits'] and not int(x['bad_argmax']) and not int(x['changed_logits']) and not float(x['max']) for x in audits)
 accuracy.extend(dict(k=k,**x) for x in audits)
 for prefix in ['tri']+(['duptri'] if int(k)>=256 else []):
  tri.extend(read(prefix+'b'+k))
 import json
 group=['base','audit','speed']+(['dup'] if int(k)>=256 else [])+(['trace'] if k in ('64','128','512') else [])+(['route'] if k=='512' else [])
 for g in group:
  p=Path('results')/(g+'b'+k)
  assert (p/'done').exists()
  rows=list(map(json.loads,(p/'results.jsonl').read_text().splitlines()))
  for row in rows:
   assert row['answer_ok'] and row['cache_safe'] and not row['mismatch'] and row['image_tokens']==1024 and row['prompt']==int(k)*1024 and not row['preemptions']
   items.append({key:row[key] for key in ('k','tag','phase','prompt','cached','image_tokens','generated','id_hash','text_hash','windows','accepted','drafted','accepted_pct','window_ms','decode_s','decode_tps','prefill_s','ttft_s','visible_s','wall_s','answer_ok','mismatch')})
 for label in ('','b'):
  if (k=='255' or (label=='b' and k=='256') or (not label and k=='64')):continue
  t=read('trace'+label+k)
  for m in ['H19','B4']:
   y=[x for x in t if x['arm']==m]
   assert len(y)==4
   events.append(dict(session=label or 'a',k=k,arm=m,**{f:np.mean([float(x[f]) for x in y]) for f in ('local','addr','score','sel','qsa_gap','nccl','draft','attn','gap','total')}))
write('requests-b',items);write('accuracy-b',accuracy);write('tri',tri);write('traces',events)
for k in ('64','128','255','256','512'):
 rows=[x for x in items if int(x['k'])==int(k)]
 assert len({x['id_hash'] for x in rows})==1
 print(k,len(rows),rows[0]['generated'],rows[1]['cached'])
