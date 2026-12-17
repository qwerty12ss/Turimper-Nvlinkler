"""Generate shareable counters only. No inputs, activation values, or text."""
from pathlib import Path
import numpy as np
import csv,sys,json,collections
tag=sys.argv[1]
def write(name,items):
 with open('data/'+name+'.csv','w') as f:
  wr=csv.DictWriter(f,fieldnames=items[0].keys());wr.writeheader();wr.writerows(items)
def get(k,group):
 p=Path(f'results/{group}{tag}{k}/results.jsonl')
 assert (p.parent/'done').exists()
 return [json.loads(r) for r in p.read_text().splitlines()]
def read(file):
 return list(csv.DictReader(open('data/'+file+'.csv')))
fields='k tag phase prompt image_tokens cached generated windows accepted drafted accepted_pct prefill_s ttft_s visible_s decode_s decode_tps window_ms wall_s answer_ok mismatch preemptions id_hash text_hash'.split()
metrics='window_ms decode_tps ttft_s visible_s wall_s prefill_s accepted_pct'.split()
out=[];summary=[];audits=[];draws=50000;differences=collections.defaultdict(list)
rng=np.random.default_rng(20261216)
for k in map(int,sys.argv[2:]):
 base=get(k,'base');aud=get(k,'audit');samples=get(k,'speed')
 rows=base+aud+samples
 assert len(base)==2 and len(aud)==4 and len(samples)==64
 assert all(len({x[n] for x in rows})==1 for n in ('id_hash','text_hash','generated','windows','accepted','drafted'))
 assert all(x['image_tokens']==1024 and x['prompt']==int(k)*1024 and x['answer_ok'] and x['cache_safe'] and not x['mismatch'] and not x['preemptions'] for x in rows)
 assert base[0]['cached']==0 and base[1]['cached']>0 and len({x['cached'] for x in rows[1:]})==1
 checks=read('kl'+tag+str(k))
 assert len(checks)==3
 for d in checks:
  assert int(d['positions'])==int(d['same_bits'])==base[0]['generated'] and float(d['max'])==0 and not int(d['bad_argmax'])
  audits.append(dict(k=k,**d))
 out.extend({key:r[key] for key in fields} for r in rows)
 pairs=[{x['phase']:x for x in samples[i:i+2]} for i in range(0,len(samples),2)]
 order=[v['phase'] for v in samples[::2]]
 assert order.count('live1')==order.count('live2')==16
 # Preserve AB/BA balance and the paired observations during resampling.
 ix=np.hstack([rng.choice(np.flatnonzero(np.array(order)==x),(draws,16)) for x in ['live1','live2']])
 for metric in metrics:
  a,b=np.array([[p['live2'][metric],p['live1'][metric]] for p in pairs]).T
  diff=b-a
  delta=diff[ix].mean(1);df=delta/a[ix].mean(1)*100
  lo,hi=np.percentile(df,[2.5,97.5])
  differences[metric].append((a.mean(),b.mean(),a[ix].mean(1),delta))
  summary.append(dict(k=k,metric=metric,A=a.mean(),B=b.mean(),delta=diff.mean(),delta_pct=100*diff.mean()/a.mean(),lo=lo,hi=hi,
      A50=np.median(a),B50=np.median(b),paired_median=np.median(diff),A90=np.percentile(a,90),B90=np.percentile(b,90),
      B_wins=int(((diff>0) if metric=='decode_tps' else (diff<0)).sum()),ties=int((diff==0).sum()),n=len(a)))
  if metric in ('window_ms','wall_s'):print(k,metric,round(a.mean(),4),round(b.mean(),4),np.round([100*diff.mean()/a.mean(),lo,hi],3),flush=True)
write('requests',out);write('paired',summary);write('accuracy',audits)
aggregate=[]
for metric,points in differences.items():
 a,b,c,d=zip(*points)
 lo,hi=np.percentile(100*np.mean(d,0)/np.mean(c,0),[2.5,97.5])
 aggregate.append(dict(metric=metric,k_count=len(a),A=np.mean(a),B=np.mean(b),delta=np.mean(b)-np.mean(a),delta_pct=100*(np.mean(b)/np.mean(a)-1),lo=lo,hi=hi))
write('pooled',aggregate)
