import os,sys,json,csv,statistics as st,random
import numpy as np
from pathlib import Path
from kl import compare
R=Path(__file__).resolve().parents[1]
def write(name,items):
 with (R/'data'/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0].keys());w.writeheader();w.writerows(items)
def schedule(k,n=32):
 seq=['AB','BA']*(n//2)
 random.Random(20261216+int(k)).shuffle(seq)
 return ['live2' if x=='A' else 'live1' for x in ''.join(seq)]
def load(group):
 return [json.loads(v) for v in (R/'results'/(group+tag+k)/'results.jsonl').read_text().splitlines()]
tag,k,task=sys.argv[1:]
if task=='order':
 print(','.join('18:'+s+':fox' for s in schedule(k)));sys.exit()
base=load('base');aud=load('audit')
rows=base+aud
if task=='audit':
 checks=[compare(aud[0]['tag'],v['tag']) for v in aud[1:]]
 write('kl'+tag+k+'.csv',checks)
 for r in checks:print('KL',r['ref'],r['variant'],r['max'],r['same_bits'])
 assert all(r['positions']==r['n']==r['m']==r['common']==r['same_bits'] and not r['changed_logits'] and not r['bad_argmax'] and not r['max'] for r in checks)
else:
 speed=load('speed');rows+=speed
 assert [x['phase'] for x in speed]==schedule(k)
 pairs=[{x['phase']:x for x in speed[i:i+2]} for i in range(0,len(speed),2)]
 rng=np.random.default_rng(20261216+int(k));res=[]
 for metric in ['window_ms','decode_s','decode_tps','ttft_s','visible_s','wall_s','prefill_s','accepted_pct']:
  a,b=np.array([[p['live2'][metric],p['live1'][metric]] for p in pairs]).T
  ix=rng.integers(len(a),size=(30000,len(a)));delta=b-a
  lo,hi=np.percentile(100*delta[ix].mean(1)/a[ix].mean(1),[2.5,97.5])
  z=dict(k=k,metric=metric,n=len(pairs),A=a.mean(),B=b.mean(),a_med=np.median(a),b_med=np.median(b),mean_delta=delta.mean(),pct=100*delta.mean()/a.mean(),lo=lo,hi=hi,wins=int(((delta>0) if metric=='decode_tps' else (delta<0)).sum()))
  if metric in ('window_ms','wall_s'):print(z,flush=True)
  res.append(z)
 write('comparison'+tag+k+'.csv',res)
assert all(len({x[n] for x in rows})==1 for n in ('id_hash','text_hash','generated','windows','accepted','drafted'))
assert all(x['image_tokens']==1024 and x['prompt']==int(k)*1024 and x['answer_ok'] and x['cache_safe'] and not x['mismatch'] and not x['preemptions'] for x in rows)
assert base[0]['cached']==0 and base[1]['cached']>0 and len({x['cached'] for x in rows[1:]})==1
if k in ('128','256','512'):
 ref=list(csv.DictReader(open(R.parent/'rt-real-20261216/data/requests.csv')))
 assert {x['id_hash'] for x in rows}=={v['id_hash'] for v in ref if v['k']==k}
print('control OK',k,len(rows),rows[0]['generated'],rows[0]['id_hash'][:10])

# Distinct requests after the clean series. Never include CUPTI times in speed statistics.
if task=='speed' and tag=='a' and k in ('128','256','512','255') and os.environ.get('W') and Path(os.environ['W']).resolve()==R and Path.cwd().name=='tp2-qexact-1216':
 import subprocess
 def diagnose(context,name,plan,new=False):
  args=['bash','lab.sh','-B',str(R/'lab/collect.py'),name+tag+context,context,','.join('18:'+v+':fox' for v in plan)]
  if new:args+=['--new']
  rc=subprocess.run(args).returncode
  print('diagnostic result',context,name,rc,flush=True)
 trace=['live2trace','live1trace','live1trace','live2trace']
 diagnose(k,'trace',trace)
 if k=='255':
  diagnose('64','retest',['live2','live1']+schedule('64',16),True)
  diagnose('64','trace',trace)
 if k in ('256','512'):
  diagnose(k,'fullaudit',['live2fullaudit','live1fullaudit'])
  ref=aud[0]['tag']
  ext=load('fullaudit')
  full=[compare(ref,x['tag']) for x in ext]
  write('fullkl'+tag+k+'.csv',full)
  ok=len(full)==2 and all(r['positions']==r['n']==r['m']==r['common']==r['same_bits'] and not r['changed_logits'] and not r['bad_argmax'] and not r['max'] for r in full)
  if ok:
   seq=['live2','live1','live2full','live1full']
   rng=random.Random(921+int(k));seqs=[]
   for _ in range(3):
    rng.shuffle(seq)
    seqs.extend([[seq[i] for i in perm] for perm in ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))])
   rng.shuffle(seqs)
   diagnose(k,'fullspeed',sum(seqs,[]))
 if k=='255' and not (R/'ABORT').exists() and (R/'data/fullkla512.csv').is_file():
  # Independent confirmation of the communication policy on the same SHM topology.
  pairs=['AB','BA']*16
  random.Random(1251216).shuffle(pairs)
  spec=['live2' if x=='A' else 'live2full' for x in ''.join(pairs)]
  diagnose('512','confirmroute',['live2','live2full']+spec,True)
