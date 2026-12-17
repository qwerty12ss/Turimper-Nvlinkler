"""One session per length. Phase order is fixed before measurements."""
from pathlib import Path
import numpy as np
import sys,json,random,itertools,subprocess,csv,os
from kl import compare
R=Path(__file__).resolve().parents[1]
k,tag=sys.argv[1:];context=int(k)
assert tag=='b' and Path.cwd().name=='tp2-qexact-1216' and Path(os.environ['W']).resolve()==R
def write(name,items):
 with (R/'data'/(name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def run(group,plan,new=False):
 name=group+tag+k
 cmd=['bash','lab.sh','-B',str(R/'lab/collect.py'),name,k,','.join('18:'+v+':fox' for v in plan)]
 if new:cmd+=['--new']
 subprocess.run(cmd,check=True)
 rows=[json.loads(s) for s in (R/'results'/name/'results.jsonl').read_text().splitlines()]
 assert [x['phase'] for x in rows]==plan
 for x in rows:
  assert x['image_tokens']==1024 and x['prompt']==context*1024 and x['answer_ok'] and x['cache_safe'] and not x['mismatch'] and not x['preemptions']
 return rows
def check(seq):
 for key in ('id_hash','text_hash','generated','windows','accepted','drafted'):
  assert len({x[key] for x in seq})==1,(k,key)
 assert seq[0]['cached']==0 and seq[1]['cached']>0 and len({x['cached'] for x in seq[1:]})==1
 previous=json.loads((R/'results'/('basea'+k)/'results.jsonl').read_text().splitlines()[0])
 assert all(seq[0][f]==previous[f] for f in ('id_hash','text_hash','accepted','generated'))
def audit(rows):
 refs=[compare(rows[0]['tag'],v['tag']) for v in rows[1:]]
 write('kl'+tag+k,refs)
 print('KL',k,[(r['positions'],r['max'],r['same_bits']) for r in refs],flush=True)
 assert all(r['positions']==r['n']==r['m']==r['common']==r['same_bits'] and not r['changed_logits'] and not r['bad_argmax'] and not r['max'] for r in refs)
def stats(rows,arms,iters,name):
 assert len(rows)==len(arms)*iters
 groups=[{x['phase']:x for x in rows[i:i+len(arms)]} for i in range(0,len(rows),len(arms))]
 assert all(set(g)==set(arms) for g in groups)
 rng=np.random.default_rng(20261216+context)
 ix=rng.integers(iters,size=(40000,iters))
 results=[]
 for a,b in itertools.combinations(arms,2):
  for m in ['window_ms','decode_s','decode_tps','ttft_s','visible_s','wall_s','prefill_s','accepted_pct']:
   A,B=np.array([[g[a][m],g[b][m]] for g in groups]).T
   d=B-A;lo,hi=np.percentile(100*d[ix].mean(1)/A[ix].mean(1),[2.5,97.5])
   stat=dict(k=k,ref=a,candidate=b,metric=m,n=iters,A=A.mean(),B=B.mean(),delta=d.mean(),delta_pct=100*d.mean()/A.mean(),lo=lo,hi=hi,wins=int(((d>0) if m=='decode_tps' else (d<0)).sum()))
   results.append(stat)
   if m=='window_ms':print(name,k,a,b,*np.round([A.mean(),B.mean(),stat['delta_pct'],lo,hi],4),flush=True)
 write(name+tag+k,results)
def main():
 # B on both boards throughout the first three lengths. S on the two long lengths.
 arms=['live2','live1','joint']
 base=run('base',arms[:2],True)
 phases=arms+['joint','live1']
 if context>255:phases+=['live2full','live1full','jointfull']
 aud=run('audit',[p+'audit' for p in phases])
 check(base+aud);audit(aud)
 if context==512:
  order=['AB','BA']*16
  random.Random(1251216).shuffle(order)
  spec=['live2' if x=='A' else 'live2full' for x in ''.join(order)]
  route=run('route',spec)
  check(base+route)
  stats(route,['live2','live2full'],32,'route')
 rng=random.Random(22283+context)
 order=list(itertools.permutations(arms))*3;rng.shuffle(order)
 clean=run('speed',[p for g in order for p in g])
 check(base+clean);stats(clean,arms,len(order),'tri')
 if context>=256:
  b=[v+'full' for v in arms]
  order=list(itertools.permutations(b))*2;rng.shuffle(order)
  full=run('dup',[p for g in order for p in g])
  check(base+full);stats(full,b,len(order),'duptri')
 if context in (64,128,512):
  with open(R/'data'/('telemetry'+tag+k+'.csv'),'w') as stream:
   proc=subprocess.Popen([sys.executable,'-B',str(R/'lab/telemetry.py')],stdout=stream)
   try:
    trace=run('trace',['live2trace','live1trace','live1trace','live2trace'])
    check(base+trace)
   finally:
    proc.terminate();proc.wait()
 print('all checks passed',k,flush=True)
if __name__=='__main__':main()
