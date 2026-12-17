"""One private NV2 process. Two cold salts, balanced clean trials, and isolated audits and traces."""
import json,os,sys,random,subprocess,csv,time
from pathlib import Path
import numpy as np
from kl import compare,raw
R=Path(__file__).resolve().parents[1]
k,tag=sys.argv[1:]; n=int(k)
assert Path.cwd().name=='tp2-qnv-1217' and Path(os.environ['T']).resolve()==R and n in (64,128,256,512)
def save(file,vals):
 with (R/'data'/file).open('w') as f:
  w=csv.DictWriter(f,fieldnames=vals[0],lineterminator='\n');w.writeheader();w.writerows(vals)
def run(group,order,new=False,suffix=''):
 name=group+tag+k
 plan=['p'+arm+suffix for arm in order]
 print('STAGE',name,order,suffix,time.strftime('%T'),flush=True)
 result=R/'results'/name
 if not (result/'done').exists():
  args=['bash','lab.sh','-B',str(R/'lab/collect.py'),name,k,','.join('18:'+v+':fox' for v in plan)]
  if new:args+=['--new']
  assert not (R/'ABORT').exists()
  subprocess.run(args,check=True)
 rows=[json.loads(s) for s in (result/'results.jsonl').read_text().splitlines()]
 assert [x['phase'] for x in rows]==plan
 for i,x in enumerate(rows):
  assert x['image_tokens']==1024 and x['prompt']==n*1024 and x['answer_ok'] and x['cache_safe'] and not x['mismatch'] and not x['preemptions']
  assert x['cached']==(0 if new and i==0 else {64:64512,128:129024,256:260352,512:523008}[n]),x['cached']
 return rows
def stats(rows,ctl=False):
 step=2 if ctl else 4
 groups=[{x['graph']:x for x in rows[i:i+step]} for i in range(0,len(rows),step)]
 assert len(groups)==16 and all(set(g)==set('UV' if ctl else 'BSsb') for g in groups)
 rng=np.random.default_rng(20261217+n)
 ix=rng.integers(len(groups),size=(40000,len(groups)))
 results=[]
 for a,b in ([('V','U')] if ctl else [('Ss','Bb'),('S','B'),('s','b'),('B','b'),('S','s')]):
  for m in ['window_ms','decode_s','decode_tps','ttft_s','visible_s','wall_s','prefill_s','accepted_pct']:
   A,B=np.array([[np.mean([g[x][m] for x in arm]) for arm in (a,b)] for g in groups]).T
   d=B-A;lo,hi=np.percentile(100*d[ix].mean(1)/A[ix].mean(1),[2.5,97.5])
   stat=dict(k=k,ref=a,candidate=b,metric=m,n=len(groups),A=A.mean(),B=B.mean(),delta=d.mean(),delta_pct=100*d.mean()/A.mean(),lo=lo,hi=hi,wins=int(((d>0) if m=='decode_tps' else (d<0)).sum()))
   results.append(stat)
   if m=='window_ms' or (len(a)==2 and m=='wall_s'):print('SUMMARY',k,a,b,m,*np.round([A.mean(),B.mean(),stat['delta_pct'],lo,hi],4),flush=True)
 save(('control' if ctl else 'paired')+tag+k+'.csv',results)
def main():
 first,second=('BS' if n in [64,256] else 'SB')
 c1=run('cold',first,True)
 c2=run('prime',second+'BSsb',True)
 base='U' if n<256 else 'V'
 aud=run('audit',base+('U' if base=='V' else 'V')+'BSsbSB',False,'audit')
 checks=[compare(aud[0]['tag'],v['tag']) for v in aud[1:]]
 checks.append(compare(aud[3]['tag'],aud[2]['tag']))
 save('kl'+tag+k+'.csv',checks)
 print('KL',k,[(r['positions'],r['max'],r['same_bits']) for r in checks],flush=True)
 assert all(r['positions']==r['n']==r['m']==r['common']==r['same_bits'] and not r['changed_logits'] and not r['bad_argmax'] and not r['max'] for r in checks)
 # Each capture slot is in each temporal position the same number of times.
 orders=['BSsb','bsSB','SBbs','sbBS']*4
 random.Random(19021+n).shuffle(orders)
 clean=run('speed',''.join(orders))
 stats(clean)
 with (R/'data'/('telemetry'+tag+k+'.csv')).open('w') as f:
  proc=subprocess.Popen([sys.executable,'-B',str(R/'lab/telemetry.py')],stdout=f)
  try:
   trace=run('trace','BSsb' if n in (64,256) else 'SBbs',False,'trace')
  finally:
   proc.terminate();proc.wait()
 primer=run('switch','VU')
 order=['UV','VU']*8
 random.Random(1601+n).shuffle(order)
 prod=run('control',''.join(order))
 stats(prod,True)
 allrows=c1+c2+aud+clean+trace+primer+prod
 prior=json.loads((R.parent/'QSA-exact-1216/results'/('basea'+k)/'results.jsonl').read_text().splitlines()[0])
 fields='k tag graph phase prompt image_tokens cached generated windows accepted drafted accepted_pct prefill_s ttft_s visible_s decode_s decode_tps window_ms wall_s answer_ok mismatch preemptions id_hash text_hash t0 encoder14 quick14 repair15'.split()
 save('short'+tag+k+'.csv',[{key:v[key] for key in fields} for v in allrows])
 for field in ('id_hash','text_hash','generated','windows','accepted','drafted'):
  assert len({x[field] for x in allrows+[prior]})==1,(k,field)
 (R/('short-'+tag+k)).touch()
if __name__=='__main__':main()
