"""One input per invocation. KLD before speed. Independent paired contrasts for H15/H19/B4."""
from pathlib import Path
import numpy as np
from kl import compare,raw
import random,itertools,subprocess,csv,json,sys,os,time
D=Path(__file__).resolve().parents[1]
k=int(sys.argv[1]);job=sys.argv[2];tag=job+str(k)
assert Path.cwd().name=='tp2-qnv2-1217' and D==Path(os.environ['T']).resolve()
assert k in (64,80,96,112,128,256,384,512) and job in ('fox','cards','color')
seed=20261217+k+len(job)
rng=random.Random(seed)
N=int(os.environ.get('QNV_GROUPS',16)) if job=='fox' else 4
assert N in (4,8,12,16)
def save(f,rows):
 with (D/'data'/(f+tag+'.csv')).open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def run(group,order,new=False,suffix=''):
 name=group+tag
 plan=['p'+arm+suffix for arm in order]
 print('STAGE',name,order,suffix,time.strftime('%T'),flush=True)
 result=D/'results'/name
 if not (result/'done').exists():
  args=['bash','lab.sh','-B',str(D/'lab/collect.py'),name,str(k),','.join('18:'+v+':'+job for v in plan)]
  if new:args+=['--new']
  assert not (D/'ABORT').exists()
  subprocess.run(args,check=True)
 rows=[json.loads(s) for s in (result/'results.jsonl').read_text().splitlines()]
 assert [x['phase'] for x in rows]==plan
 for i,x in enumerate(rows):
  assert x['image_tokens']==1024 and x['prompt']==k*1024 and x['cache_safe'] and not x['mismatch'] and not x['preemptions']
  assert x['cached']==(0 if new and i==0 else k*1024//2304*2304),(x['cached'],k)
  if job=='fox':assert x['answer_ok']
 return rows
def stats(rows,base):
 step=2 if base else 4
 groups=[{x['graph']:x for x in rows[i:i+step]} for i in range(0,len(rows),step)]
 assert len(groups)==N and all(set(g)==set('UV' if base else 'BSsb') for g in groups)
 rnd=np.random.default_rng(seed)
 ix=rnd.integers(len(groups),size=(40000,len(groups)))
 results=[]
 for a,b in ([('V','U')] if base else [('S','B'),('s','b'),('S','s'),('B','b')]):
  for m in ['window_ms','decode_s','decode_tps','ttft_s','visible_s','wall_s','prefill_s','accepted_pct']:
   A,B=np.array([[g[a][m],g[b][m]] for g in groups]).T
   d=B-A;lo,hi=np.percentile(100*d[ix].mean(1)/A[ix].mean(1),[2.5,97.5])
   stat=dict(k=k,job=job,ref=a,candidate=b,metric=m,n=len(groups),A=A.mean(),B=B.mean(),delta=d.mean(),delta_pct=100*d.mean()/A.mean(),lo=lo,hi=hi,wins=int(((d>0) if m=='decode_tps' else (d<0)).sum()),median_pair_pct=100*np.median(d/A))
   results.append(stat)
   if m in ('window_ms','wall_s'):print('SUMMARY',tag,a,b,m,*np.round([A.mean(),B.mean(),stat['delta_pct'],lo,hi],4),flush=True)
 return results
def main():
 first=run('base','VUV',True)
 aud=run('audit','VUSBsb',False,'audit')
 checks=[compare(aud[0]['tag'],v['tag']) for v in aud[1:]]
 save('kl',checks)
 print('KL',tag,[(r['positions'],r['max'],r['same_bits']) for r in checks],flush=True)
 assert all(r['positions']==r['n']==r['m']==r['common']==r['same_bits'] and not r['changed_logits'] and not r['bad_argmax'] and not r['max'] for r in checks)
 control=run('switch','VU')
 order=['UV','VU']*(N//2);rng.shuffle(order)
 old=run('h15',''.join(order))
 warm=run('prime','bBsS')
 # Balanced 4x4 Williams design. One of each slot per position; all directed adjacent pairs occur once.
 arms='BSbs';idx=[0,1,3,2]
 order=[''.join(arms[(x+j)%4] for x in idx) for j in range(4)]*(N//4)
 assert len(set(g[i:i+2] for g in order for i in range(3)))==12
 rng.shuffle(order)
 new=run('speed',''.join(order))
 save('paired',stats(old,True)+stats(new,False))
 trace=run('trace','VUSBsb',False,'trace') if job=='fox' else []
 rows=first+aud+control+old+warm+new+trace
 fields='k tag graph phase prompt image_tokens cached generated windows accepted drafted accepted_pct prefill_s ttft_s visible_s decode_s decode_tps window_ms wall_s answer_ok mismatch preemptions id_hash text_hash t0 encoder14 quick14 repair15'.split()
 save('short',[{key:v[key] for key in fields} for v in rows])
 prior=[]
 if job=='fox' and k in (64,128,256,512):
  prior=[json.loads((D.parent/'QSA-nvlink-1217/results'/f'colda{k}'/'results.jsonl').read_text().splitlines()[0])]
 for field in ('id_hash','text_hash','generated','windows','accepted','drafted'):
  assert len({x[field] for x in rows+prior})==1,(tag,field)
 for a in aud:
  for i in (0,1):(raw/a['tag']/f'{i}.raw').unlink(missing_ok=True)
 (D/('done-'+tag)).touch()
if __name__=='__main__':main()
