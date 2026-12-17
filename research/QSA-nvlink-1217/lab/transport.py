"""Align S traces from the two transports at the same QSA boundary. No new GPU use."""
from aggregate import *
import numpy as np,re
J=A.parent/'QSA-exact-1216'
def inspect(p):
 lines=p.read_text().splitlines()
 assert all(re.search(r'\b'+k+r'=0\b',lines[0]) for k in ('dropped','invalid','boundary_excluded','alloc_fail_process'))
 tab={int(r['id']):r for r in csv.DictReader(lines[1:],delimiter='\t')}
 e=np.loadtxt(p.with_suffix('.events'),dtype='i8')
 e=e[e[:,1].argsort(kind='stable')]
 assert len(e)==sum(int(x['calls']) for x in tab.values())
 b=e[np.isin(e[:,0],[i for i in tab if 'sm75tree5build' in tab[i]['kernel']]),2][1:]
 t=e[(e[:,1]>=b[0])&(e[:,1]<b[-1])]
 names=[tab[i]['kernel'] for i in t[:,0]]
 ix=[i for i,v in enumerate(names) if 'score19' in v]
 assert len(ix)==10*(len(b)-1)
 vals=[]
 for i in ix:
  end=next(j for j in range(i,i+18) if '_expand_qsa_indices' in names[j])
  def find(keys):
   [z]=[m for m in range(i,end) if any(s in names[m] for s in keys)]
   return z
  sel=find(['qsa_select_topk'])
  comm=find(['ncclDevKernel_AllGather','symmetric_memory14barrier_kernel'])
  join=find(['join10'])
  assert t[sel,2]<=t[comm,1]<t[comm,2]<=t[join,1]<t[join,2]<=t[end,1]
  vals.append(dict(score=t[i,2]-t[i,1],selection=t[sel,2]-t[sel,1],communication=t[comm,2]-t[comm,1],join=t[join,2]-t[join,1],postselect=t[end,1]-t[sel,2],gap=t[comm,1]-t[sel,2],whole=t[end,1]-t[i,1]))
 return {f:avg(vals,f)/100 for f in vals[0]}
def main():
 rows=[];targets=[]
 for k in (64,128,256,512):
  r=load(A/'data/spans.csv')
  s=[x for x in r if int(x['k'])==k and x['graph'] in 'Ss']
  b=[x for x in r if int(x['k'])==k and x['graph'] in 'Bb']
  D=avg(b,'span')-avg(s,'span')
  score=avg(b,'score');sel=avg(b,'select')
  targets.append(dict(k=k,delta_us=D,need_pct_score_and_select=100*D/(score+sel),need_pct_score_only=100*D/score,need_pct_select_only=100*D/sel,relative_full_over_split=avg(b,'span')/avg(s,'span')))
  if k<256:continue
  for d,t in [(J,'a'),(J,'b'),(A,'a')]:
   f=d/'results'/f'trace{t}{k}'/'results.jsonl'
   if not f.exists():continue
   cases=list(map(json.loads,f.read_text().splitlines()))
   for c in cases:
    if c['phase'] not in ['live2trace','pStrace','pstrace']:continue
    assert c['arm']==['S','S']
    assert c['id_hash']==json.loads((A/'results'/f'colda{k}'/'results.jsonl').read_text().splitlines()[0])['id_hash']
    for rank in [0,1]:
     [p]=(d/'private/events').glob(c['tag']+f'-tp{rank}-*.tsv')
     rows.append(dict(k=k,system='aux' if d==J else 'main',session=t,rank=rank,tag=c['tag'],**inspect(p)))
 save('transport_us',rows);save('breakeven',targets)
 for k in (256,512):
  for system in ['main','aux']:
   g=[x for x in rows if x['k']==k and x['system']==system]
   print(k,system,len(g),*(round(avg(g,f),1) for f in ('score','selection','gap','communication','join','postselect','whole')))
if __name__=='__main__':main()
