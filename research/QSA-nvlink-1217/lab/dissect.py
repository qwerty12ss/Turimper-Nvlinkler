"""Accounting on each CUPTI stream. Units microseconds. The two devices are never summed."""
from aggregate import *
import numpy as np
def span_union(seq):
 amount=0
 stop=-1
 for a,b in sorted(seq):
  amount+=max(0,b-max(a,stop));stop=max(b,stop)
 return amount
def work(path,key,k,gpu,sess,graph):
 lines=path.read_text().splitlines();tab={int(r['id']):r for r in csv.DictReader(lines[1:],delimiter='\t')}
 e=np.loadtxt(path.with_suffix('.events'),dtype='i8')
 e=e[e[:,1].argsort(kind='stable')]
 def marks(pat,col):
  return e[np.isin(e[:,0],[i for i in tab if pat in tab[i]['kernel']]),col]
 edges=marks('sm75tree5build',2)
 ds=marks('_prepare_dflash_inputs_kernel',1)
 ds=ds[(ds>edges[0])&(ds<edges[-1])][1:]
 edges=edges[1:]
 assert len(ds)==len(edges)-1
 rows=[]
 from bisect import bisect_left
 for idx,(left,right,draft) in enumerate(zip(edges,edges[1:],ds)):
  t=e[bisect_left(e[:,1],left):bisect_left(e[:,1],right)]
  names=[tab[i]['kernel'] for i in t[:,0]]
  streams=[tab[i]['stream'] for i in t[:,0]]
  qix=[i for i,s in enumerate(names) if 'score19' in s or 'score11' in s]
  assert len(qix)==10 and all(t[i,1]<draft for i in qix)
  # Include work that began in a previous window if it could reach the first score.
  assert not np.any((e[:,1]<left)&(e[:,2]>t[qix[0],1]))
  overlap=elapsed=0
  for i in qix:
   stream=streams[i];a=t[i,1]
   p=next(j for j in range(i,len(t)) if streams[j]==stream and '_expand_qsa_indices' in names[j])
   b=t[p,1]
   elapsed+=b-a
   overlap+=span_union([(max(u,a),min(v,b)) for j in np.nonzero((t[:,1]<b)&(t[:,2]>a))[0] if streams[j]!=stream for u,v in [t[j,1:]]])
  assert 0<=overlap<=elapsed<draft-left
  def phase(a,b):
   return b-a-span_union([(max(u,a),min(v,b)) for u,v in t[:,1:] if u<b and v>a])
  def nccl(a,b):
   return span_union([(max(u,a),min(v,b)) for name,(u,v) in zip(names,t[:,1:]) if 'nccl' in name.lower() and u<b and v>a])
  row=dict(session=sess,k=k,gpu=gpu,graph=graph,route='S' if graph in 'SsV' else 'B',tag=key,window=idx)
  row.update({name:float(x)/1e3 for name,x in dict(time=right-left,verify=draft-left,qsa=elapsed,qsa_overlap=overlap,verify_other=draft-left-elapsed,draft=right-draft,verify_no_event=phase(left,draft),draft_no_event=phase(draft,right),verify_nccl=nccl(left,draft),draft_nccl=nccl(draft,right)).items()})
  rows.append(row)
 return rows
def main():
 allrows=[];details=[]
 for d,sess in [(A,'A'),(B,'B')]:
  td=d/'private/events'
  if not td.is_dir():td=Path((d/'root').read_text().strip())
  for r in load(d/'data/spans.csv'):
   gpu=int(r['gpu']);k=int(r['k']);tag=r['tag']
   [file]=td.glob(tag+f'-tp{gpu-3}-*.tsv')
   rows=work(file,tag,k,gpu,sess,r['graph'])
   assert abs(avg(rows,'qsa')-float(r['span']))<1e-6
   assert abs(avg(rows,'time')-float(r['window_us']))<1e-6
   details+=rows
  for k in sorted({r['k'] for r in details if r['session']==sess}):
   for label,x,y in pairs(d,sess,'short'):
    g=[r for r in details if r['k']==k and r['session']==sess and r['graph'] in x];h=[r for r in details if r['k']==k and r['session']==sess and r['graph'] in y]
    if not g or not h:continue
    for m in ['time','qsa','qsa_overlap','verify','verify_other','draft','verify_no_event','draft_no_event','verify_nccl','draft_nccl']:
     a,b=avg(g,m),avg(h,m)
     allrows.append(dict(session=sess,k=k,version=label,metric=m,split=a,local=b,delta=b-a,median_split=st.median(r[m] for r in g),median_local=st.median(r[m] for r in h)))
 save('windows_us',details);save('phases_us',allrows)
 for k in [64,128,256,512]:
  d=[r for r in allrows if r['k']==k and r['session']=='A']
  print(k,[(r['metric'],round(r['delta'],2)) for r in d[:6]],'overlap max',max(r['qsa_overlap'] for r in details if r['k']==k and r['session']=='A'))
if __name__=='__main__':main()
