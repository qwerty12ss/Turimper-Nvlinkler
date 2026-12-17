"""Measure score -> selection -> peer publication -> merge up to expansion on one GPU at a time."""
from pathlib import Path
import numpy as np
import csv,sys,re,json,os
D=Path(__file__).resolve().parents[1]
raw=Path((D/'root').read_text().strip())
if (D/"private/archived").exists():raw=D/"private/events"
def save(f,rows):
 with (D/'data'/f).open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def analyze(file,k,gpu,graph,tag):
 lines=file.read_text().splitlines()
 for k0 in ('dropped','invalid','boundary_excluded','alloc_fail_process'):
  assert re.search(r'\b'+k0+r'=0\b',lines[0])
 tab={int(r['id']):r for r in csv.DictReader(lines[1:],delimiter='\t')}
 e=np.loadtxt(file.with_suffix('.events'),dtype='i8')
 e=e[np.argsort(e[:,1],kind='stable')]
 assert sum(int(x['calls']) for x in tab.values())==len(e)
 def ids(pat):return [i for i,r in tab.items() if pat in r['kernel']]
 b=e[np.isin(e[:,0],ids('sm75tree5build')),2][1:]
 n=len(b)-1
 t=e[(e[:,1]>=b[0])&(e[:,1]<b[-1])]
 names=[tab[i]['kernel'] for i in t[:,0]]
 streams=[tab[i]['stream'] for i in t[:,0]]
 bar='symmetric_memory14barrier_kernel'
 score='score11' if graph in 'UV' else 'score19'
 select='qsel7compact' if graph in 'bs' else 'qsa_select_topk'
 hits=[i for i,x in enumerate(names) if score in x]
 assert n>0 and len(hits)==n*10,(n,len(hits))
 s=graph in 'SsV'
 rows=[]
 for j,i in enumerate(hits):
  stream=streams[i]
  seq=[m for m in range(i,min(i+20,len(t))) if streams[m]==stream]
  pos=next(p for p,m in enumerate(seq) if '_expand_qsa_indices' in names[m])
  seq=seq[:pos+1]
  assert select in names[seq[1]],(graph,[names[m][:35] for m in seq])
  assert sum(bar in names[m] for m in seq)==s and sum('join10' in names[m] for m in seq)==s,(graph,[names[m][:35] for m in seq])
  def timeof(p):return sum(t[m,2]-t[m,1] for m in seq if p in names[m])/1000
  total=(t[seq[-1],1]-t[i,1])/1000
  row=dict(k=k,gpu=gpu,graph=graph,tag=tag,window=j//10,layer=j%10,score=timeof(score),select=timeof(select),barrier=timeof(bar),join=timeof('join10'),span=total)
  row['other']=total-sum(row[x] for x in ('score','select','barrier','join'))
  rows.append(row)
 cnt=sum(bar in name for name in names)
 results=dict(k=k,gpu=gpu,graph=graph,tag=tag,n=n,all_barriers=cnt/n,joins=sum('join10' in x for x in names)/n,window_us=(b[-1]-b[0])/n/1000)
 for f in ('score','select','barrier','join','other','span'):results[f]=sum(r[f] for r in rows)/n
 return results,rows
def main():
 allrows=[];details=[];metrics=[]
 for k in (64,80,96,112,128,256,384,512):
  p=D/'results'/f'tracefox{k}'/'results.jsonl'
  if not p.exists():continue
  for r in map(json.loads,p.read_text().splitlines()):
   for gpu in (3,4):
    [file]=raw.glob(r['tag']+f'-tp{gpu-3}-*.tsv')
    a,b=analyze(file,k,gpu,r['graph'],r['tag'])
    allrows.append(a);details+=b
  p=D/'data'/f'metricsb{k}'/'phases.csv'
  if p.exists():
   for r in csv.DictReader(p.open()):
    if r['phase'] in ('prefill','decode_steady','decode','worker_ttft'):
     metrics.append(dict(k=k,graph=r['mode'][1],**r))
 if allrows:
  save('spans.csv',allrows);save('layers.csv',details)
  for k in (64,80,96,112,128,256,384,512):
   for g in 'VUSBsb':
    group=[r for r in allrows if r['k']==k and r['graph']==g]
    if group:print(k,g,*[round(np.mean([r[f] for r in group]),2) for f in ('all_barriers','joins','score','select','barrier','join','other','span')])
 if metrics:save('hardware.csv',metrics)
if __name__=='__main__':main()
