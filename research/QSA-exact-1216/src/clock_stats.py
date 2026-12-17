"""Align NVML samples only to the steady decode part of CUPTI traces."""
import sys,csv,os
from pathlib import Path
from statistics import median,mean
import numpy as np
raw=Path('private/events') if Path('private/events').is_dir() else Path(Path('root').read_text().strip())
rows=[]
for k in sys.argv[1:]:
 vals=list(csv.DictReader(open('data/telemetryb'+k+'.csv')))
 for f in sorted(raw.glob(f'traceb{k}-*-fox-18-tp*-*.tsv')):
  name=f.stem.rsplit('-',1)[0];r=int(name[-1]);arm='B4' if int(f.name.split('-')[1]) in (1,2) else 'H19'
  a,b,c,d=map(int,(raw/(name+'.clk')).read_text().split())
  table={int(t['id']) for t in csv.DictReader(f.read_text().splitlines()[1:],delimiter='\t') if 'sm75tree5build' in t['kernel']}
  e=np.loadtxt(f.with_suffix('.events'),dtype='i8')
  t=sorted(e[np.isin(e[:,0],list(table)),1])
  origin=int(f.open().readline().split('cupti_start_ns=')[1].split()[0])
  data=[x for x in vals if int(x['gpu'])==1+r and t[1]<=int(x['monotonic_ns'])+(b+d)//2-origin<t[-1]]
  row=dict(k=k,tag=name,mode=arm,rank=r,samples=len(data),clock_drift_ns=abs(b-d),uncertainty_ns=max(a,c))
  for col in ('MiB','sm_MHz','dram_MHz','tx_KBs','rx_KBs','link_width','gen','W','C','util','mem_busy'):
   row[col]=round(mean(float(x[col]) for x in data),2) if data else None
  rows.append(row)
with open('data/clock_stats.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
