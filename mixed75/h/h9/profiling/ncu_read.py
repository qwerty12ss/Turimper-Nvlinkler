import re,csv,numpy as np
from pathlib import Path
out=[]
def value(d,n):
 v=d.get(n,'').replace(',','')
 try:return float(v)
 except:return None
for f in sorted(Path('profile').glob('K*.csv')):
 k,r=map(int,re.match(r'K(\d+)-tp(\d+)',f.stem).groups())
 with open(f) as fp:
  it=csv.reader(fp)
  keys=next(row for row in it if 'Kernel Name' in row)
  unit=next(it)
  for row in it:
   if len(row)!=len(keys):continue
   d=dict(zip(keys,row))
   name=d['Kernel Name'].split('<')[0].split('(')[0].split()[-1]
   m=dict(k=k,gpu=3+r,kernel=name)
   for alias,met in dict(ns='gpu__time_duration.sum',sm='sm__throughput.avg.pct_of_peak_sustained_elapsed',dram='gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed',read='dram__bytes_read.sum',write='dram__bytes_write.sum',tensor='sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active',L2='lts__t_sector_hit_rate.pct',occ='sm__warps_active.avg.pct_of_peak_sustained_active',long_score='smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct',eligible='smsp__warps_eligible.avg.per_cycle_active',regs='launch__registers_per_thread').items():
    m[alias]=value(d,met)
   out.append(m)
if out:
 with open('ncu.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
 for n in sorted(set(m['kernel'] for m in out)):
  rs=[m for m in out if m['kernel']==n]
  print(n,len(rs),{kv:round(float(np.median([r[kv] for r in rs])),2) for kv in list(rs[0])[3:] if rs[0][kv] is not None})
