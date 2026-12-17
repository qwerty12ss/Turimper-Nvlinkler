import csv,statistics,collections
from pathlib import Path
out=[]
for k in ('cost','tree'):
 lookup={}
 for dev in [1,2]:
  r=collections.defaultdict(list)
  for t in csv.DictReader(open(f'data/{k}{dev}.csv')):r[t['op']].append(float(t['us']))
  for key,vals in r.items():
   assert len(vals)==(51 if k=='cost' else 41)
   v=statistics.median(vals);p=statistics.quantiles(vals,n=100,method='inclusive')[94]
   lookup.setdefault(key,[]).extend((v,p))
 for key,vals in lookup.items():
  print(k,key,*[round(x,3) for x in vals]);out.append([k,key,*vals])
with open('data/summary.csv','w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['set','op','median_1','p95_1','median_2','p95_2']);w.writerows(out)
