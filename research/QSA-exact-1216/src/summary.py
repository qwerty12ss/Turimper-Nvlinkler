import sys,csv,statistics as st,collections
from pathlib import Path
for name in sys.argv[1:]:
 d=collections.defaultdict(dict)
 for x in csv.DictReader(open(f'data/{name}.csv')):
  k,r,t,m,i=map(int,(x[a] for a in ('k','rank','slot','mode','it')))
  d[k,r,t,i][m]=float(x['us'])
 with open(f'data/{name}-summary.csv','w') as f:
  o=csv.writer(f);o.writerow('k rank mode median_us base_us delta_us win_of trials gain_pct min_slot_gain'.split())
  for k,r in sorted({v[:2] for v in d}):
   print(k,r,end=' ')
   cells=[x for x in d if x[:2]==(k,r)]
   for m in sorted(set.intersection(*(set(d[x]) for x in cells))):
    vs=[d[x][m] for x in cells]
    control=min((-4,-1),key=lambda j:st.median(d[x][j] for x in cells))
    ref=[d[x][control] for x in cells]
    diff=[a-b for a,b in zip(ref,vs)]
    skim=[100*(1-st.median(d[x][m] for x in cells if x[2]==t)/st.median(d[x][control] for x in cells if x[2]==t)) for t in set(x[2] for x in cells)]
    delta=st.median(diff);g=100*delta/st.median(ref)
    o.writerow([k,r,m,st.median(vs),st.median(ref),delta,sum(a>0 for a in diff),len(diff),g,min(skim)])
    print(f'{m}={st.median(vs):.1f}',end=' ')
   print()
