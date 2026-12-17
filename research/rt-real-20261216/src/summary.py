from pathlib import Path
import statistics as st,csv,sys
def read(n):
 with open(f'data/{n}.csv') as stream:return list(csv.DictReader(stream))
def save(n,rows):
 with open(f'data/{n}.csv','w') as stream:
  w=csv.writer(stream);w.writerows(rows)
 for r in rows:print(*[round(i,5) if type(i)==float else i for i in r])
def agg(rows,n,cols,fn):
 sub={}
 for r in rows:sub.setdefault(tuple(int(r[c]) for c in cols.split()),[]).append(r)
 data=[list(keys)+fn(v) for keys,v in sorted(sub.items())];save(n,[cols.split()+headers]+data)
def total(x,s):return sum(float(a[s]) for a in x)
def frac(x,s):return total(x,s)*100/total(x,'blocks')
def mean(x,s):return total(x,s)/len(x)
def minv(x,s):return min(float(a[s]) for a in x)
headers='blocks row_global global local seed loose seed_reads'.split()
agg(read('oracle'),'oracle-summary','k g',lambda v:[int(total(v,'blocks')),frac(v,'row_skip')/8,frac(v,'global_skip'),frac(v,'local_skip'),frac(v,'seed_skip'),frac(v,'loose_skip'),mean(v,'seed_cost')])
headers='blocks global_ball global_key local_key seed_key global_key_pct local_key_pct avg_energy min_gap'.split()
agg(read('bounds'),'bounds-summary','k g D',lambda v:[*[int(total(v,c)) for c in ['blocks','ball_global','key_global','key_local','key_seed']],frac(v,'key_global'),frac(v,'key_local'),mean(v,'energy'),minv(v,'finest_gap')])
headers='skip_pct skip_true_pct bytes_pct misses'.split()
agg(sum((read('interval'+str(k)) for k in (128,256,512)),[]),'interval-summary','k g bits',lambda v:[frac(v,'skip'),frac(v,'exact_threshold_skip'),mean(v,'bytes_ratio')*100,int(total(v,'misses'))])
for arg in sys.argv[1:]:
 rows=read(arg);assert rows
 kinds=list(dict.fromkeys(r['kind'] for r in rows));kinds=sorted(kinds)
 values={}
 for r in rows:
  d=int(r.get('D',0))
  values.setdefault((int(r['k']),d,int(r['layer']),r['kind']),[]).append(float(r['us']))
 sums=[['k','D']+kinds];sublayers=[['k','D','layer']+kinds]
 for k,d in sorted(set(v[:2] for v in values)):
  points=[]
  for l in range(3,40,4):
   a=[st.median(values[k,d,l,name]) for name in kinds];points.append(a);sublayers.append([k,d,l]+a)
  sums.append([k,d]+[sum(a) for a in zip(*points)])
 save(arg+'-layer',sublayers)
 save(arg+'-summary',sums)
