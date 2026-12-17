import csv,statistics as st,collections as co
d=co.defaultdict(list)
base={}
def key(r):
 return (r['case'],r['seed_index'],r['block'])
for r in csv.DictReader(open('data/qsa-oracle.csv')):base[key(r)]=r
checks=0
for r in csv.DictReader(open('data/ellipsoid.csv')):
 beta=float(r['beta'])
 if beta==1:
  assert r['ray_bound_skip_pct']==base[key(r)]['ray_bound_skip_pct']
 assert int(r['ray_bound_equal']) and not int(r['false_skip'])
 d[r['case'],int(r['block']),beta].append(r)
 checks+=131072//int(r['block'])
assert len(d)==7*8*2
with open('data/geometry.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['case','block','beta','oracle_empty_pct','skip_pct','min_skip_pct','max_skip_pct','false_skips'])
 for k,x in d.items():
  assert len(x)==4
  y=[float(r['ray_bound_skip_pct']) for r in x];z=[float(r['oracle_empty_pct']) for r in x]
  if k[1]==64 and k[2] in (1,.125):print(*k,round(st.mean(z),3),round(st.mean(y),3))
  w.writerow([*k,st.mean(z),st.mean(y),min(y),max(y),0])
print('Number of block checks', checks)
