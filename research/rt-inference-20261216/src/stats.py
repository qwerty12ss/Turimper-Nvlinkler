import csv,statistics as st,collections as co,sys
def stats(label,quiet=False):
 d=co.defaultdict(lambda:co.defaultdict(dict))
 for r in csv.DictReader(open('data/'+label+'.csv')):
  k,n,i,v=r['capture'],r['name'],int(r['round']),float(r['us']); assert v>0 and i not in d[k][n]
  d[k][n][i]=v
 b=list(csv.DictReader(open('data/'+label+'-bits.csv')))
 assert len(d)==6 and b
 assert all(int(r['act_diff'])==0 and int(r['sum_diff'])<=0 for r in b)
 keys=sorted(d['last-1'])
 med=st.median
 with open('data/'+label+'-summary.csv','w') as f,open('data/'+label+'-pairs.csv','w') as p:
  w=csv.writer(f);w.writerow(['name',*d,'median_of_six_us'])
  z=csv.writer(p);z.writerow(['name','control','median_us_diff','p10','p90','wins','N','median_pct_diff','capture_medians_won'])
  for n in keys:
   assert all(set(m)==set(keys) and set(m[n])==set(range(31)) for m in d.values())
   m=[med(e[n].values()) for e in d.values()];w.writerow([n,*m,med(m)])
   if not quiet: print(f'{n:10}',*(f'{v:6.2f}' for v in m))
   for ctrl in dict.fromkeys(['fused','graph','R1s','R1p','local13','actC','ordered','reverse',n[:-1]+'S',n[:-1]+'C','S'+n[1:],'C'+n[1:]]):
    if ctrl not in keys or ctrl==n:continue
    dif=[e[n][i]-e[ctrl][i] for e in d.values() for i in range(31)]
    rel=[100*(e[n][i]/e[ctrl][i]-1) for e in d.values() for i in range(31)]
    q=st.quantiles(dif,n=10);z.writerow([n,ctrl,round(med(dif),4),round(q[0],4),round(q[-1],4),sum(v<0 for v in dif),len(dif),round(med(rel),4),sum(med(e[n].values())<med(e[ctrl].values()) for e in d.values())])
 print(label,len(keys),len(b),'activation bits compared',len(b)*16384*16,'W2 bits compared',sum(int(r['sum_diff'])>=0 for r in b)*16384*16)
if __name__=='__main__':
 for l in sys.argv[1:]:stats(l)
