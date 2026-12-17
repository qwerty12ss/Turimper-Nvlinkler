import csv,collections as co,statistics as st
d=co.defaultdict(list);b=co.defaultdict(list)
for r in csv.DictReader(open('data/filter.csv')):d[r['case'],r['block'],r['name']].append(float(r['us']))
for r in csv.DictReader(open('data/filter-bits.csv')):b[r['case'],r['block'],r['name'],r['guard']].append(tuple(int(r[x]) for x in ('n','skip','disagree','extra_skips','lost_winners_blocks')))
assert len(d)==16 and len(b)==24
with open('data/filter-summary.csv','w') as f:
 w=csv.writer(f);w.writerow(['case','block','name','p10_us','median_us','p90_us','guard','n','skip','disagree','extra_skips','lost_winners_blocks'])
 for k,v in sorted(d.items()):
  assert len(v)==41
  q=st.quantiles(v,n=10)
  print(*k,round(st.median(v),3),end=' ')
  for guard in ['0','1']:
   arr=b[k+(guard,)]
   if k[2]=='update':arr=[('','','','','')]*3
   assert len(arr)==3 and len(set(arr))==1
   w.writerow([*k,q[0],st.median(v),q[-1],guard,*arr[0]])
   if k[2]!='update': print(arr[0],end=' ')
  print()
