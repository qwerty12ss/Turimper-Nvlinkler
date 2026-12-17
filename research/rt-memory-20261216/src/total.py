import csv,statistics as st
x=list(csv.reader(open('data/ncurt-summary.csv')))[1:]
assert len(x)==39
with open('data/traffic.csv','w') as f:
 w=csv.writer(f);w.writerow(['case','name','read_B','write_B','read_saved_pct','main_L2_hit_pct','main_SM_active_pct','main_TC_active_pct','main_occupancy_pct','long_scoreboard_pct'])
 for i,label in enumerate(['512flat','512flat99','512random99']):
  seg=x[13*i:13*i+13]
  assert 'score11' in seg[2][0] and seg[7][0]==seg[11][0]=='optixLaunch'
  for name,rows in [('base',seg[2:3]),('inline',seg[3:5]),('crop',seg[5:9]),('cert',seg[9:13])]:
   read,write=[sum(int(r[col]) for r in rows) for col in (1,2)]
   result=[label,name,read,write,round(100*(1-read/int(seg[2][1])),3),*rows[-1][3:6],*rows[-1][7:9]]
   print(*result[:5]);w.writerow(result)
b=list(csv.DictReader(open('data/weight-bytes.csv')))
for fmt in (8,4):
 q=[v for v in b if int(v['fmt'])==fmt];assert len(q)==12
 print(fmt, sum(int(v['payload_bytes']) for v in q),sum(int(v['repeated128']) for v in q),sum(int(v['repeated4096']) for v in q),sum(int(v['constant128']) for v in q),*[round(st.mean(float(v[k]) for v in q),4) for k in ('entropy_b_per_byte','dictionary5_ratio','dictionary6_ratio','dictionary7_ratio')])
