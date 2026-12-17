from pathlib import Path
import math,collections as co,statistics as st,csv
H=Path(__file__).parent
rows={r['tag']:r for r in csv.DictReader(open(H/'tables/requests.csv'))}
names=['power_W','core_C','sm_MHz','mem_MHz','used_MiB','rx_KBs']
samples=co.defaultdict(list)
for s in csv.DictReader(open(H/'bus.csv')):
    tag=s['tag']
    if tag not in rows or rows[tag]['phase'] not in ['clean','time','cold']:continue
    for key in names:
        if s[key] and float(s['power_W'])>130:
            samples[(tag,int(s['gpu']),key)].append(float(s[key]))
with open(H/'tables/thermal.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['tag','gpu','metric','n','min','p50','mean','max'])
    for (tag,gpu,k),a in sorted(samples.items()):
        w.writerow([tag,gpu,k,len(a),min(a),st.median(a),round(st.mean(a),3),max(a)])
for g in (3,4):
    print(g,end=' ')
    for k in names:
        a=sum((v for (t,r,z),v in samples.items() if z==k and r==g),[])
        print(k,round(st.median(a),1),max(a),end=' ')
    print()
