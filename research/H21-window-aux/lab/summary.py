from pathlib import Path
import csv,sys,collections,statistics as st
d=Path(__file__).resolve().parents[1]/'data'
tag=sys.argv[1]
src=list(csv.DictReader((d/f'{tag}.csv').open()))
blocks=collections.defaultdict(lambda: collections.defaultdict(list))
for r in src:
    blocks[(r['k'],r['gpu'],r['case'],r['block'])][r['arm']].append(float(r['us']))
groups=collections.defaultdict(list)
for (k,g,case,i),a in blocks.items():
    assert all(len(rr)==2 for rr in a.values())
    for arm in a.keys()-{'H18'}:
        groups[(k,g,case,arm)].append((st.mean(a['H18']),st.mean(a[arm])))
out=[]
for (k,g,case,arm),v in sorted(groups.items()):
    x,y=zip(*v)
    delta=[a-b for a,b in v]
    out.append(dict(k=k,gpu=g,case=case,arm=arm,n=len(x),control=round(st.median(x),3),test=round(st.median(y),3),saved_us=round(st.median(delta),3),wins=sum(t>0 for t in delta)))
with (d/f'{tag}-summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
for case in sorted(set(r['case'] for r in out)):
 for arm in sorted(set(r['arm'] for r in out)):
    rows=[r for r in out if r['case']==case and r['arm']==arm]
    print(case,arm,'control',round(st.median(r['control'] for r in rows),2),'saved',round(st.median(r['saved_us'] for r in rows),2),[r['saved_us'] for r in rows],sum(i['wins'] for i in rows),'/',sum(i['n'] for i in rows))
