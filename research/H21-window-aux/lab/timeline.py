import os,csv,pathlib
from collections import defaultdict
import statistics as st
w=pathlib.Path(__file__).resolve().parents[2]/'H20-window'
raw=w/'private/events'
def show(p,k,r):
 tag=f'{p}b{k}-000-fox-18';f=next(raw.glob(f'{tag}-tp{r}-*.tsv'))
 with f.open() as fi: next(fi);ns={int(i['id']):i['kernel'] for i in csv.DictReader(fi,delimiter='\t')}
 cats={i['name']:i['category'] for i in csv.DictReader(open(w/'data/kernels.csv')) if i['tag']==tag and i['rank']==str(r) and i['phase']=='V'}
 ev=sorted((int(x),int(y),cats.get(ns[int(i)],'?'),ns[int(i)]) for i,x,y in (a.split() for a in f.with_suffix('.events').read_text().splitlines()))
 tt=[i for i,t in enumerate(ev) if 'keep8_kernel' in t[3]]
 i=tt[3];start=ev[i][0]
 if p=='enhanced' and k==256 and r==0:
    for x,y,z,a in ev[i-5:i+16]:print(round((x-start)/1000,1),round((y-start)/1000,1),z,a[:40])
 rows=[]
 for i in tt:
    e=ev[i-6:i+19]
    def pick(label):
        e1=[t for t in e if (t[2]==label or (label=='shared_up' and 'cutlass' in t[3] and t[2]!='shared_down'))];return min(e1,key=lambda t:abs(t[0]-ev[i][0]))
    try:u=pick('shared_up'); d=pick('shared_down');m=pick('W13');z=pick('W2')
    except ValueError:continue
    a,b=ev[i][:2]
    rows.append([(b-a)/1e3,(u[0]-a)/1e3,(u[1]-a)/1e3,(m[0]-b)/1e3,(d[1]-m[0])/1e3,(z[0]-m[1])/1e3,(z[1]-a)/1e3])
 print(tag,r,len(rows),sum(a[0]>25 for a in rows),round(max(a[0] for a in rows),1),*[round(st.median(x),2) for x in zip(*rows)])
for p in ('trace','candidate','enhanced'):
 for k in (128,256,512):
    for r in range(2):show(p,k,r)
