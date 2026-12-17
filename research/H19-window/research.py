"""Offline lower bounds. No time from an instrumented run enters the speed baseline."""
from pathlib import Path
import csv,statistics as st
d=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((d.parent/'H18-window/data'/name).open()))
def write(name,rows):
 with (d/'data'/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
s=[i for i in read('six.csv') if i['engine']=='Win' and i['phase']=='warm']
assert len(s)==6 and all(i['graph']=='S' and int(i['image'])==1024 for i in s)
n=sum(int(float(i['windows'])) for i in s)
b=sum(float(i['decode_s']) for i in s)*1e3/n
print(n,b,b*.95,b*50)
write('targets.csv',[dict(context=i['k'],task=i['task'],n=i['windows'],H18=float(i['window_ms']),goal=.95*float(i['window_ms'])) for i in s])
stats=read('selected-profile.csv'); times=read('mat.csv');rows=[]
for k,mode,n,count in [('qkvz','s24',6144,30),('qsa','s24',5248,10),('out','s29',2048,40),('head','h13',124160,1)]:
 r=[v for v in stats if v['n']==str(n) and v['mode']==mode]
 assert len(r)==2
 vals=[float(i['us']) for i in times if i['key']==k and i['mode']==mode]
 t=st.median(vals)*count
 readMB=st.mean(float(v['read']) for v in r)*count/1e6
 floor=readMB*1e3/598.4
 rows.append(dict(group=k,calls=count,us=t,MB=readMB,floor_us=floor,best_us=t-floor,at90_us=t-floor/.90))
write('bounds.csv',rows)
print({k:sum(r[k] for r in rows) for k in list(rows[0])[2:]})
