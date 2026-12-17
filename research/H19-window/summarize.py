"""Recompute paired microbenchmark estimates from raw per-rank event data."""
from pathlib import Path
import csv,statistics as st,math,random,itertools
D=Path(__file__).parent/'data'
def read(f):return list(csv.DictReader((D/(f+'.csv')).open()))
def save(f,rows):
 with (D/(f+'.csv')).open('w') as stream:
    c=csv.DictWriter(stream,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
def md(x):return round(st.median(x),3)
rng=random.Random(137137)
def one(part,name,key):
 d=[float(x['delta']) for x in part];n=len(d)
 us=[float(x['us']) for x in part]
 ref=[i+j for i,j in zip(d,us)]
 boots=sorted(st.median(rng.choices(d,k=n)) for _ in range(999))
 return dict(test=name,case=key,variant=part[0]['mode'],pairs=n,H18_us=md(ref),test_us=md(us),saving_us=md(d),lo=round(boots[24],3),hi=round(boots[974],3),wins=sum(x>0 for x in d))
rows=[]
for f,group,modes in [('moe-confirm',['k','source','op'],['116']),('w13-confirm',['k','source','op'],['141']),('hcjoint',['key'],['both','up','down']),('joint',['key'],['all','qkvz_out','qkvz_out_head','qkvz_out_qsa']),('qsa',['key'],['2']),('gdnrepeat',['n','branch'],['both','verify','commit']),('join',['k','source'],['1','2','3','4']),('ready',['k','source'],['1','2']),('multi',['key'],['J','K','JK']),('conv',['key'],['k1','k2','k4','s32','s64','s128','s256'])]:
    if f in ('join','conv','ready','multi') and not (D/(f+'.csv')).exists():continue
    a=read(f)
    for k in sorted({tuple(r[g] for g in group) for r in a}):
        for m in modes:
            part=[r for r in a if all(r[g]==v for g,v in zip(group,k)) and r['mode']==m]
            if part:rows.append(one(part,f,'_'.join(k)))
save('paired',rows)
stats=read('moe-profile')+[dict(r,k='micro',kernel=r['mode']+'_'+r['n']) for r in read('selected-profile') if r['mode'] not in ('base','down')]
out=[]
for kernel in sorted({r['kernel'] for r in stats}):
 a=[r for r in stats if r['kernel']==kernel]
 out.append(dict(kernel=kernel,observations=len(a),**{f:round(st.mean([float(r[f]) for r in a]),3) if all(r.get(f) for r in a) else '' for f in ('sm','tensor','dram','L1','L2','occ','issued','eligible','regs','waves','long_score','barrier','short_score','stall_wait','read','write')}))
save('hardware-mean',out)
print('Rows:',len(rows),len(out))
