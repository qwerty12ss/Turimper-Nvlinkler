from pathlib import Path
import csv,collections,statistics as st
d=Path(__file__).resolve().parents[1]/'data'
def read(p):return list(csv.DictReader((d/p).open()))
checks=read('all-checks.csv')
raw=read('all.csv')
by=collections.defaultdict(list)
out=[]
for r in raw:by[(r['gpu'],r['k'],r['arm'],r['repeat'])].append(r)
assert len(checks)==90 and len(by)==60
def us(g,k,a,j):
 z=by[(g,k,a,j)]
 assert [int(r['first']) for r in z]==list(range(0,n[k],32)) and sum(int(r['n']) for r in z)==n[k]
 return sum(float(r['us'])*int(r['n']) for r in z)/n[k]
n={'128':3726,'256':2509,'512':851}
for g in ['1','2']:
 for k in list(n)+['all']:
    ks=n if k=='all' else [k]
    count=sum(n[u] for u in ks)
    for a in ('H18','B36','MS','B256','B256MS'):
        def delta(q):
            return [sum(n[u]*us(g,u,q,j) for u in ks)/count for j in ('1','2')]
        base=delta('H18');test=delta(a)
        z=[r for r in checks if r['gpu']==g and r['k'] in ks and r['arm']==a]
        assert len(z)==3*len(ks) and all(r['metadata_diff']=='0' for r in z) and all(r['map_diff']==r['logical_diff']=='0' for r in z if r['repeat']=='0')
        misses=sum(int(r['miss']) for r in z if r['repeat']=='0')
        out.append(dict(gpu=g,k=k,arm=a,n=count,misses=misses,control=round(st.mean(base),3),test=round(st.mean(test),3),saved_us=round(st.mean(base)-st.mean(test),3),first_pass=round(base[0]-test[0],3),second_pass=round(base[1]-test[1],3)))
with (d/'all-summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
for z in out:
 if z['k']=='all' or z['arm']=='B256MS':print(*z.values())
