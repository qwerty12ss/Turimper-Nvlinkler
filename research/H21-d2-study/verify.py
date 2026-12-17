"""Recalculate the study summary and bounds without GPU, models, or private traces."""
import csv,statistics,math
from pathlib import Path
D=Path(__file__).resolve().parent/'data'
def read(file):
    with open(D/(file+'.csv')) as f:return list(csv.DictReader(f))
def total(rows,k):return sum(int(r[k])for r in rows)
def close(a,b):assert abs(float(a)-float(b))<1e-5,(a,b)
ctl=read('control')
assert len(ctl)==7 and [total(ctl,k) for k in ('windows','rows','orig_taken','acc_mismatch')]==[18737,61002,43681,8]
s=read('summary')
raw=read('tree')+read('direct-tree')+read('lag-tree')
assert len(raw)==3*7*16 and len(s)==9*16
for r in s:
    data=[x for x in raw if x['arm']==r['arm'] and x['split']==r['segment'] and (r['sample']=='all' or (r['sample']=='dev')==(x['group']=='train'))]
    for k in 'windows taken new delta improved worse gained lost'.split():
        assert total(data,k)==int(r[k])
    assert total(data,'gained')-total(data,'lost')==total(data,'new')-total(data,'taken')==int(r['delta'])
    close(100*int(r['delta'])/(7*int(r['windows'])),r['pp'])
    close(round(13846.247*int(r['delta'])/(int(r['windows'])+int(r['taken'])),3),r['max_us_at_H20'])
for r1,r2 in zip(read('cpu'),read('second'),strict=True):
    assert all(r1[k]==r2[k]for k in r1 if not k.endswith('_us'))
for r in read('head'):
    for k in ('1','16'):
        assert int(r['new'+k])-int(r['ref'+k])==int(r['wins'+k])-int(r['losses'+k])
dc=read('direct-cpu')
assert total(dc,'used')==51633 and total(dc,'steps')==589
pr=[r for r in read('prefix') if r['segment']=='all']
assert total(pr,'gpu_ce_diff')==0 and total(pr,'ce_delta')==40 and total(pr,'eal_delta')==-12
assert len(read('bench'))==36 and len(read('projection-bench'))==10
for dev in ['1','2']:
    q={(r['op'],int(r['repeat'])):float(r['us'])for r in read('sharing')if r['card']==dev}
    assert len(q)==165
    for op in ('xfer','log','uploadlog','both'):
        v=[(q[op,i]-q['base',i])/32 for i in range(33)]
        print('card',dev,op,'paired median us',round(statistics.median(v),3))
log=[l.split() for l in (D/'reserve.log').read_text().splitlines()]
assert len(log)==12 and [x[1] for x in log]==['running','paused','running']*4
assert all(float(log[z+2][2])>float(log[z+1][2])for z in range(0,len(log),3))
print('All aggregate checks passed')
