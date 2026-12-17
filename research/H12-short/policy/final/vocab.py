from missing import *
from pathlib import Path
import os
engine=Path(os.environ['e'])
order=[np.fromfile(engine/f'map{i}.bin',np.int32)+124160*i for i in range(2)]
rank=np.full(248320,248320,dtype=np.int32)
for o in order:rank[o]=np.arange(len(o))
def script(i):
    s=word(int(i)).decode('utf-8','replace')
    if '\ufffd' in s:return 0
    if re.search('[А-Яа-яЁё]',s):return 1
    if re.search('[A-Za-z]',s):return 2
    if re.search('[\u4e00-\u9fff]',s):return 3
    return 4
def inspectv(d,arm,kinds):
    a,z=linked(d,parameters(arm),diag=True)
    mask=d.train[:,None]&(z[:,:,0]>=0)&(np.arange(d.n)>0)[:,None]
    t,dep=np.nonzero(mask)
    gold=d.gz[t,dep];err=z[t,dep,1]<0;stop=z[t,dep,2]<0
    seen=np.isin(gold,d.prompt)
    rows=[]
    for group,idx in [('all',np.ones_like(err)),('passed',~stop),('miss',err)]:
        for i in (0,1,-1):
            m=idx if i<0 else idx&(gold//124160==i)
            kk=kinds[gold];rk=rank[gold]
            late=m&(rk>=24576)
            rows.append(dict(name=d.name,arm=arm,group=group,rank=i,n=int(m.sum()),cyr=int((m&(kk==1)).sum()),outside=int(late.sum()),cyr_out=int((late&(kk==1)).sum()),oov=int((m&(rk==248320)).sum()),cyr_oov=int((m&(rk==248320)&(kk==1)).sum()),legal_cyr_new=int((late&(kk==1)&(rk<248320)&~seen).sum()),legal_other_new=int((late&(kk!=1)&(rk<248320)&~seen).sum())))
    return rows
if __name__=='__main__':
    kinds=np.asarray([script(i) for i in range(248320)],np.int32)
    rows=[]
    for i in (0,1):
        for start,end in ((0,20480),(20480,24576),(24576,124160),(124160,248321)):
            use=(rank>=start)&(rank<end)&(np.arange(248320)//124160==i)
            print(i,start,end,*np.bincount(kinds[use],minlength=5))
    for name in ('seo','scene'):rows.extend(inspectv(task(name),71,kinds))
    save('final/vocab.csv',rows)
    print(list(rows[0]))
    for r in rows:print(*r.values())
