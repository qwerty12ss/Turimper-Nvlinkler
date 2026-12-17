"""Validate replay invariants without importing CUDA or launching the engine."""
import sys,types,hashlib
from pathlib import Path
assert 'torch' not in sys.modules
sys.modules['torch']=types.ModuleType('torch')
import bench as B
import sweep
import families
import numpy as np
for p in Path('.').glob('*.py'):
    compile(p.read_text(),str(p),'exec')
for item in ['libmixed2.so','route75.so']:
    print(item,B.sha(B.REF/item))
for a in B.ORDER:
    k,tag=a.split('-')
    for r in range(2):
        src=B.SAMPLES/f'sample-{tag}-{r}'
        x=np.fromfile(src/'0',dtype='i4')
        fmt=np.fromfile(src/'2',dtype='i4')
        backup=int(np.flatnonzero(fmt<0)[0])
        assert all(len(set(row))==8 for row in x.reshape((8,8)))
        assert x.min()>=0 and x.max()<256
        ids=[int(i) for i in x]
        for vals in (ids,[backup]*64,[-1]*64,[256]*64,ids[:51]+[-1]*13):
            first=min([i for i in vals if 0<=i<256 and fmt[i]<0],default=backup)
            logical=[i if 0<=i<256 and fmt[i]<0 else first for i in vals]
            for w in range(2):
                valid=nv=0
                for j,i in enumerate(vals[32*w:32*w+32]):
                    if 0<=i<256:
                        valid|=1<<j
                        if fmt[i]>=0:nv|=1<<j
                for j,i in enumerate(vals[32*w:32*w+32]):
                    if 0<=i<256:
                        assert (logical[32*w+j]!=i)==(fmt[i]>=0)==bool(nv&(1<<j))
                        assert valid&(1<<j)
                    else:assert not ((nv|valid)&(1<<j))
        print(k,r,len(set(ids)),sum(fmt[x]>=0),'mask + logical ok')
for lane in range(32):
    def read(g):
        a=(g&~1)*8+(g&1)*4
        return a,a+8
    a,b=read(lane)
    other=read(lane^1)
    if lane&1:a=other[1]
    else:b=other[0]
    assert (a,b)==(lane*8,lane*8+4)
print('coalesced permutation matches')
for kind,vs in [('sum',sweep.v_sum()),('mem',families.variants('mem'))]:
    assert len(vs)==len({v.name for v in vs})
    fake=[]
    for op in ('tail','full','w13','w2'):
        for i,v in enumerate(vs[1:]):
            if kind=='mem' and (op=='w13' and not v.mix13 or op=='w2' and not v.mix2):continue
            for k in (128,256,512):
                for g in (3,4):
                    for rep in range(3):fake.append(dict(k=k,stage='screen',op=op,gpu=g,variant=v.name,rep=rep,base=50.+i,us=49.,saved=i+1.))
    short=sweep.select(vs,fake,kind)
    if kind=='mem':short+=list(families.combinations(B.summary(fake),vs))
    print(kind,'dispatch ok',len(vs),'shortlist',len(short))
print('PASS CPU only')
